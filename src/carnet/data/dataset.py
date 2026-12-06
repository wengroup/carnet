"""PyG InMemoryDataset classes for interatomic potential and tensor property models."""

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from torch import Tensor
from torch.utils.data import ConcatDataset
from torch_geometric.data import InMemoryDataset
from torch_geometric.transforms import Compose

from carnet import warnings
from carnet.data.data import Config, add_reciprocal_indices, magnetic_tensor
from carnet.data.species import SpeciesMap
from carnet.module.radial import ChebyshevBasis

# Clusters and partially-periodic structures carry no stress. To keep batches
# homogeneous, DatasetIP stores a zero (3, 3) placeholder for them and marks
# has_stress_label=False; the placeholder must be filtered out of the stress loss in training.
_MISSING_STRESS_WARNING = (
    "Some structures have stress=None (e.g. clusters or partially-periodic systems). "
    "Storing a dummy zero stress for batching and setting has_stress_label=False -- these "
    "structures are filtered out of the stress loss during training."
)

_DEFAULT_COLUMN_NAMES = {
    "coords": "coords",
    "atomic_number": "atomic_number",
    "energy": "energy",
    "cell": "cell",
    "pbc": "pbc",
    "forces": "forces",
    "stress": "stress",
    "magmom": "magmom",
    "magnetic_forces": "magnetic_forces",
}


class BaseDataset(InMemoryDataset):
    """
    A base dataset to read atomic data for both structures and molecules.

    Input is a JSON DataFrame or an explicitly selected processed .pt dataset.
    JSON is always preprocessed anew; saving the result is opt-in.

    The below columns are mandatory:
        - `coords`, coordinates of the atoms
        - `atomic_number`, atomic number of the atoms in the periodic table
        - `energy`, total energy of the system

    The below columns are optional:
        - `cell`, supercell vectors of the system; this is typically used for periodic
          crystals, and not needed for molecules.
        - `pbc`, periodic boundary conditions of the system; this is typically used for
          crystals, and not needed for molecules.
        - `forces`, forces on the atoms
        - `stress`, stress tensor of the system
    """

    def __init__(
        self,
        filename: Path,
        target_names: list[str],
        r_cut: float = 5.0,
        atom_featurizer: Callable = None,
        root=".",
        transform=None,
        pre_transform=None,
        pre_filter=None,
        log: bool = True,
        column_names: Mapping[str, str] | None = None,
        save_processed: bool = False,
        species_map: SpeciesMap | None = None,
    ):
        """
        Args:
            species_map: Assign model-specific atom types once after loading.
            filename: Path to a JSON DataFrame or processed .pt dataset.
            r_cut: cutoff radius.
            target_names: names of the targets (e.g. energy, forces, stress) that will
                be extracted from the dataframe and stored in the data object.
            atom_featurizer: a callable that featurize atoms, e.g. convert atomic number
                to numerical values. If None, the atomic number is used.
            column_names: Optional mapping from CARNET's standard data names to source
                column names in the dataframe. For example,
                ``{"magmom": "magmom_ddec6"}`` reads the source column
                ``magmom_ddec6`` and stores it as ``magmom``.
            save_processed: Save graphs in root/processed/<stem>_processed_<path_hash>.pt.
                The hash identifies the resolved JSON path.
                The default root is the current working directory.
                Existing outputs are never overwritten. For .pt inputs, warn and
                ignore this flag. Defaults to False.
        """
        self.filename = str(Path(filename).expanduser().resolve())
        self.target_names = list(target_names)
        self.r_cut = r_cut
        self.atom_featurizer = atom_featurizer
        self.column_names = self._resolve_column_names(column_names)
        suffix = Path(self.filename).suffix.lower()
        if suffix not in (".json", ".pt"):
            raise ValueError("Dataset input must be a .json or .pt file.")
        if suffix == ".pt" and save_processed:
            warnings.warn(
                f"{self.filename} is already processed (.pt); "
                "ignoring save_processed=True for this file."
            )
            save_processed = False
        output = None
        if save_processed:
            path_hash = hashlib.blake2s(
                os.fsencode(self.filename), digest_size=8
            ).hexdigest()
            filename = f"{Path(self.filename).stem}_processed_{path_hash}.pt"
            output = Path(root).expanduser() / "processed" / filename
            if output.exists():
                raise FileExistsError(output)
        # No process() override: PyG must not search for or write automatic caches.
        super().__init__(root, transform, pre_transform, pre_filter, log=log)
        if suffix == ".pt":
            if any(
                fn is not None for fn in (atom_featurizer, pre_transform, pre_filter)
            ):
                raise ValueError("Preprocessing callbacks require JSON input.")
            payload = self.read_processed(self.filename)
            metadata = payload["metadata"]
            expected = self._metadata()
            for key in ("dataset", "r_cut", "dtype", *self._input_metadata()):
                if metadata.get(key) != expected[key]:
                    raise ValueError(f"Processed dataset has incompatible {key}.")
            if column_names is not None and metadata["columns"] != self.column_names:
                raise ValueError("Processed dataset has incompatible column mapping.")
            if not set(self.target_names).issubset(metadata["targets"]):
                raise ValueError("Processed dataset is missing requested targets.")
            targets = self._prepare_processed_targets(payload["data"])
            payload["data"]["y"] = {
                key: value
                for key, value in payload["data"]["y"].items()
                if key in targets
            }
            self._data = Config().update(payload["data"])
            self.slices = payload["slices"]
            if self.slices is not None:
                self.slices["y"] = {
                    key: value
                    for key, value in self.slices["y"].items()
                    if key in targets
                }
        else:
            data_list = self.read_data(self.filename)
            if pre_filter is not None:
                data_list = [data for data in data_list if pre_filter(data)]
            if pre_transform is not None:
                data_list = [pre_transform(data) for data in data_list]
            if not data_list:
                raise ValueError("Dataset contains no structures after preprocessing.")
            data, self.slices = self.collate(data_list)
            self._data = Config().update(data.to_dict())
            if output is not None:
                payload = {
                    "metadata": self._metadata(),
                    "data": self._data.to_dict(),
                    "slices": self.slices,
                }
                output.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=output.parent) as temporary:
                    torch.save(payload, temporary)
                    temporary.flush()
                    os.fsync(temporary.fileno())
                    # Publish only a complete file, without replacing an existing one.
                    os.link(temporary.name, output)

        if species_map is not None:
            self._data.atom_type = species_map.to_atom_type(self._data.atomic_number)
            if self.slices is not None:
                self.slices["atom_type"] = self.slices["atomic_number"]

    def _prepare_processed_targets(self, data: dict) -> set[str]:
        return set(self.target_names)

    @staticmethod
    def read_processed(path: str | Path) -> dict:
        """Read a processed dataset containing tensors and preprocessing metadata.

        Args:
            path: Path to a CarNet .pt dataset.

        Returns:
            Stored data, slices, and metadata.

        Raises:
            ValueError: If the file is not a supported processed dataset.
        """
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(payload, dict)
            or not {"metadata", "data", "slices"}.issubset(payload)
            or not isinstance(payload["metadata"], dict)
            or not {
                "dataset",
                "r_cut",
                "dtype",
                "targets",
                "columns",
            }.issubset(payload["metadata"])
            or not isinstance(payload["data"], dict)
            or not {"pos", "atomic_number", "edge_index", "y"}.issubset(payload["data"])
        ):
            raise ValueError("Unsupported processed dataset; regenerate it from JSON.")

        return payload

    def _input_metadata(self):
        return {}

    def _metadata(self) -> dict:
        return {
            "dataset": type(self).__name__,
            "r_cut": float(self.r_cut),
            "targets": self.target_names,
            "columns": self.column_names,
            **self._input_metadata(),
            "dtype": str(torch.get_default_dtype()),
        }

    def read_data(self, filename: str) -> list[Config]:
        """Read data from the file and return a list of Config objects."""
        raise NotImplementedError

    def get_atomic_number(self) -> list[int]:
        """Get all atomic number of the atoms in the data."""
        atom_numbers = set(self.atomic_number.tolist())
        return sorted(atom_numbers)

    def get_num_average_neigh(self) -> Tensor:
        """Number of neighbors for each atom averaged across the dataset.

        Returns:
             Scalar tensor.
        """
        return self.num_neigh.to(torch.get_default_dtype()).mean()

    @staticmethod
    def _resolve_column_names(column_names: Mapping[str, str] | None) -> dict[str, str]:
        if column_names is None:
            return dict(_DEFAULT_COLUMN_NAMES)

        invalid_keys = set(column_names) - set(_DEFAULT_COLUMN_NAMES)
        if invalid_keys:
            allowed_keys = ", ".join(sorted(_DEFAULT_COLUMN_NAMES))
            invalid_keys = ", ".join(sorted(invalid_keys))
            raise ValueError(
                "`column_names` keys should be standard CarNet data names. "
                f"Got unsupported keys: {invalid_keys}. "
                f"Allowed keys are: {allowed_keys}."
            )

        return {**_DEFAULT_COLUMN_NAMES, **column_names}


class DatasetIP(BaseDataset):
    """Spatial graphs and supervision for nonmagnetic interatomic potentials."""

    target_fields = {"energy", "forces", "stress"}

    def __init__(
        self,
        filename,
        target_names,
        r_cut: float = 5.0,
        atom_featurizer=None,
        root=".",
        transform=None,
        pre_transform=None,
        pre_filter=None,
        log: bool = True,
        column_names: Mapping[str, str] | None = None,
        save_processed: bool = False,
        reciprocal: bool = True,
        species_map: SpeciesMap | None = None,
    ):
        """
        Args:
            species_map: Attach model-specific compact types after loading the graphs.
            reciprocal: True requires reciprocal maps and False disables them.
            For all other args, see :class:`BaseDataset`.
        """
        unsupported = set(target_names) - self.target_fields
        if unsupported:
            raise ValueError(f"Unsupported IP targets: {sorted(unsupported)}")
        if reciprocal and Path(filename).suffix.lower() == ".json":
            pre_transform = (
                add_reciprocal_indices
                if pre_transform is None
                else Compose([pre_transform, add_reciprocal_indices])
            )
        super().__init__(
            filename=filename,
            target_names=target_names,
            r_cut=r_cut,
            atom_featurizer=atom_featurizer,
            root=root,
            transform=transform,
            pre_transform=pre_transform,
            pre_filter=pre_filter,
            log=log,
            column_names=column_names,
            save_processed=save_processed,
            species_map=species_map,
        )

        if reciprocal and "reciprocal_index" not in self._data:
            raise ValueError(
                "Missing reciprocal indices. Regenerate the processed dataset from JSON."
            )
        if not reciprocal and "reciprocal_index" in self._data:
            for key in ("reciprocal_index", "radial_row"):
                del self._data[key]
                if self.slices is not None:
                    del self.slices[key]

    def _prepare_processed_targets(self, data: dict) -> set[str]:
        targets = set(self.target_names)
        volumes = torch.linalg.det(data["cell"].reshape(-1, 3, 3))
        if not (torch.isfinite(volumes) & (volumes > 0)).all():
            raise ValueError(
                "Processed cell determinants must be finite and positive. Regenerate the dataset from JSON."
            )
        if "stress" in targets:
            targets.add("has_stress_label")

        return targets

    def read_data(self, filename: str) -> list[Config]:
        df = pd.read_json(filename, dtype={self.column_names["pbc"]: object})

        def process_a_row(row):
            y = {
                name: row.get(self.column_names[name])
                if name == "stress"
                else row[self.column_names[name]]
                for name in self.target_names
            }
            y = _to_numpy(y)

            if "energy" in y:
                y["energy"] = y["energy"].reshape(1)

            # stress can be a 3x3 array, or None (e.g. clusters and partially-periodic
            # structures, which carry no stress). _to_numpy passes None through.
            if "stress" in y:
                if y["stress"] is None or (
                    y["stress"].ndim == 0 and pd.isna(y["stress"].item())
                ):
                    # Create a dummy stress for batching, flag has_stress_label False.
                    warnings.warn(_MISSING_STRESS_WARNING)
                    y["stress"] = np.zeros((3, 3))
                    has_stress_label = np.asarray([False])
                elif y["stress"].shape == (3, 3) and np.isfinite(y["stress"]).all():
                    has_stress_label = np.asarray([True])
                else:
                    raise ValueError(
                        "Stress should be either a finite 3x3 array or None."
                    )
                y["has_stress_label"] = has_stress_label

            for name in ("energy", "forces", "stress"):
                if name in y:
                    y[name] = torch.as_tensor(y[name], dtype=torch.get_default_dtype())

            data = self._build_config(row, y)
            if (
                "stress" in y
                and y["has_stress_label"].item()
                and not data.has_input_volume.item()
            ):
                raise ValueError(
                    f"Structure {row.name}: a stress label requires a finite-volume reference cell."
                )

            return data

        configs = df.apply(process_a_row, axis=1).tolist()

        return configs

    def _build_config(self, row, y, **inputs):
        return Config.from_points(
            pos=np.asarray(row[self.column_names["coords"]]),
            atomic_number=np.asarray(row[self.column_names["atomic_number"]]),
            pbc=_optional_geometry_value(row.get(self.column_names["pbc"])),
            cell=_optional_geometry_value(row.get(self.column_names["cell"])),
            r_cut=self.r_cut,
            x=None,
            y=y,
            **inputs,
        )

    def get_mean_atomic_energy(self) -> Tensor:
        """Get the mean atomic energy.

        Returns:
             Scalar tensor.
        """
        return _get_mean_atomic_energy(self)

    def get_linear_fit_atomic_energy(self) -> tuple[dict[int, float], Tensor]:
        """Get the atomic energy per element by linear fitting.

        Returns:
            atomic_energy: Fitted shifts keyed by observed atomic number.
            fitted_energies: Fitted total energy for each configuration.
                Shape (n_configs,).
        """
        atomic_numbers = [config["atomic_number"].tolist() for config in self]
        energies = [config.y["energy"].item() for config in self]

        return linear_fit_atomic_energy(atomic_numbers, energies)

    def get_std_residual_atomic_energy(self, fitted_energies: Tensor) -> Tensor:
        """Get the std of per-atom residual energies after subtracting the fitted energy.

        Uses the full fitted energy (not just a per-element constant) so that the
        residuals are correct for both non-magnetic and magnetic models. std is used
        rather than RMS because the least-squares fit does not guarantee zero-mean
        per-atom residuals when configuration sizes vary.

        Args:
            fitted_energies: Fitted total energy for each configuration, as returned
                by :meth:`get_linear_fit_atomic_energy` or
                :meth:`get_linear_fit_atomic_energy_magnetic`. Shape (n_configs,).

        Returns:
            Scalar tensor with the std of residual per-atom energies.
        """
        return _get_std_residual_atomic_energy(self, fitted_energies)

    def get_root_mean_square_force(self) -> Tensor:
        """Get the root-mean-square force.

        Returns:
             Scalar tensor.
        """
        return _get_root_mean_square_force(self)


class DatasetIPMagnetic(DatasetIP):
    """IP graphs with required atomic moments and optional magnetic-force labels.

    Args:
        filename: JSON structures or processed graphs.
        target_names: Supervised quantities to load.
        collinear: Read signed scalar moments for collinear potentials.
        magmom_format: Collinear moment representation (scalar, x, y, or z).
        magnetic_forces_format: Representation of requested collinear force labels.
        **kwargs: Shared graph and storage options accepted by DatasetIP.
    """

    target_fields = DatasetIP.target_fields | {"magnetic_forces"}

    def __init__(
        self,
        filename,
        target_names,
        *,
        collinear=False,
        magmom_format=None,
        magnetic_forces_format=None,
        **kwargs,
    ):
        if collinear:
            self.magmom_format = magmom_format
            self.magnetic_forces_format = magnetic_forces_format
            formats = [magmom_format]
            if "magnetic_forces" in target_names:
                formats.append(magnetic_forces_format)
            if any(not fmt or fmt == "vector" for fmt in formats):
                raise ValueError(
                    "Collinear magnetic data requires a scalar format or a Cartesian axis for each magnetic column."
                )
            axes = {fmt for fmt in formats if fmt in ("x", "y", "z")}
            if len(axes) > 1:
                raise ValueError(
                    "Vector moments and magnetic forces must use the same collinear axis."
                )
        elif magmom_format is not None or magnetic_forces_format is not None:
            raise ValueError("Moment formats are only used for collinear data.")
        else:
            self.magmom_format = self.magnetic_forces_format = "vector"

        super().__init__(filename, target_names, **kwargs)

    def _input_metadata(self):
        fields = {"magmom_format": self.magmom_format}
        if "magnetic_forces" in self.target_names:
            fields["magnetic_forces_format"] = self.magnetic_forces_format

        return {
            key: "scalar" if value in ("s", "scalar") else value
            for key, value in fields.items()
        }

    def _build_config(self, row, y):
        if "magnetic_forces" in y:
            y["magnetic_forces"] = magnetic_tensor(
                y["magnetic_forces"],
                self.magnetic_forces_format,
                len(row[self.column_names["coords"]]),
                dtype=torch.get_default_dtype(),
            )

        return super()._build_config(
            row,
            y,
            magmom=row[self.column_names["magmom"]],
            magmom_format=self.magmom_format,
        )

    def get_linear_fit_atomic_energy_magnetic(
        self,
        degree: int,
        m_cut: Tensor,
        squared: bool = False,
    ) -> tuple[dict[int, list[float]], Tensor]:
        """Fit the one-body magnetic energy E_{0,z}(|m|) via Chebyshev linear regression.

        Works for both vector (Na, 3) and collinear scalar (Na,) moments; ``|m|`` is the
        per-atom magnitude in either case.

        Args:
            degree: Max Chebyshev polynomial degree.
            m_cut: Magnitude cutoff of the moment. A 0-D tensor or a per-species
                ``(max_Z+1,)`` tensor indexed by atomic number; per-species values keep
                the fit's normalization consistent with the model's
                :class:`OneBodyMagneticEnergy`.
            squared: If True, expand in ``(|m|/m_cut)^2`` instead of ``|m|/m_cut``, which
                makes the energy smooth at ``m = 0``. Must match the ``squared`` setting
                of the model's :class:`OneBodyMagneticEnergy`.

        Returns:
            W: Lists of degree+1 coefficients keyed by observed atomic number.
            fitted_energies: Fitted total energy for each configuration.
                Shape (n_configs,).
        """
        atomic_numbers, magmom_magnitudes, energies = [], [], []
        for config in self:
            atomic_numbers.append(config["atomic_number"].tolist())
            magnitude = _magmom_magnitude(config.magmom)
            magmom_magnitudes.append(magnitude**2 if squared else magnitude)
            energies.append(config.y["energy"].item())

        # Expanding |m|^2 over [0, m_cut^2] is the same as expanding (|m|/m_cut)^2
        # over [0, 1].
        if squared:
            m_cut = m_cut**2

        return linear_fit_atomic_energy_magnetic(
            atomic_numbers, magmom_magnitudes, energies, degree, m_cut
        )

    def get_magmom_rms(self) -> Tensor:
        """Global RMS ||magmom|| as a scalar, averaged across all atoms and species.

        Returns a scalar tensor.  Use this for ``magmom_polyadics_mode="by_dataset"``.

        Raises:
            ValueError: If all magnetic moments in the dataset are zero.
        """
        sq_sum = torch.tensor(0.0)
        count = 0
        for config in self:
            magmom = config.magmom  # (Na, 3)
            sq_sum += magmom.pow(
                2
            ).sum()  # sum of all squared components = sum of ||m_i||^2
            count += magmom.shape[0]
        rms = (sq_sum / count).sqrt()
        _check_nonzero_magmom_rms(rms)

        return rms

    def get_magmom_rms_per_species(
        self,
        atomic_numbers: list[int],
        floor_fraction: float = 0.1,
    ) -> Tensor:
        """Per-species RMS ||magmom||, with a floor to handle non-magnetic species.

        Returns a tensor of shape ``(max(atomic_numbers)+1,)`` indexed by atomic number.
        Species whose RMS falls below
        ``floor_fraction * global_rms`` are clamped to that floor, preventing
        near-zero division for non-magnetic species.
        Use this for ``magmom_polyadics_mode="by_species"``.

        Args:
            atomic_numbers: Ordered list of unique atomic numbers.
            floor_fraction: Minimum allowed per-species RMS as a fraction of the
                global RMS.  Default 0.1.

        Returns:
            Tensor of shape ``(max(atomic_numbers)+1,)``.

        Raises:
            ValueError: If all magnetic moments in the dataset are zero.
        """
        max_z = max(atomic_numbers)

        sq_sum = torch.zeros(max_z + 1)
        counts = torch.zeros(max_z + 1)
        for config in self:
            norms_sq = _magmom_magnitude(config.magmom) ** 2  # (Na,)
            atomic_number = config["atomic_number"]
            sq_sum.scatter_add_(0, atomic_number, norms_sq)
            counts.scatter_add_(0, atomic_number, torch.ones(len(atomic_number)))

        rms_per_species = (sq_sum / counts.clamp_min(1)).sqrt()

        # Global RMS weighted by counts (same formula as get_magmom_rms).
        global_rms = (sq_sum.sum() / counts.sum()).sqrt()
        _check_nonzero_magmom_rms(global_rms)
        rms_per_species.clamp_(min=global_rms * floor_fraction)

        return rms_per_species

    def get_magmom_value_range(
        self,
        atomic_numbers: list[int],
        fill_absent_with_global: bool = False,
    ) -> dict:
        """Per-species and global min/max of the moment magnitude over the dataset.

        The range is over the per-atom magnitude ``|m| >= 0``, for both vector (Na, 3)
        and collinear scalar (Na,) moments.

        Args:
            atomic_numbers: Ordered list of unique atomic numbers.
            fill_absent_with_global: If True, slots in the per-species tensors for
                atomic numbers not present in the dataset are filled with
                ``global_min`` / ``global_max`` instead of the ``-inf`` / ``+inf``
                sentinels left by the scatter-reduce. Defaults to False (honest
                sentinels).

        Returns:
            Dict with:
                - ``per_species_min`` / ``per_species_max``: tensors of shape
                  ``(max(atomic_numbers)+1,)``, indexed by atomic number. Absent slots
                  hold ``±inf`` (default) or the global value (when
                  ``fill_absent_with_global=True``).
                - ``global_min`` / ``global_max``: floats over all atoms.
        """
        max_z = max(atomic_numbers)
        present_z = torch.tensor(atomic_numbers, dtype=torch.long)
        per_species_min = torch.full((max_z + 1,), float("inf"))
        per_species_max = torch.full((max_z + 1,), float("-inf"))
        for config in self:
            vals = _magmom_magnitude(config.magmom)  # (Na,)
            per_species_min.scatter_reduce_(
                0, config["atomic_number"], vals, reduce="amin", include_self=True
            )
            per_species_max.scatter_reduce_(
                0, config["atomic_number"], vals, reduce="amax", include_self=True
            )

        global_min = per_species_min[present_z].min().item()
        global_max = per_species_max[present_z].max().item()
        if fill_absent_with_global:
            per_species_min[per_species_min.isinf()] = global_min
            per_species_max[per_species_max.isinf()] = global_max

        return {
            "per_species_min": per_species_min,
            "per_species_max": per_species_max,
            "global_min": global_min,
            "global_max": global_max,
        }


class ConcatDatasetIP(ConcatDataset):
    """Concatenate interatomic-potential datasets while retaining their statistics API.

    This dataset is used when a training epoch draws from separate primary and replay
    files. Items remain in source order, so samplers can address each source by a
    contiguous index range. Dataset-derived model parameters can still be resolved from
    the combined data through the same methods exposed by :class:`DatasetIP`.

    Args:
        datasets: Interatomic-potential datasets to concatenate, in index order.
    """

    get_mean_atomic_energy = DatasetIP.get_mean_atomic_energy
    get_linear_fit_atomic_energy = DatasetIP.get_linear_fit_atomic_energy
    get_std_residual_atomic_energy = DatasetIP.get_std_residual_atomic_energy
    get_root_mean_square_force = DatasetIP.get_root_mean_square_force

    def get_atomic_number(self) -> list[int]:
        """Return the sorted union of atomic numbers in all source datasets."""
        atomic_numbers = set()
        for dataset in self.datasets:
            atomic_numbers.update(dataset.get_atomic_number())

        return sorted(atomic_numbers)

    def get_num_average_neigh(self) -> Tensor:
        """Return the atom-weighted mean neighbor count over all source datasets."""
        total_neighbors = torch.tensor(0.0)
        total_atoms = 0
        for config in self:
            total_neighbors += config.num_neigh.sum()
            total_atoms += config.num_neigh.numel()

        return total_neighbors / total_atoms


class ConcatDatasetIPMagnetic(ConcatDatasetIP):
    """Compute magnetic training statistics over the combined primary and replay graphs."""

    get_linear_fit_atomic_energy_magnetic = (
        DatasetIPMagnetic.get_linear_fit_atomic_energy_magnetic
    )
    get_magmom_rms = DatasetIPMagnetic.get_magmom_rms
    get_magmom_rms_per_species = DatasetIPMagnetic.get_magmom_rms_per_species
    get_magmom_value_range = DatasetIPMagnetic.get_magmom_value_range


class DatasetTensor(BaseDataset):
    """Dataset for tensor property prediction."""

    def read_data(self, filename: str) -> list[Config]:
        df = pd.read_json(filename, dtype={"pbc": object})

        def process_a_row(row):
            y = self._read_targets(row)

            # TODO, this is hard coded for `full` and `voigt` tensors
            for k, v in y.items():
                if k.endswith("_full"):
                    # TODO, this is hard coded for `atomic tensor`, we do not need a
                    #   new dim for batching.
                    if "shielding" in k:
                        y[k] = v
                    else:
                        # Add additional dim for batching for `structure tensor`.
                        y[k] = np.expand_dims(v, 0)

                if k.endswith("_voigt"):
                    # Add additional dim for batching, and flatten the tensor dim
                    # We need the flattening for metrics computing, where the
                    # prediction has flattened tensor dim.
                    y[k] = v.reshape(1, -1)

            cell = _optional_geometry_value(row.get("cell"))
            pbc = _optional_geometry_value(row.get("pbc"))

            data = Config.from_points(
                pos=np.asarray(row["coords"]),
                atomic_number=np.asarray(row["atomic_number"]),
                pbc=pbc,
                cell=cell,
                r_cut=self.r_cut,
                x=None,
                y=y,
                include_edge_vector=True,
            )

            return data

        configs = df.apply(process_a_row, axis=1).tolist()

        return configs

    def _read_targets(self, row):
        return _to_numpy({name: row[name] for name in self.target_names})

    def get_shift_and_scale_tensors(
        self,
    ) -> tuple[dict[int, Tensor], dict[int, Tensor]]:
        """Get the shift and scale of tensors of natural tensors.

        Shift is only defined for rank-0 tensors, and it is computed as the mean of
        the rank-0 tensors.

        Scale are computed for all tensors. For rank-0 tensor, it is the standard
        deviation. For tensors of rank > 0, it is the root-mean-square of the tensor
        elements.

        Tensors in self.y of different ranks all have the same shape: (B, F, T), where:
        `B` is batch dimension, which is always 1 for all the tensors.
        `F` number of natural tensors (namely seniority) of the tensor decomposition.
        `T` is the number of tensor elements, and T = 3^l, where l is the rank of the
        natural tensor.
        For example, an elastic tensor can be decomposed to two rank-0 natural tensors,
        two rank-2 natural tensors, and one rank-4 natural tensor. Then F=2,
        T = 1 for rank-0 tensors; F=2, T = 9 for rank-2 tensors; F=1, T=81 for rank-4
        tensors.

        In this function, we compute the shift/scale separately for each dim in `F`,
        and the statistics are computed from the `T` dimension.

        Returns:
            shifts: {rank, value}. Currently, only rank-0 tensors have shift. The shape
                of the value tensor is  (F, 1).
            scales: {rank: value}. The shape of the value tensor is (F, 1).
        """
        # TODO, this is hard coded, we get the natural tensor by name search
        target_names = [n for n in self.target_names if n.endswith("_natural")]
        if len(target_names) != 1:
            raise RuntimeError("Only one target name is allowed.")

        return _get_tensor_shifts_and_scales(self, target_names[0])


class DatasetAtomicScalar(DatasetTensor):
    """Read a flat property as one rank-zero tensor per atom.

    Pass ``target_name=None`` to load only the graph inputs for prediction.
    """

    def __init__(self, filename, target_name, species_map, **kwargs):
        self.target_column = target_name
        self.num_atom_types = len(species_map.atomic_numbers_by_type)
        targets = [] if target_name is None else [target_name + "_natural"]
        super().__init__(filename, targets, species_map=species_map, **kwargs)

    def _read_targets(self, row):
        if self.target_column is None:
            return {}

        values = np.asarray(row[self.target_column], dtype=float)
        if values.shape != (len(row["atomic_number"]),):
            raise ValueError(f"{self.target_column} must contain one scalar per atom.")

        return {self.target_names[0]: {"0": values.reshape(-1, 1, 1)}}

    def get_shift_and_scale_tensors(self):
        """Return the per-species mean and population standard deviation at rank zero."""
        values = self._data.y[self.target_names[0]]["0"]
        types = self._data.atom_type
        shifts = values.new_zeros(self.num_atom_types, 1, 1)
        scales = torch.ones_like(shifts)
        for species in types.unique():
            std, mean = torch.std_mean(values[types == species], correction=0)
            shifts[species] = mean
            if std > 0:
                scales[species] = std

        return {0: shifts}, {0: scales}


class DatasetMultiTask(DatasetTensor):
    """
    An extension of DatasetTensor to handle multiple tensor targets.
    """

    def get_shift_and_scale_tensors(
        self,
    ) -> tuple[dict[str, dict[int, Tensor]], dict[str, dict[int, Tensor]]]:

        shifts = {}
        scales = {}

        # energy
        shifts["energy"] = _get_mean_atomic_energy(self)
        scales["energy"] = _get_root_mean_square_force(self)

        # TODO, this is hard coded, we get the natural tensor by name search
        target_names = [n for n in self.target_names if n.endswith("_natural")]

        for name in target_names:
            s, c = _get_tensor_shifts_and_scales(self, name)
            shifts[name] = s
            scales[name] = c

        return shifts, scales


def _optional_geometry_value(value):
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None

    return value


def _to_numpy(d):
    """
    Convert values to numpy arrays.

    The values can be given as dictionary values, and the dictionary can be nested.
    A ``None`` value is passed through as ``None`` (e.g. a missing stress) rather than
    being wrapped into a 0-d object array, so callers can test it with ``is None``.
    """

    if isinstance(d, dict):
        return {k: _to_numpy(v) for k, v in d.items()}
    elif d is None:
        return None
    else:
        return np.asarray(d)


def _get_mean_atomic_energy(self) -> Tensor:
    """Compute the mean per-atom energy across the dataset.

    Args:
        self: A dataset whose items expose ``y["energy"]`` and ``pos``.

    Returns:
        Scalar tensor with the mean atomic energy.
    """
    energies = []
    for config in self:
        energies.append(config.y["energy"] / len(config["pos"]))

    return torch.tensor(energies).mean()


def _get_std_residual_atomic_energy(self, fitted_energies: Tensor) -> Tensor:
    """Compute the std of per-atom residual energies after subtracting the fitted energy.

    Args:
        self: A dataset whose items expose ``y["energy"]`` and ``pos``.
        fitted_energies: Fitted total energy for each configuration, as returned by
            :func:`linear_fit_atomic_energy` or
            :func:`linear_fit_atomic_energy_magnetic`. Shape (n_configs,).

    Returns:
        Scalar tensor with the std of residual per-atom energies.
    """
    residuals = []
    for i, config in enumerate(self):
        n_atoms = len(config["pos"])
        residuals.append((config.y["energy"] - fitted_energies[i]) / n_atoms)

    return torch.stack(residuals).std()


def _get_root_mean_square_force(self) -> Tensor:
    """Compute the root-mean-square force across the dataset.

    Args:
        self: A dataset whose items expose ``y["forces"]`` and ``pos``.

    Returns:
        Scalar tensor with the RMS force.
    """
    s = 0
    n = 0
    for config in self:
        s += config.y["forces"].pow(2).sum()
        n += 3 * len(config["pos"])

    rms = (s / n) ** 0.5

    return rms


def linear_fit_atomic_energy(
    atomic_number: list[list[int]], energy: list[float]
) -> tuple[dict[int, float], Tensor]:
    """
    Perform a linear fit to get the atomic energy per element.

    Args:
        atomic_number: list of atomic numbers for each configuration.
        energy: total energy for each configuration.

    Returns:
        atomic_energy: Fitted shifts keyed by observed atomic number.
        fitted_energies: Fitted total energy for each configuration. Shape (n_configs,).
    """
    # Get unique atomic numbers and create mapping between atomic number and index
    species = sorted({z for atoms in atomic_number for z in atoms})
    atomic_number_to_idx = {z: i for i, z in enumerate(species)}

    # Prepare feature matrix X, where X[i, j] is the count of element j in config i.
    # Note, j is the index, not the atomic number
    X = []
    for am in atomic_number:
        indices = [atomic_number_to_idx[z] for z in am]
        x = np.bincount(indices, minlength=len(species))
        X.append(x)

    X = np.array(X)

    # Fit X*a = y to get atomic energy, intercept should not be used
    model = LinearRegression(fit_intercept=False)
    model.fit(X, energy)

    atomic_energy = dict(zip(species, model.coef_.tolist(), strict=True))
    fitted_energies = torch.tensor(model.predict(X), dtype=torch.get_default_dtype())

    return atomic_energy, fitted_energies


def linear_fit_atomic_energy_magnetic(
    atomic_number: list[list[int]],
    magmom_magnitude: list[Tensor],
    energy: list[float],
    degree: int,
    m_cut: Tensor,
) -> tuple[dict[int, list[float]], Tensor]:
    """Fit the one-body magnetic energy E_{0,z}(|m|) = Σ_n W[z,n] T_n(|m|).

    Uses ChebyshevBasis (normalized over [0, m_cut]) to compute per-atom features,
    accumulates them per species per configuration, then solves the linear system
    via torch.linalg.lstsq.

    Args:
        atomic_number: Per-config lists of atomic numbers.
        magmom_magnitude: Per-config 1D tensors of ||m_i|| for each atom.
        energy: Total energy per configuration.
        degree: Max Chebyshev polynomial degree; number of basis functions = degree+1.
        m_cut: Magnitude cutoff for Chebyshev normalization (r_min=0, r_max=m_cut).
            A 0-D tensor or a per-species ``(max_Z+1,)`` tensor indexed by atomic
            number. Per-species values match the model's
            :class:`~carnet.model.readout.OneBodyMagneticEnergy`.

    Returns:
        W: Lists of degree+1 coefficients keyed by observed atomic number.
        fitted_energies: Fitted total energy for each configuration. Shape (n_configs,).
    """
    basis = ChebyshevBasis(degree=degree, r_max=m_cut)
    # Per-species cutoff is indexed by atomic number; pass each atom's Z as idx.
    per_species_cutoff = m_cut.ndim > 0

    species = sorted({z for atoms in atomic_number for z in atoms})
    z_to_idx = {z: i for i, z in enumerate(species)}
    n_species = len(species)
    n_basis = degree + 1

    # Feature matrix X: shape (n_configs, n_species * n_basis)
    # Column layout: [species0·T0, species0·T1, ..., species1·T0, ...]
    # X[c, s*n_basis + n] = Σ_{i: z_i=z_s} T_n(|m_i|) for config c
    X = []
    with torch.no_grad():
        for am_list, mags in zip(atomic_number, magmom_magnitude):
            z_idx = (
                torch.tensor(am_list, dtype=torch.long) if per_species_cutoff else None
            )
            cheb = basis(mags.float(), idx=z_idx)  # (Na, n_basis)
            species_idx = torch.tensor([z_to_idx[z] for z in am_list], dtype=torch.long)
            row = torch.zeros(n_species, n_basis)
            row.index_add_(0, species_idx, cheb)
            X.append(row.view(-1))

    X = torch.stack(X)  # (n_configs, n_species * n_basis)
    y = torch.tensor(energy, dtype=torch.float32)

    # Solve X @ w = y in least-squares sense (no intercept)
    result = torch.linalg.lstsq(X, y)
    coefs = result.solution.reshape(n_species, n_basis)

    W = dict(zip(species, coefs.tolist(), strict=True))
    fitted_energies = (X @ result.solution).to(torch.get_default_dtype())

    return W, fitted_energies


def _get_tensor_shifts_and_scales(self, name):
    """
    Each tensor in self.y[name] has shape (B, F, T), where:
      - B is the number of batches, which is 1 for structure tensors, and can be > 1 for
        atomic tensors where each configuration consists of multiple atomic tensors;
      - F is the number of natural tensors (namely seniority) of the same rank. For
        example, an elastic tensor can be decomposed to two rank-0 natural tensors,
        two rank-2 natural tensors, and one rank-4 natural tensor. Then for rank-0 and
        rank-2 tensors, F=2; for rank-4 tensors, F=1.
      - T is the number of tensor elements, which is 3^l, where l is the rank of the
        natural tensor.

    For rank=0, we compute a shift and scale.
      - shift: mean over all values in the dataset
      - scale: standard deviation over values in the dataset
    For each rank>0, we compute the root-mean-square of all tensor norms (not elements)
    in the dataset. This will ensure that each rank has equal weight during training.
      Roughly, doing the following:
        scale = sqrt( sum(tensor_elements^2) / (N * B * F))
    where N is the number of configurations. Note, no T in the denominator, because we
    are normalizing by the tensor norm, not the tensor elements.


    """
    # Note, the key of y[name] is an integer that is represented as a string
    rank_0_vals = []
    scales = {rank: 0 for rank, _ in self[0].y[name].items() if rank != "0"}
    num_rank_n = {rank: 0 for rank in scales.keys()}

    for config in self:
        d = config.y[name]
        for rank, val in d.items():
            assert val.ndim == 3, "The tensor should have 3 dimensions: (B, F, T)."
            if rank == "0":
                rank_0_vals.append(val)
            else:
                # sum of squares over B, F, T dims
                scales[rank] += val.pow(2).sum()
                num_rank_n[rank] += val.shape[0] * val.shape[1]  # B * F

    scales = {int(rank): (v / num_rank_n[rank]).sqrt() for rank, v in scales.items()}

    # Scale and shift of rank 0 tensors
    if rank_0_vals:
        rank_0_vals = torch.cat(rank_0_vals)
        scales[0] = torch.std(rank_0_vals)
        shifts = {0: torch.mean(rank_0_vals)}
    else:
        shifts = {}

    return shifts, scales


def _magmom_magnitude(magmom: Tensor) -> Tensor:
    """Per-atom moment magnitude for vector (Na, 3) or collinear scalar (Na,) moments.

    Returns:
        Tensor of shape (Na,).
    """
    return magmom.reshape(magmom.shape[0], -1).norm(dim=-1)


def _check_nonzero_magmom_rms(rms: Tensor) -> None:
    """Reject a zero RMS moment, for which a dataset-derived scale is undefined.

    Raises:
        ValueError: If ``rms`` is zero.
    """
    if rms == 0:
        raise ValueError(
            "All magnetic moments in the dataset are zero; a dataset-derived "
            "`magmom_scale` is undefined."
        )


if __name__ == "__main__":
    import carnet

    root = Path(carnet.__file__).parents[2] / "example" / "dataset"
    filename = root / "SiC.json"
    dataset = DatasetIP(filename=filename, target_names=["energy", "forces"], log=False)

    for d in dataset:
        print(d)

    y = 1
