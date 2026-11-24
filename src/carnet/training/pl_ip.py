"""Lightning model for interatomic potential.

This is supposed to be used with the `carnet.model.ip.InteratomicPotential` or
`carnet.model.ip.InteratomicPotentialMagnetic` model.

A single :class:`InteratomicPotentialLitModule` handles both cases:

- **Standard** (``z2_sym_mode="none"`` or ``"parity"``): set ``magnetic_forces_ratio``
  to 0 (or omit it) in the loss config.
- **Magnetic** (``z2_sym_mode="time_reversal"``): set ``magnetic_forces_ratio > 0``
  in the loss config. The module will automatically enable magmom gradient tracking
  and magnetic-force loss/metrics — mirroring how stress is handled.
"""

from itertools import chain
from typing import Any

import torch
from ema_pytorch import EMA
from lightning import LightningModule
from lightning.pytorch.cli import instantiate_class
from torch import nn
from torchmetrics import MeanAbsoluteError, MeanSquaredError

from carnet.data.data import get_edge_vec_batch
from carnet.data.sampler import ReplaySampler
from carnet.model.force_stress import (
    apply_strain,
    compute_forces,
    compute_forces_magnetic_forces,
    compute_forces_stress,
    compute_forces_stress_magnetic_forces,
    compute_magnetic_forces,
)

from .loss import HuberLoss, validate_huber_delta


class InteratomicPotentialLitModule(LightningModule):
    """Lightning wrapper for interatomic potential training.

    Supports energy + forces + (optional) stress + (optional) magnetic forces.
    Stress and magnetic forces are enabled by setting their respective ratios > 0
    in ``loss_hparams``.
    """

    def __init__(
        self,
        model: nn.Module,
        loss_hparams: dict[str, float] = None,
        metrics_hparams: dict[str, float] = None,
        ema_hparams: dict[str, Any] = None,
        optimizer_hparams: dict[str, Any] = None,
        lr_scheduler_hparams: dict[str, Any] = None,
        other_hparams: dict[str, Any] = None,
    ):
        """
        Args:
            model: PyTorch model (InteratomicPotential or InteratomicPotentialMagnetic).
            other_hparams: Run configuration saved with the checkpoint. The data section
                supplies the supported species and graph cutoff for ZBL validation.
        """
        super().__init__()

        self.save_hyperparameters(ignore=["model"])

        data_config = (other_hparams or {}).get("data")
        if getattr(model, "zbl", None) is not None and data_config is not None:
            model.zbl.validate_cutoff(
                data_config["atomic_number"], data_config["r_cut"]
            )

        self.model = model
        self.loss_hparams = loss_hparams
        self.metrics_hparams = metrics_hparams
        self.optimizer_hparams = optimizer_hparams
        self.lr_scheduler_hparams = lr_scheduler_hparams
        self.ema_hparams = ema_hparams
        self.ema = EMA(self.model, **self.ema_hparams)

        # Which optional loss terms are active determines both the metrics built
        # below and (for huber) which per-property `delta` keys are required.
        self.need_forces = self.loss_hparams.get("forces_ratio", 0.0) > 1e-6
        self.need_stress = self.loss_hparams.get("stress_ratio", 0.0) > 1e-6
        self.need_magnetic_forces = (
            self.loss_hparams.get("magnetic_forces_ratio", 0.0) > 1e-6
        )

        # A separate loss callable per property so energy, forces, stress, and magnetic
        # forces can each use their own loss. mse / mae are identical for every property;
        # for huber, `delta` must be a dict keyed by property, each value either a scalar
        # or a stepwise schedule `{threshold: [...], delta: [...]}` (see
        # carnet.training.loss).
        loss_type = self.loss_hparams.get("type", None)
        if loss_type == "mse":
            fn = nn.functional.mse_loss
            self.energy_loss_fn = fn
            self.forces_loss_fn = fn
            self.stress_loss_fn = fn
            self.magnetic_forces_loss_fn = fn
        elif loss_type == "mae":
            fn = nn.functional.l1_loss
            self.energy_loss_fn = fn
            self.forces_loss_fn = fn
            self.stress_loss_fn = fn
            self.magnetic_forces_loss_fn = fn
        elif loss_type == "huber":
            delta = self.loss_hparams.get("delta", None)
            keys = (
                ["energy"]
                + (["forces"] if self.need_forces else [])
                + (["stress"] if self.need_stress else [])
                + (["magnetic_forces"] if self.need_magnetic_forces else [])
            )
            delta = validate_huber_delta(delta, keys)
            self.energy_loss_fn = HuberLoss(delta["energy"])
            self.forces_loss_fn = (
                HuberLoss(delta["forces"]) if self.need_forces else None
            )
            self.stress_loss_fn = (
                HuberLoss(delta["stress"]) if self.need_stress else None
            )
            self.magnetic_forces_loss_fn = (
                HuberLoss(delta["magnetic_forces"])
                if self.need_magnetic_forces
                else None
            )
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        self.metrics_type = self.metrics_hparams.get("type", None)
        if self.metrics_type == "mae":
            MetricClass = MeanAbsoluteError
        elif self.metrics_type == "mse":
            MetricClass = MeanSquaredError
        else:
            raise ValueError(f"Unknown metrics type: {self.metrics_type}")

        modes = ["train", "val", "test", "val_ema", "test_ema"]

        self.energy_metric = nn.ModuleDict(
            {f"metrics_{mode}": MetricClass() for mode in modes}
        )

        if self.need_forces:
            self.forces_metric = nn.ModuleDict(
                {f"metrics_{mode}": MetricClass() for mode in modes}
            )
        else:
            self.forces_metric = None

        if self.need_stress:
            self.stress_metric = nn.ModuleDict(
                {f"metrics_{mode}": MetricClass() for mode in modes}
            )
        else:
            self.stress_metric = None

        if self.need_magnetic_forces:
            self.magnetic_forces_metric = nn.ModuleDict(
                {f"metrics_{mode}": MetricClass() for mode in modes}
            )
        else:
            self.magnetic_forces_metric = None

    def forward(self, batch):
        return self._forward(batch, self.model)

    def forward_ema(self, batch):
        """Same as `forward`, but use the EMA model instead of the original model."""
        return self._forward(batch, self.ema)

    def _forward(self, batch, func):
        """Compute energy, forces, and (optionally) stress and/or magnetic forces."""

        # Note: edge_vector must be computed here rather than in the DataLoader.
        # Computing it earlier would break the autograd graph during multiprocessing
        # serialization and data transfer. As a result, edge_vector becomes leaf nodes
        # in the autograd graph (instead of being connected to `pos`), preventing the
        # computation of forces via gradients of energy w.r.t. positions.
        # We compute it here after setting `requires_grad` to ensure forces (gradients)
        # can be correctly derived.

        # requires_grad to enable force computation
        pos = batch.pos
        if self.need_forces or self.need_stress:
            pos.requires_grad_(True)

        cell = batch.cell if hasattr(batch, "cell") else None
        if cell is not None:
            cell = cell.reshape(-1, 3, 3)  # (B*3, 3) -> (B, 3, 3)

        # Need stress calculation
        if self.need_stress:
            if cell is not None:
                # apply strain and get strained positions and cell
                strain, strained_pos, strained_cell = apply_strain(
                    pos, cell, batch.batch
                )
                pos = strained_pos
                cell = strained_cell
            else:
                raise RuntimeError("Need stress but cell is not provided in the batch.")
        else:
            strain = None

        edge_vector = get_edge_vec_batch(
            pos, batch.shift_vector, cell, batch.edge_index, batch.batch
        )

        # Build model call kwargs
        call_kwargs = dict(
            edge_vector=edge_vector,
            edge_idx=batch.edge_index,
            atom_type=batch.atom_type,
            num_atoms=batch.num_atoms,
            atomic_number=batch.atomic_number,
            batch=batch.batch,
        )
        if (
            hasattr(batch, "reciprocal")
            and getattr(getattr(self.model, "backbone", None), "radial_sharing", None)
            == "reciprocal"
        ):
            call_kwargs["reciprocal"] = batch.reciprocal
        if hasattr(batch, "prediction_head"):
            call_kwargs["prediction_head"] = batch.prediction_head

        # Magmom on atoms
        magmom = batch.y.get("magmom") if batch.y is not None else None

        # requires_grad to enable magnetic-force computation
        if self.need_magnetic_forces:
            magmom.requires_grad_(True)

        # Needed by magnetic models, not all
        if magmom is not None:
            call_kwargs["magmom"] = magmom

        e_pred, _ = func(**call_kwargs)

        if self.need_magnetic_forces and self.need_stress:
            f_pred, s_pred, mf_pred = compute_forces_stress_magnetic_forces(
                e_pred, pos, magmom, cell, strain, self.training
            )
        elif self.need_stress:
            f_pred, s_pred = compute_forces_stress(
                e_pred, pos, cell, strain, self.training
            )
            mf_pred = None
        elif self.need_magnetic_forces and self.need_forces:
            f_pred, mf_pred = compute_forces_magnetic_forces(
                e_pred, pos, magmom, self.training
            )
            s_pred = None
        elif self.need_magnetic_forces:
            mf_pred = compute_magnetic_forces(e_pred, magmom, self.training)
            f_pred = s_pred = None
        elif self.need_forces:
            f_pred = compute_forces(e_pred, pos, self.training)
            s_pred = None
            mf_pred = None
        else:
            f_pred = None
            s_pred = None
            mf_pred = None

        return e_pred, f_pred, s_pred, mf_pred

    def on_train_start(self):
        """Reject a requested stress objective with no training stress labels.

        Raises:
            ValueError: If stress is requested but no training structure is labeled.
        """
        if self.need_stress:
            loader = self.trainer.train_dataloader
            dataset = loader.dataset
            sampler = getattr(loader.batch_sampler, "sampler", loader.sampler)
            indices = range(len(dataset))
            if isinstance(sampler, ReplaySampler):
                indices = chain(
                    range(sampler.primary_size)
                    if sampler.primary_samples_per_epoch
                    else (),
                    range(sampler.primary_size, len(dataset))
                    if sampler.replay_samples_per_epoch
                    else (),
                )
            for index in indices:
                data = dataset[index]
                if "stress" in data.y and data.y["has_stress_label"].any():
                    break
            else:
                raise ValueError(
                    "Stress training is requested, but the training dataset has no "
                    "stress labels. Provide stress labels or set stress_ratio=0."
                )

    def training_step(self, batch, batch_idx):

        e_ref = batch.y["energy"]
        f_ref = batch.y.get("forces", None)
        s_ref = batch.y.get("stress", None)
        mf_ref = batch.y.get("magnetic_forces", None)

        num_atoms = batch.num_atoms
        batch_size = batch.num_graphs

        e_pred, f_pred, s_pred, mf_pred = self(batch)

        # select only the samples that have stress labels
        if self.need_stress and s_ref is not None:
            s_ref = s_ref.reshape(-1, 3, 3)  # (B*3, 3) -> (B, 3, 3)

            # bool to indicate whether a config has stress, shape (B,)
            has_stress_label = batch.y["has_stress_label"]
            s_pred = s_pred[has_stress_label]
            s_ref = s_ref[has_stress_label]

        losses = self.compute_loss(
            e_pred, f_pred, s_pred, e_ref, f_ref, s_ref, num_atoms, mf_pred, mf_ref
        )
        metrics = self.compute_metrics(
            e_pred,
            f_pred,
            s_pred,
            e_ref,
            f_ref,
            s_ref,
            num_atoms,
            "train",
            mf_pred,
            mf_ref,
        )
        self.log_dict(
            {**losses, **metrics},
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        return losses["train/loss_total"]

    def validation_step(self, batch, batch_idx):
        self._val_test_step(batch, batch_idx, mode="val")

    def test_step(self, batch, batch_idx):
        self._val_test_step(batch, batch_idx, mode="test")

    def _val_test_step(self, batch, batch_idx, mode: str):
        with torch.enable_grad():
            e_ref = batch.y["energy"]
            f_ref = batch.y.get("forces", None)
            s_ref = batch.y.get("stress", None)
            mf_ref = batch.y.get("magnetic_forces", None)

            num_atoms = batch.num_atoms
            batch_size = batch.num_graphs

            # use current model
            e_pred, f_pred, s_pred, mf_pred = self(batch)

            # select only the samples that have stress labels
            if self.need_stress and s_ref is not None:
                s_ref = s_ref.reshape(-1, 3, 3)  # (B*3, 3) -> (B, 3, 3)

                # bool to indicate whether a config has stress, shape (B,)
                has_stress_label = batch.y["has_stress_label"]
                s_pred = s_pred[has_stress_label]
                s_ref = s_ref[has_stress_label]

            metrics = self.compute_metrics(
                e_pred,
                f_pred,
                s_pred,
                e_ref,
                f_ref,
                s_ref,
                num_atoms,
                mode,
                mf_pred,
                mf_ref,
            )
            self.log_dict(
                metrics,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
            )

            # use EMA model
            e_pred_ema, f_pred_ema, s_pred_ema, mf_pred_ema = self.forward_ema(batch)

            # select only the samples that have stress labels
            if self.need_stress and s_ref is not None:
                s_pred_ema = s_pred_ema[has_stress_label]

            metrics_ema = self.compute_metrics(
                e_pred_ema,
                f_pred_ema,
                s_pred_ema,
                e_ref,
                f_ref,
                s_ref,
                num_atoms,
                mode + "_ema",
                mf_pred_ema,
                mf_ref,
            )
            self.log_dict(
                metrics_ema,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch_size,
            )

    def compute_loss(
        self,
        e_pred,
        f_pred,
        s_pred,
        e_ref,
        f_ref,
        s_ref,
        num_atoms,
        mf_pred=None,
        mf_ref=None,
    ):
        """
        Energy:

        If not normalize:
            L_e = (1/Nc) * L(E_pred, E_ref)

        If normalize:
            L_e = (1/Nc) * L(E_pred/N, E_ref/N)

        Forces:
            L_f = (1/Nf) * L(F_pred, F_ref)

        Stress (if need_stress):
            L_s = (1/(9Nc)) * L(S_pred, S_ref)

        Magnetic forces (if need_magnetic_forces):
            L_mf = (1/Nf) * L(MF_pred, MF_ref)

        where Nc is the number of configurations in the batch, Nf is the total number
        of forces components in the batch (3 * total number of atoms in the batch).

        Note, if the batch consists of configurations of different sizes, normalizing
        the energy by the number of atoms ensures that the energy is treated on a
        per-atom basis. In this case, it can avoid the situation where larger structures
        dominate the energy loss.
        For forces and stress, they system size normalization is already taken into
        account.

        If we want to treat each structure equally, use `compute_loss_1` instead.
        """
        if self.loss_hparams["normalize"]:
            e_loss = self.loss_hparams["energy_ratio"] * self.energy_loss_fn(
                e_pred / num_atoms, e_ref / num_atoms
            )
        else:
            e_loss = self.loss_hparams["energy_ratio"] * self.energy_loss_fn(
                e_pred, e_ref
            )

        loss = e_loss
        losses = {"train/loss_energy": e_loss}

        if self.need_forces:
            f_loss = self.loss_hparams["forces_ratio"] * self.forces_loss_fn(
                f_pred, f_ref
            )
            # out-of-place, so `loss` does not alias and mutate the per-property losses
            loss = loss + f_loss
            losses["train/loss_forces"] = f_loss

        if self.need_stress and s_ref is not None and s_ref.numel() > 0:
            s_loss = self.loss_hparams["stress_ratio"] * self.stress_loss_fn(
                s_pred, s_ref
            )
            loss = loss + s_loss
            losses["train/loss_stress"] = s_loss

        if self.need_magnetic_forces:
            mf_loss = self.loss_hparams[
                "magnetic_forces_ratio"
            ] * self.magnetic_forces_loss_fn(mf_pred, mf_ref)
            loss = loss + mf_loss
            losses["train/loss_magnetic_forces"] = mf_loss

        losses["train/loss_total"] = loss
        return losses

    def compute_loss_1(self, e_pred, f_pred, e_ref, f_ref, num_atoms):
        """
        This loss
            - normalize energy by N_K^2
            - normalize forces by N_K

        It treats each structure equally.

        This is used in:
            - `structure` model of MTP
            - Allegro (eq 30)
            - MACE foundation model, eq 1 of https://doi.org/10.48550/arXiv.2401.00096

            for Allegro and MACE, it is not quite that. They only divide the total
            forces by the total number of atoms. Not considering individual structures.

        L = 1/K sum_k^K [
                1/N_k^2 (E_pred - E_ref)^2
              + 1/(3N_k) sum_i^{N_k} (F_pred - F_ref)^2
              ]

        where N_k is the number of atoms in the k-th structure
        """
        # e_pred and e_ref are (B,), num_atoms is (B,)
        e_pred = e_pred / num_atoms
        e_ref = e_ref / num_atoms
        e_loss = self.loss_hparams["energy_ratio"] * self.energy_loss_fn(
            e_pred, e_ref, reduction="mean"
        )

        f_norm = torch.repeat_interleave(num_atoms, num_atoms).sqrt().reshape(-1, 1)
        K = len(num_atoms)  # batch size
        f_loss = (
            self.loss_hparams["forces_ratio"]
            * self.forces_loss_fn(f_pred / f_norm, f_ref / f_norm, reduction="sum")
            / (3 * K)
        )

        loss = e_loss + f_loss

        losses = {
            "train/loss_total": loss,
            "train/loss_energy": e_loss,
            "train/loss_forces": f_loss,
        }

        return losses

    def compute_metrics(
        self,
        e_pred,
        f_pred,
        s_pred,
        e_ref,
        f_ref,
        s_ref,
        num_atoms,
        mode: str,
        mf_pred=None,
        mf_ref=None,
    ):
        """
        Energy MAE:
            MAE = mean_k |E_pred/N_k - E_ref/N_k|

            or

            MAE = mean_k |E_pred - E_ref|

        Forces MAE:
            MAE = mean_k 1/(3N_k) sum_i |F_pred - F_ref|
        """
        if self.metrics_hparams["normalize"]:
            self.energy_metric[f"metrics_{mode}"](e_pred / num_atoms, e_ref / num_atoms)
        else:
            self.energy_metric[f"metrics_{mode}"](e_pred, e_ref)

        metrics = {
            f"{mode}/{self.metrics_type}_e": self.energy_metric[f"metrics_{mode}"]
        }

        # NOTE, the below will bias the MAE towards larger structures, because each
        # atom contributes to the MAE.
        # If we want to have a per-structure MAE, we should compute the MAE for each
        # structure separately, and then average over the structures.
        if self.need_forces:
            self.forces_metric[f"metrics_{mode}"](f_pred, f_ref)
            metrics[f"{mode}/{self.metrics_type}_f"] = self.forces_metric[
                f"metrics_{mode}"
            ]

        if self.need_stress and s_ref is not None and s_ref.numel() > 0:
            self.stress_metric[f"metrics_{mode}"](s_pred, s_ref)
            metrics[f"{mode}/{self.metrics_type}_s"] = self.stress_metric[
                f"metrics_{mode}"
            ]

        if self.need_magnetic_forces:
            self.magnetic_forces_metric[f"metrics_{mode}"](mf_pred, mf_ref)
            metrics[f"{mode}/{self.metrics_type}_mf"] = self.magnetic_forces_metric[
                f"metrics_{mode}"
            ]

        return metrics

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        self.ema.update()

    def configure_optimizers(self):
        # optimizer
        # use self.model.parameters() instead of self.parameters() because the latter
        # also includes the ema model parameters. Frozen parameters (requires_grad
        # False, e.g. set by `freeze_parameters` when finetuning) are excluded so the
        # optimizer does not track state for them.
        model_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = instantiate_class(model_params, self.optimizer_hparams)

        # lr scheduler
        # `lr_scheduler` may be a class_path/init_args dict, or `none`/`null` (or a dict
        # whose `class_path` is `none`/`null`) to disable the scheduler (constant LR).
        hparams = self.lr_scheduler_hparams
        if not isinstance(hparams, dict):
            hparams = {}
        class_path = hparams.get("class_path")
        if class_path is None or class_path == "none":
            scheduler = None
            monitor = None
        else:
            if class_path == "torch.optim.lr_scheduler.ReduceLROnPlateau":
                monitor = hparams.get("monitor")
                if monitor is None:
                    raise ValueError(
                        "Please provide a `monitor` for the learning rate scheduler: "
                        "ReduceLROnPlateau."
                    )
            else:
                monitor = None
            scheduler = instantiate_class(optimizer, hparams)

        if scheduler is None:
            return optimizer
        else:
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "monitor": monitor},
            }
