"""Training-pipeline helpers shared by the interatomic-potential training scripts.

These wrap the parts of a training run that are identical between training from scratch
and fine-tuning: building the datasets/dataloaders, constructing the LightningModule, and
running a single fit/test/validate phase. A "phase" is one ``trainer.fit`` call.
"""

import re
from pathlib import Path

import torch
from lightning import Trainer
from torch import nn
from torch_geometric.loader import DataLoader

from carnet.data.dataset import ConcatDatasetIP, DatasetIP
from carnet.data.sampler import (
    LengthlessDynamicBatchSampler,
    ReplayDynamicBatchSampler,
    ReplaySampler,
)
from carnet.data.transform import ConsecutiveAtomType
from carnet.utils import timer

from .pl_ip import InteratomicPotentialLitModule
from .utils import instantiate_class, load_model


def get_dataset(
    filename: Path,
    target_names: list[str],
    atomic_number: list[int],
    r_cut: float,
    collinear: bool = False,
    column_names: dict[str, str] | None = None,
    processed_prefix: str | None = None,
):
    dataset = DatasetIP(
        filename=filename,
        target_names=target_names,
        r_cut=r_cut,
        transform=ConsecutiveAtomType(atomic_number),
        log=False,
        collinear=collinear,
        column_names=column_names,
        processed_prefix=processed_prefix,
    )

    return dataset


def build_dataloader(
    dataset,
    batch_size: int,
    batch_size_mode: str = "graph",
    shuffle: bool = False,
    drop_last: bool = False,
    sampler=None,
):
    """Build a graph-, edge-, or node-budgeted PyG DataLoader.

    Args:
        dataset: PyG dataset of graph structures.
        batch_size: Number of graphs, edges, or nodes per batch depending on
            ``batch_size_mode``.
        batch_size_mode: ``"graph"`` for fixed-size graph batches, ``"edge"`` for
            edge-budgeted dynamic batches, or ``"node"`` for node-budgeted dynamic
            batches. Defaults to ``"graph"``.
        shuffle: Whether to shuffle structures before batching.
        drop_last: Whether to drop the last incomplete fixed-size batch. Ignored for
            dynamic batching, which never drops structures.
        sampler: Optional replay sampler. Fixed-size graph batching consumes its
            indices directly; dynamic batching packs them under the requested budget.

    Returns:
        A PyG DataLoader that yields fixed-size or dynamic graph batches. The
        dynamic modes use a length-less batch sampler (see
        :class:`~carnet.data.sampler.LengthlessDynamicBatchSampler`); under
        Lightning they require ``Trainer(val_check_interval=1.0)`` (the default).

    Raises:
        ValueError: If ``batch_size_mode`` is unsupported or incompatible with the
            requested sampler.
    """

    if batch_size_mode == "graph":
        if sampler is not None and shuffle:
            raise ValueError("A sampler cannot be combined with `shuffle=True`.")

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            sampler=sampler,
        )
    elif batch_size_mode in ("edge", "node"):
        if sampler is None:
            batch_sampler = LengthlessDynamicBatchSampler(
                dataset, max_num=batch_size, mode=batch_size_mode, shuffle=shuffle
            )
        else:
            if shuffle:
                raise ValueError("A sampler cannot be combined with `shuffle=True`.")
            batch_sampler = ReplayDynamicBatchSampler(
                dataset, sampler=sampler, max_num=batch_size, mode=batch_size_mode
            )

        return DataLoader(dataset, batch_sampler=batch_sampler)
    else:
        raise ValueError(
            "`batch_size_mode` should be 'graph', 'edge', or 'node' "
            f"(got '{batch_size_mode}')."
        )


def get_dataloaders(
    atomic_number,
    r_cut,
    trainset_filename,
    valset_filename,
    testset_filename,
    train_batch_size=None,
    val_batch_size=None,
    test_batch_size=None,
    batch_size_mode="graph",
    eval_batch_size_mode=None,
    collinear=False,
    target_names=("energy", "forces"),
    column_names=None,
    sampling=None,
):
    sampling_mode = "standard" if sampling is None else sampling.get("mode", "standard")
    primary_processed_prefix = "primary" if sampling_mode == "replay" else None
    primary_trainset = get_dataset(
        trainset_filename,
        target_names,
        atomic_number,
        r_cut,
        collinear,
        column_names,
        primary_processed_prefix,
    )
    if sampling_mode == "standard":
        train_loader = build_dataloader(
            primary_trainset,
            batch_size=train_batch_size,
            batch_size_mode=batch_size_mode,
            shuffle=True,
            drop_last=True,
        )
    elif sampling_mode == "replay":
        replay_trainset_filename = sampling.get("replay_trainset_filename")
        if replay_trainset_filename is None:
            raise ValueError(
                "Replay sampling requires `sampling.replay_trainset_filename`."
            )
        replay_trainset = get_dataset(
            replay_trainset_filename,
            target_names,
            atomic_number,
            r_cut,
            collinear,
            column_names,
            "replay",
        )
        trainset = ConcatDatasetIP([primary_trainset, replay_trainset])
        sampler = ReplaySampler(
            primary_size=len(primary_trainset),
            replay_size=len(replay_trainset),
            primary_samples_per_epoch=sampling.get("primary_samples_per_epoch"),
            replay_samples_per_epoch=sampling.get("replay_samples_per_epoch"),
            seed=sampling.get("seed", 0),
        )
        train_loader = build_dataloader(
            trainset,
            batch_size=train_batch_size,
            batch_size_mode=batch_size_mode,
            sampler=sampler,
        )
    else:
        raise ValueError(
            "`sampling.mode` should be either 'standard' or 'replay'; got "
            f"{sampling_mode!r}."
        )

    if eval_batch_size_mode is None:
        eval_batch_size_mode = batch_size_mode

    valset = get_dataset(
        valset_filename, target_names, atomic_number, r_cut, collinear, column_names
    )
    val_loader = build_dataloader(
        valset,
        batch_size=val_batch_size,
        batch_size_mode=eval_batch_size_mode,
        shuffle=False,
    )

    testset = get_dataset(
        testset_filename, target_names, atomic_number, r_cut, collinear, column_names
    )
    test_loader = build_dataloader(
        testset,
        batch_size=test_batch_size,
        batch_size_mode=eval_batch_size_mode,
        shuffle=False,
    )

    return train_loader, val_loader, test_loader


def get_model(
    model_class,
    model_hparams: dict,
    loss_hparams=None,
    metrics_hparams=None,
    ema_hparams=None,
    optimizer_hparams=None,
    lr_scheduler_hparams=None,
    other_hparams: dict = None,
):
    m = model_class(**model_hparams)

    # TODO, enable jit
    # m = torch.jit.script(m)

    # torch.compile cannot work up to pytorch v2.4.0, because we need double gradients
    # to compute forces. Below is the error:
    # torch.compile with autograd does not support double backwards
    # Check the issue: https://github.com/pytorch/pytorch/issues/91469
    #
    # m = torch.compile(m)
    # TODO, It should work for tensor predictions

    model = InteratomicPotentialLitModule(
        m,
        loss_hparams=loss_hparams,
        metrics_hparams=metrics_hparams,
        ema_hparams=ema_hparams,
        optimizer_hparams=optimizer_hparams,
        lr_scheduler_hparams=lr_scheduler_hparams,
        other_hparams=other_hparams,
    )

    return model


def load_warm_started_model(
    checkpoint: str, config: dict, model_class, reset_ema: bool
):
    """Warm-start a model from a checkpoint with all hparams overridden by ``config``.

    Used to start a fresh phase (fine-tuning) from a checkpoint: the model weights (EMA
    params) are loaded from the checkpoint, while the loss/metrics/ema/optimizer/
    lr_scheduler sections and the recorded config come from ``config``.

    Setting ``freeze.element_bias`` to ``false`` additionally gives the readout
    per-element energy biases when the pretrained model has none (see
    :func:`add_element_bias`); ``null`` or ``true`` leave the architecture alone. The
    parameters themselves are frozen separately, by :func:`freeze_parameters`.

    Args:
        checkpoint: Path to the checkpoint to warm-start from.
        config: The resolved config whose sections override the checkpoint's hparams; the
            hparam sections are popped from it (the remainder becomes ``other_hparams``).
        model_class: The pure model class to construct (e.g.
            ``InteratomicPotentialMagnetic``); must match the checkpoint's architecture.
        reset_ema: Whether to reset the EMA step counter (see :func:`load_model`).

    Returns:
        The loaded LightningModule, with per-element biases added if asked for.
    """
    freeze_element_bias = (config.get("freeze") or {}).get("element_bias")
    names = {
        "loss": "loss_hparams",
        "metrics": "metrics_hparams",
        "ema": "ema_hparams",
        "optimizer": "optimizer_hparams",
        "lr_scheduler": "lr_scheduler_hparams",
    }
    overrides = {v: config.pop(k) for k, v in names.items()}
    overrides["other_hparams"] = config

    model = load_model(
        InteratomicPotentialLitModule,
        model_class,
        checkpoint,
        map_location="cpu",
        overrides=overrides,
        params_load_mode="ema",
        reset_ema=reset_ema,
    )
    if freeze_element_bias is False:
        add_element_bias(model)

    return model


def add_element_bias(model) -> bool:
    """Give the readout per-element biases if the pretrained model has none.

    The bias is a learnable per-species energy offset added on top of
    ``atomic_energy_shift``, which lets fine-tuning absorb a constant per-element
    difference between the pretrained and the fine-tuning reference energies without
    spending network capacity on it. Checkpoints trained with ``element_bias: false``
    have no such parameter, so it is created here rather than at construction time: the
    model is built to match the checkpoint exactly, keeping the checkpoint load strict.

    The new bias is zero-initialized, so the model predicts exactly what the pretrained
    model did until training updates it. It is therefore only worth adding when it will
    train: :func:`load_warm_started_model` calls this only for
    ``freeze.element_bias: false``, since a frozen zero bias would contribute nothing.

    Args:
        model: The LightningModule loaded from the pretrained checkpoint, modified in
            place.

    Returns:
        Whether a bias was added; ``False`` if the pretrained model already had one.
    """
    readout = model.model.readout
    if readout.element_bias is not None:
        return False

    # The readout always has the out-layer weights, so match their dtype and device.
    reference = next(readout.parameters())

    def bias() -> nn.Parameter:
        return nn.Parameter(
            torch.zeros(
                readout.num_atom_types,
                dtype=reference.dtype,
                device=reference.device,
            )
        )

    # `EMA` holds the online model by reference (directly, or in a list when
    # `include_online_model` is false), so assigning to `model.model` covers it; only
    # `ema_model`, a deepcopy, needs its own. Both slots already exist (as `None`) from
    # `register_parameter`, so assigning keeps `named_parameters()` order. The EMA copy
    # is never optimized, matching the rest of its parameters.
    readout.element_bias = bias()
    ema = model.ema
    ema_bias = bias()
    ema_bias.requires_grad_(False)
    ema.ema_model.readout.element_bias = ema_bias

    # `EMA` snapshots the names it averages at construction and skips anything missing
    # from that set, so a parameter added afterwards would never be updated or copied.
    # Rebuild the snapshot the way `EMA.__init__` does.
    ema.parameter_names = {
        name
        for name, param in ema.ema_model.named_parameters()
        if torch.is_floating_point(param) or torch.is_complex(param)
    }

    # Record it so checkpoints written during finetuning rebuild the parameter.
    model.hparams["other_hparams"]["model"]["element_bias"] = True

    return True


def run_phase(
    model,
    train_loader,
    val_loader,
    test_loader,
    trainer_config: dict,
    ckpt_path: str | None = None,
) -> Trainer:
    """Run one training phase: build a Trainer, fit, then test/validate the best model.

    Args:
        model: The LightningModule to train.
        train_loader: Training dataloader.
        val_loader: Validation dataloader.
        test_loader: Test dataloader.
        trainer_config: The ``trainer`` config section. ``callbacks`` and ``logger`` are
            popped and instantiated; the rest is passed to ``Trainer``. Mutated in place.
        ckpt_path: Passed to ``trainer.fit`` to optionally resume optimizer/scheduler
            state. Use ``None`` to start a fresh phase (e.g. fine-tuning).

    Returns:
        The fitted ``Trainer`` (e.g. for reading ``trainer.checkpoint_callback``).
    """
    try:
        callbacks = instantiate_class(trainer_config.pop("callbacks"))
    except KeyError:
        callbacks = None

    try:
        logger = instantiate_class(trainer_config.pop("logger"))

        ## For DEBUG only, should be commented out
        ## log gradients, parameter histogram and model topology
        ## For test run with small max_epoch, you might need to set `log_freq` to a
        ## smaller value (default is 100) so that this is executed at least once.
        # logger.watch(model, log="all", log_graph=False, log_freq=1)
    except KeyError:
        logger = None

    trainer = Trainer(callbacks=callbacks, logger=logger, **trainer_config)

    # Train model
    with timer("model training"):
        trainer.fit(
            model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=ckpt_path,
        )

    # Save the last epoch model
    # The behavior of `save_last` in ModelCheckpoint callback is buggy; save manually
    trainer.save_checkpoint("./last_epoch.ckpt")

    # Test results on the best model determined by the validation set
    with timer("testing the best model"):
        out = trainer.test(ckpt_path="best", dataloaders=test_loader)
    print("Best model test results:", out)
    print(f"Best checkpoint path: {trainer.checkpoint_callback.best_model_path}")

    # Validation results on the best model
    with timer("validating the best model"):
        out = trainer.validate(ckpt_path="best", dataloaders=val_loader)
    print("Best model val results:", out)

    return trainer


def freeze_parameters(model, freeze_config: dict | None) -> list[str]:
    """Freeze selected parameters of a LightningModule's wrapped model.

    Frozen parameters get ``requires_grad = False``, so they keep their pretrained values
    for the whole run. Typical fine-tuning practice is to freeze the early (more
    transferable) parts of the network -- the atom embedding and the first interaction
    layers -- and only adapt the later layers and the readout.

    A per-parameter table of what is frozen and what is optimized is printed, so the
    effect of a selection can be checked against the model before a long run starts.

    The config selects parameters by name (as reported by ``model.model
    .named_parameters()``, e.g. ``backbone.layers.0.linear.weight``):

    - ``embedding``: freeze the atom-type embedding.
    - ``layers``: interaction layers to freeze -- a list of indices (negatives count from
      the last layer) or the string ``"all"``.
    - ``readout``: freeze the readout head except ``element_bias``.
    - ``element_bias``: freeze the per-element bias independently of the other readout
      parameters. Ignored when the model has no such bias. Note ``false`` does more than
      leave it trainable: during fine-tuning it also creates the bias if the pretrained
      model lacks one (see :func:`load_warm_started_model`), whereas ``null`` does not.
    - ``patterns``: extra regular expressions, matched with ``re.search`` against the
      parameter names, for anything the shorthands do not cover (e.g.
      ``backbone\\.layers\\.\\d+\\.atomic_moment\\..*radial_mlp`` for the radial MLPs
      only). Note the radial *bases* themselves hold no learnable parameters.

    Args:
        model: The LightningModule whose ``.model`` attribute holds the pure model.
        freeze_config: The ``freeze`` config section, or ``None``/empty to freeze nothing.

    Returns:
        The names of the parameters that were frozen.

    Raises:
        ValueError: If the config has an unknown key, ``layers`` is malformed, or a
            selection matches no parameter (usually a typo or a wrong layer index).
            ``element_bias`` is exempt: a model without one is a no-op, not an error.
    """
    if not freeze_config:
        return []

    allowed_keys = {"embedding", "layers", "readout", "element_bias", "patterns"}
    unknown = set(freeze_config) - allowed_keys
    if unknown:
        raise ValueError(
            f"Unknown key(s) in the `freeze` config section: {sorted(unknown)}. "
            f"Allowed keys are {sorted(allowed_keys)}."
        )

    pure_model = model.model
    num_layers = len(pure_model.backbone.layers)

    selections: list[tuple[str, str]] = []  # (description, regex)
    if freeze_config.get("embedding"):
        selections.append(("embedding", r"^backbone\.atom_embedding\."))
    if freeze_config.get("readout"):
        selections.append(("readout", r"^readout\.(?!element_bias$)"))
    if (
        freeze_config.get("element_bias") is True
        and pure_model.readout.element_bias is not None
    ):
        selections.append(("element bias", r"^readout\.element_bias$"))

    layers = freeze_config.get("layers")
    if layers == "all":
        layers = list(range(num_layers))
    elif layers is None:
        layers = []
    elif not isinstance(layers, list):
        raise ValueError(
            f"`freeze.layers` should be a list of layer indices or 'all'; got {layers}."
        )
    for i in layers:
        index = i + num_layers if i < 0 else i
        if not 0 <= index < num_layers:
            raise ValueError(
                f"`freeze.layers` index {i} is out of range for a model with "
                f"{num_layers} layers."
            )
        selections.append((f"layer {index}", rf"^backbone\.layers\.{index}\."))

    for pattern in freeze_config.get("patterns") or []:
        selections.append((f"pattern '{pattern}'", pattern))

    named_params = list(pure_model.named_parameters())
    frozen: list[str] = []
    for description, pattern in selections:
        matched = [name for name, _ in named_params if re.search(pattern, name)]
        if not matched:
            raise ValueError(
                f"`freeze` selection for {description} (regex '{pattern}') matched no "
                "model parameter."
            )
        frozen.extend(matched)

    frozen = sorted(set(frozen))
    if not frozen:
        return []

    frozen_set = set(frozen)
    for name, param in named_params:
        if name in frozen_set:
            param.requires_grad_(False)

    print(_format_freeze_summary(named_params, frozen_set))

    return frozen


def _format_freeze_summary(named_params: list, frozen_set: set[str]) -> str:
    """Render the freeze/train status of every parameter as a table.

    Rows are parameters rather than modules, since freezing acts per parameter, and keep
    ``named_parameters()`` order so the table reads top-down through the network.

    Args:
        named_params: ``(name, parameter)`` pairs from the model.
        frozen_set: Names of the parameters that were frozen.

    Returns:
        The formatted table, including a totals footer.
    """

    rows = [
        (
            str(i),
            name,
            str(tuple(param.shape)),
            _human_count(param.numel()),
            "frozen" if name in frozen_set else "train",
        )
        for i, (name, param) in enumerate(named_params)
    ]
    headers = ("", "Name", "Shape", "Params", "Mode")
    widths = [max(len(r[i]) for r in (headers, *rows)) for i in range(len(headers))]

    def render(cells) -> str:
        # The index column is padded but not separated, matching ModelSummary.
        body = " | ".join(c.ljust(w) for c, w in zip(cells[1:], widths[1:]))

        return f"{cells[0].ljust(widths[0])} | {body}"

    header = render(headers)
    lines = [header, "-" * len(header)]
    lines.extend(render(r) for r in rows)

    num_total = sum(p.numel() for _, p in named_params)
    num_frozen = sum(p.numel() for n, p in named_params if n in frozen_set)
    num_trainable = num_total - num_frozen
    lines.extend(
        [
            "-" * len(header),
            f"{_human_count(num_trainable)}    Trainable params",
            f"{_human_count(num_frozen)}    Frozen params",
            f"{_human_count(num_total)}    Total params",
            f"{num_frozen / num_total:.1%}    Fraction of params frozen",
        ]
    )

    return "\n".join(lines)


def _human_count(num: int) -> str:
    """Format a parameter count compactly, e.g. ``16``, ``2.4 K``, ``1.2 M``."""
    for threshold, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if num >= threshold:
            return f"{num / threshold:.1f} {suffix}"

    return str(num)
