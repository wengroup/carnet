"""Finetune an interatomic potential from a pretrained checkpoint.

Unlike training from scratch, finetuning reuses the pretrained architecture and
weights. Dataset-derived quantities default to their checkpoint values, while
``atomic_energy_shift``, ``atomic_energy_scale``, ``num_average_neigh``, and magnetic
cutoffs may be explicitly recomputed from the finetuning dataset. The positional
cutoff may also be explicitly overridden. In all cases, ``null`` reuses the pretrained
value; ``atomic_energy_shift`` additionally accepts a path to a file.

The optional ``freeze`` config section keeps part of the pretrained model fixed (e.g. the
embedding and the early interaction layers), so only the remaining parameters are
optimized. Omit the section to finetune all parameters. Its ``element_bias`` entry also
decides whether the readout gains per-element energy biases: ``false`` adds them when the
pretrained model has none and trains them, while ``null`` and ``true`` leave the
architecture as the checkpoint had it.

For datasets with incompatible energy references, ``model.num_prediction_heads`` can
add heads cloned from head 0 after strict checkpoint loading. Route primary, replay,
validation, and test structures with the corresponding ``*_prediction_head`` data
settings. All heads share the same backbone.

The checkpoint selects the compact model symmetry and dataset conventions.
"""

import copy
import re

import torch
from torch import nn

from .pl_ip import InteratomicPotentialLitModule
from .run import (
    ip_config_resolver,
    training_preset_settings,
)
from .utils import load_model


def prepare_finetune_config(config: dict, checkpoint: str):
    """Resolve graph and execution settings from the pretrained checkpoint.

    Args:
        config: Fine-tuning configuration, updated in place.
        checkpoint: Pretrained compact checkpoint path.

    Returns:
        The physics resolver, pretrained configuration, and execution overrides.
    """
    torch.set_default_dtype(getattr(torch, config.get("default_dtype", "float32")))
    config_ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)[
        "hyper_parameters"
    ]["other_hparams"]
    if config_ckpt.get("model_storage") != "compact":
        raise ValueError(
            "Fine-tuning requires a compact interatomic-potential checkpoint"
        )
    saved_model = config_ckpt["model"]
    mode = saved_model.get("z2_sym_mode", "none")
    resolver = ip_config_resolver(mode)
    settings = {}
    if preset := config.get("execution_preset"):
        settings = training_preset_settings(preset, mode, config["trainer"])
    config["model_storage"] = "compact"
    sharing = (config["model"] | settings).get(
        "radial_sharing", saved_model.get("radial_sharing", "reciprocal")
    )
    config["data"].setdefault("reciprocal", None if sharing == "reciprocal" else False)
    resolver.process_config(config, base_config=config_ckpt)

    return resolver, config_ckpt, settings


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
    num_prediction_heads = (config.get("model") or {}).pop("num_prediction_heads", None)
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
        dtype=getattr(torch, config.get("default_dtype", "float32")),
    )
    if freeze_element_bias is False:
        add_element_bias(model)
    if num_prediction_heads is not None:
        add_prediction_heads(model, num_prediction_heads)

    return model


def add_prediction_heads(model, num_prediction_heads: int) -> bool:
    """Clone head 0 to create additional prediction heads.

    The checkpoint is loaded strictly before this function runs, so legacy one-head
    checkpoints remain compatible. Every added online and EMA head starts as an exact
    copy of head 0, while all heads continue to share the same backbone.

    Args:
        model: Warm-started LightningModule, modified in place.
        num_prediction_heads: Total requested number of prediction heads, including
            head 0.

    Returns:
        Whether at least one head was added.

    Raises:
        ValueError: If the requested count is invalid or would remove checkpoint heads.
    """
    if not isinstance(num_prediction_heads, int) or num_prediction_heads < 1:
        raise ValueError(
            "`model.num_prediction_heads` must be a positive integer; got "
            f"{num_prediction_heads!r}."
        )

    pure_model = model.model
    ema_model = model.ema.ema_model
    if not hasattr(pure_model, "prediction_heads"):
        pure_model.prediction_heads = nn.ModuleList()
    if not hasattr(ema_model, "prediction_heads"):
        ema_model.prediction_heads = nn.ModuleList()

    current = 1 + len(pure_model.prediction_heads)
    if num_prediction_heads < current:
        raise ValueError(
            "Cannot remove prediction heads during warm start: checkpoint has "
            f"{current}, requested {num_prediction_heads}."
        )
    if num_prediction_heads == current:
        return False

    for _ in range(num_prediction_heads - current):
        pure_model.prediction_heads.append(copy.deepcopy(pure_model.readout))
        ema_head = copy.deepcopy(ema_model.readout)
        ema_head.requires_grad_(False)
        ema_model.prediction_heads.append(ema_head)

    _refresh_ema_parameter_names(model.ema)
    model.hparams["other_hparams"]["model"]["num_prediction_heads"] = (
        num_prediction_heads
    )

    return True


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
    if model.model.readout.element_bias is not None:
        return False

    for network, trainable in ((model.model, True), (model.ema.ema_model, False)):
        for head in (network.readout, *network.prediction_heads):
            reference = next(head.parameters())
            head.element_bias = nn.Parameter(
                reference.new_zeros(head.num_atom_types), requires_grad=trainable
            )
    _refresh_ema_parameter_names(model.ema)

    # Record it so checkpoints written during finetuning rebuild the parameter.
    model.hparams["other_hparams"]["model"]["element_bias"] = True

    return True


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
    - ``readout``: freeze every prediction head except ``element_bias``.
    - ``element_bias``: freeze each head's per-element bias independently of the
      other readout parameters. Ignored when the model has no such bias. Note ``false`` does more than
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
        selections.append(
            ("readout", r"^(?:readout|prediction_heads\.\d+)\.(?!element_bias$)")
        )
    if freeze_config.get("element_bias") is True and any(
        head.element_bias is not None
        for head in [
            pure_model.readout,
            *getattr(pure_model, "prediction_heads", []),
        ]
    ):
        selections.append(
            (
                "element bias",
                r"^(?:readout|prediction_heads\.\d+)\.element_bias$",
            )
        )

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


def _refresh_ema_parameter_names(ema) -> None:
    """Refresh EMA's cached list after adding trainable model parameters."""
    ema.parameter_names = {
        name
        for name, param in ema.ema_model.named_parameters()
        if torch.is_floating_point(param) or torch.is_complex(param)
    }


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
