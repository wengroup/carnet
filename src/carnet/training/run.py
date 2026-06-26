"""Training-pipeline helpers shared by the interatomic-potential training scripts.

These wrap the parts of a training run that are identical between training from scratch
and fine-tuning: building the datasets/dataloaders, constructing the LightningModule, and
running a single fit/test/validate phase. A "phase" is one ``trainer.fit`` call.
"""

from pathlib import Path

from lightning import Trainer
from torch_geometric.loader import DataLoader

from carnet.data.dataset import DatasetIP
from carnet.data.sampler import LengthlessDynamicBatchSampler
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
):
    dataset = DatasetIP(
        filename=filename,
        target_names=target_names,
        r_cut=r_cut,
        transform=ConsecutiveAtomType(atomic_number),
        log=False,
        collinear=collinear,
        column_names=column_names,
    )

    return dataset


def build_dataloader(
    dataset,
    batch_size: int,
    batch_size_mode: str = "graph",
    shuffle: bool = False,
    drop_last: bool = False,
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

    Returns:
        A PyG DataLoader that yields fixed-size or dynamic graph batches. The
        dynamic modes use a length-less batch sampler (see
        :class:`~carnet.data.sampler.LengthlessDynamicBatchSampler`); under
        Lightning they require ``Trainer(val_check_interval=1.0)`` (the default).

    Raises:
        ValueError: If ``batch_size_mode`` is unsupported.
    """

    if batch_size_mode == "graph":
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last
        )
    elif batch_size_mode in ("edge", "node"):
        batch_sampler = LengthlessDynamicBatchSampler(
            dataset, max_num=batch_size, mode=batch_size_mode, shuffle=shuffle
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
    collinear=False,
    target_names=("energy", "forces"),
    column_names=None,
):

    trainset = get_dataset(
        trainset_filename, target_names, atomic_number, r_cut, collinear, column_names
    )
    train_loader = build_dataloader(
        trainset,
        batch_size=train_batch_size,
        batch_size_mode=batch_size_mode,
        shuffle=True,
        drop_last=True,
    )

    valset = get_dataset(
        valset_filename, target_names, atomic_number, r_cut, collinear, column_names
    )
    val_loader = build_dataloader(
        valset,
        batch_size=val_batch_size,
        batch_size_mode=batch_size_mode,
        shuffle=False,
    )

    testset = get_dataset(
        testset_filename, target_names, atomic_number, r_cut, collinear, column_names
    )
    test_loader = build_dataloader(
        testset,
        batch_size=test_batch_size,
        batch_size_mode=batch_size_mode,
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

    Args:
        checkpoint: Path to the checkpoint to warm-start from.
        config: The resolved config whose sections override the checkpoint's hparams; the
            hparam sections are popped from it (the remainder becomes ``other_hparams``).
        model_class: The pure model class to construct (e.g.
            ``InteratomicPotentialMagnetic``); must match the checkpoint's architecture.
        reset_ema: Whether to reset the EMA step counter (see :func:`load_model`).

    Returns:
        The loaded LightningModule.
    """
    names = {
        "loss": "loss_hparams",
        "metrics": "metrics_hparams",
        "ema": "ema_hparams",
        "optimizer": "optimizer_hparams",
        "lr_scheduler": "lr_scheduler_hparams",
    }
    overrides = {v: config.pop(k) for k, v in names.items()}
    overrides["other_hparams"] = config

    return load_model(
        InteratomicPotentialLitModule,
        model_class,
        checkpoint,
        map_location="cpu",
        overrides=overrides,
        params_load_mode="ema",
        reset_ema=reset_ema,
    )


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
