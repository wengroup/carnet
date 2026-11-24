"""Shared dataset, dataloader, model, and training-phase helpers."""

from pathlib import Path

from lightning import Trainer
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from carnet.data.dataset import ConcatDatasetIP, DatasetIP
from carnet.data.routing import PredictionHeadDataset
from carnet.data.sampler import (
    LengthlessDynamicBatchSampler,
    ReplayDynamicBatchSampler,
    ReplaySampler,
)
from carnet.data.transform import ConsecutiveAtomType
from carnet.utils import timer

from .pl_ip import InteratomicPotentialLitModule
from .utils import instantiate_class


def get_dataset(
    filename: Path,
    target_names: list[str],
    atomic_number: list[int],
    r_cut: float,
    collinear: bool = False,
    column_names: dict[str, str] | None = None,
    save_processed: bool = False,
    reciprocal: bool = True,
):
    dataset = DatasetIP(
        filename=filename,
        target_names=target_names,
        r_cut=r_cut,
        transform=ConsecutiveAtomType(atomic_number),
        log=False,
        collinear=collinear,
        column_names=column_names,
        save_processed=save_processed,
        reciprocal=reciprocal,
    )

    return dataset


def _collate_graphs(graphs):
    batch = Batch.from_data_list(graphs)
    if "reciprocal_index" in batch:
        from natto.ops import WeightRows

        from carnet.compact.reciprocal import ReciprocalEdges

        representatives, reverse = batch.pop("reciprocal_index").unbind()
        rows = batch.pop("radial_row")
        batch.reciprocal = ReciprocalEdges(
            representatives, WeightRows(rows, representatives.numel()), reverse
        )

    return batch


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
            collate_fn=_collate_graphs,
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

        return DataLoader(
            dataset, batch_sampler=batch_sampler, collate_fn=_collate_graphs
        )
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
    train_prediction_head=None,
    val_prediction_head=None,
    test_prediction_head=None,
    save_processed=False,
    reciprocal=True,
):
    sampling_mode = "standard" if sampling is None else sampling.get("mode", "standard")
    saved_sources = set()
    paired_datasets = {}

    def load_dataset(filename):
        source = Path(filename).expanduser().resolve()
        if source in paired_datasets:
            return paired_datasets[source]
        should_save = save_processed and source not in saved_sources
        dataset = get_dataset(
            filename,
            target_names,
            atomic_number,
            r_cut,
            collinear,
            column_names,
            save_processed=should_save,
            reciprocal=reciprocal,
        )
        if should_save and source.suffix.lower() == ".json":
            saved_sources.add(source)

        if reciprocal:
            paired_datasets[source] = dataset

        return dataset

    primary_trainset = load_dataset(trainset_filename)
    primary_trainset = _with_prediction_head(primary_trainset, train_prediction_head)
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
        replay_trainset = load_dataset(replay_trainset_filename)
        replay_trainset = _with_prediction_head(
            replay_trainset, sampling.get("replay_prediction_head")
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

    valset = load_dataset(valset_filename)
    valset = _with_prediction_head(valset, val_prediction_head)
    val_loader = build_dataloader(
        valset,
        batch_size=val_batch_size,
        batch_size_mode=eval_batch_size_mode,
        shuffle=False,
    )

    testset = load_dataset(testset_filename)
    testset = _with_prediction_head(testset, test_prediction_head)
    test_loader = build_dataloader(
        testset,
        batch_size=test_batch_size,
        batch_size_mode=eval_batch_size_mode,
        shuffle=False,
    )

    return train_loader, val_loader, test_loader


def _with_prediction_head(dataset, prediction_head: int | None):
    """Wrap a dataset with a prediction-head route when one is configured."""
    if prediction_head is None:
        return dataset

    return PredictionHeadDataset(dataset, prediction_head)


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
