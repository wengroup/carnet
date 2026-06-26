"""Progress bar that restores a total/ETA for length-less dynamic-batch loaders.

:class:`~carnet.data.sampler.LengthlessDynamicBatchSampler` deliberately reports
no length so PyTorch Lightning runs full epochs and triggers validation reliably.
The side effect is that ``trainer.num_training_batches`` (and the val/test
counts) become ``inf``, so the stock progress bar shows ``N/?`` with no
percentage or ETA.

:class:`DynamicBatchProgressBar` is a drop-in :class:`TQDMProgressBar` that, when
the real count is infinite, substitutes the sampler's cheap one-time estimate
(``estimated_num_batches``) purely for display. It never touches
``num_training_batches`` or any control-flow value, so it cannot reintroduce the
truncation / skipped-validation behavior. The shown total/ETA drift by about ±1
batch per epoch under shuffling.

Enable it by adding to a config's ``trainer.callbacks``::

    - class_path: carnet.training.progress.DynamicBatchProgressBar
"""

from lightning.pytorch.callbacks import TQDMProgressBar


def _sampler_estimate(dataloader) -> int | None:
    """Return a dataloader's batch-count estimate, or ``None`` if unavailable."""
    batch_sampler = getattr(dataloader, "batch_sampler", None)

    return getattr(batch_sampler, "estimated_num_batches", None)


class DynamicBatchProgressBar(TQDMProgressBar):
    """TQDM progress bar that estimates the total for length-less loaders.

    Behaves exactly like :class:`~lightning.pytorch.callbacks.TQDMProgressBar`
    except that, whenever Lightning reports an infinite batch count (as happens
    with :class:`~carnet.data.sampler.LengthlessDynamicBatchSampler`), it falls
    back to the sampler's ``estimated_num_batches`` so the bar shows a
    percentage and ETA. Loaders that do report a finite count are unaffected.
    """

    @property
    def total_train_batches(self) -> int | float:
        total = super().total_train_batches
        if total == float("inf"):
            estimate = _sampler_estimate(self.trainer.train_dataloader)
            if estimate is not None:
                return estimate

        return total

    @property
    def total_val_batches_current_dataloader(self) -> int | float:
        total = super().total_val_batches_current_dataloader
        if total == float("inf"):
            estimate = _sampler_estimate(self._current_eval_dataloader())
            if estimate is not None:
                return estimate

        return total

    @property
    def total_test_batches_current_dataloader(self) -> int | float:
        total = super().total_test_batches_current_dataloader
        if total == float("inf"):
            estimate = _sampler_estimate(self._current_eval_dataloader())
            if estimate is not None:
                return estimate

        return total

    def _current_eval_dataloader(self):
        """Return the val/test dataloader for the index being rendered.

        Lightning exposes the eval dataloaders as a single loader or a list; this
        resolves the one matching ``_current_eval_dataloader_idx`` so its sampler
        estimate can be read. Returns ``None`` if it cannot be determined.
        """
        if self.trainer.sanity_checking or self.trainer.validating:
            loaders = self.trainer.val_dataloaders
        elif self.trainer.testing:
            loaders = self.trainer.test_dataloaders
        else:
            loaders = None

        if isinstance(loaders, (list, tuple)):
            idx = self._current_eval_dataloader_idx or 0

            return loaders[idx] if idx < len(loaders) else None

        return loaders
