"""Progress-bar callbacks for training.

Two callbacks are provided; add exactly one to a config's ``trainer.callbacks``
(Lightning permits only a single progress bar):

* :class:`DynamicBatchProgressBar` — a live per-batch :class:`TQDMProgressBar`.
  :class:`~carnet.data.sampler.LengthlessDynamicBatchSampler` deliberately
  reports no length so Lightning runs full epochs and triggers validation
  reliably; the side effect is that ``trainer.num_training_batches`` (and the
  val/test counts) become ``inf``, so the stock bar shows ``N/?`` with no
  percentage or ETA. This drop-in substitutes the sampler's cheap one-time
  estimate (``estimated_num_batches``) purely for display. It never touches
  ``num_training_batches`` or any control-flow value, so it cannot reintroduce
  the truncation / skipped-validation behavior. The shown total/ETA drift by
  about ±1 batch per epoch under shuffling.

* :class:`EpochSummaryProgressBar` — prints a single compact line per epoch
  (epoch time plus the progress-bar metrics) instead of a live bar. Intended for
  HPC/SLURM, where a live bar's per-step refreshes are appended as thousands of
  lines to the redirected log file. It emits no per-step output, so the log
  stays small while still recording each epoch's wall-clock time and metrics.

Enable one by adding it to ``trainer.callbacks``, e.g.::

    - class_path: carnet.training.progress.EpochSummaryProgressBar
"""

import time

from lightning.pytorch.callbacks import ProgressBar, TQDMProgressBar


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


class EpochSummaryProgressBar(ProgressBar):
    """Print one summary line per training epoch instead of a live bar.

    At the end of each training epoch (after validation, on the global-zero rank
    only) this prints a single line with the epoch's wall-clock time followed by
    the progress-bar metrics (everything logged with ``prog_bar=True``, plus the
    logger ``v_num``). It produces no per-step output, which keeps redirected log
    files small on HPC/SLURM while still recording epoch time and metrics.

    Enable it in a config's ``trainer.callbacks`` (keep
    ``trainer.enable_progress_bar: true``; Lightning raises if a progress-bar
    callback is present while the flag is ``false``)::

        - class_path: carnet.training.progress.EpochSummaryProgressBar

    Args:
        metrics_format: Python format spec applied to numeric metric values;
            defaults to ``.4g`` (4 significant figures, switching to scientific
            notation for very small/large values). String metrics are printed
            verbatim.
    """

    def __init__(self, metrics_format: str = ".4g") -> None:
        super().__init__()
        self._metrics_format = metrics_format
        self._enabled = True
        self._epoch_start_time: float | None = None

    def enable(self) -> None:
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self._epoch_start_time = time.perf_counter()

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if not self._enabled:
            return

        if self._epoch_start_time is None:
            elapsed = float("nan")
        else:
            elapsed = time.perf_counter() - self._epoch_start_time

        # current_epoch is still the just-finished epoch's 0-based index here (it
        # increments only after these hooks), so +1 gives the human epoch number.
        epoch = trainer.current_epoch + 1
        max_epochs = trainer.max_epochs
        header = "    "
        header += f"Epoch {epoch}/{max_epochs}" if max_epochs else f"Epoch {epoch}"

        metrics = self._format_metrics(self.get_metrics(trainer, pl_module))
        line = f"{header} | time {elapsed:.1f}s"
        if metrics:
            line += " | " + " ".join(metrics)

        print(line, flush=True)

    def _format_metrics(self, metrics: dict) -> list[str]:
        """Render each metric as ``name: value``, formatting numeric values."""
        rendered = []
        for name, value in metrics.items():
            if isinstance(value, str):
                text = value
            else:
                try:
                    text = f"{value:{self._metrics_format}}"
                except (TypeError, ValueError):
                    text = str(value)
            rendered.append(f"{name}: {text}")

        return rendered
