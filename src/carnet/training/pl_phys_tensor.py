"""Lightning training for atomic and structure-level physical properties."""

from typing import Any

import torch
from ema_pytorch import EMA
from lightning import LightningModule
from lightning.pytorch.cli import instantiate_class
from torch import Tensor, nn
from torchmetrics import MeanAbsoluteError, MeanMetric, MeanSquaredError

from carnet.data.dataset_phys_tensor import TensorConverter
from carnet.model.elastic import get_voigt_projection_tensor


class PhysicalTensorLightningModule(LightningModule):
    """Train and evaluate an atomic or structure tensor model and its EMA copy.

    Args:
        model: AtomicTensorModel or StructureTensorModel producing natural tensors.
        loss_hparams: Target, representation, loss type and optional rank weights.
        metrics_hparams: Error metric used for reporting.
        optimizer_hparams: Lightning optimizer settings.
        lr_scheduler_hparams: Learning rate scheduler settings.
        ema_hparams: Exponential moving average settings.
        other_hparams: Model and dataset settings saved for checkpoint restoration.
    """

    def __init__(
        self,
        model: nn.Module,
        loss_hparams: dict[str, Any] = None,
        metrics_hparams: dict[str, float] = None,
        optimizer_hparams: dict[str, Any] = None,
        lr_scheduler_hparams: dict[str, Any] = None,
        ema_hparams: dict[str, Any] = None,
        other_hparams: dict[str, Any] = None,
    ):
        super().__init__()

        self.save_hyperparameters(ignore=["model"])

        self.model = model
        self.loss_hparams = loss_hparams
        self.metrics_hparams = metrics_hparams
        self.optimizer_hparams = optimizer_hparams
        self.lr_scheduler_hparams = lr_scheduler_hparams
        self.ema_hparams = ema_hparams
        self.ema = EMA(self.model, **self.ema_hparams)

        loss_type = self.loss_hparams.get("type", None)
        if loss_type == "mse":
            self.loss_func = nn.functional.mse_loss
        elif loss_type == "mae":
            self.loss_func = nn.functional.l1_loss
        elif loss_type == "huber":
            delta = self.loss_hparams.get("delta", None)
            if delta is None:
                raise ValueError(
                    "Please provide `delta` in loss params for huber loss."
                )
            self.loss_func = nn.HuberLoss(delta=delta, reduction="mean")
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        self.metrics_type = self.metrics_hparams.get("type", None)
        if self.metrics_type == "mae":
            MetricClass = MeanAbsoluteError
        elif self.metrics_type == "mse":
            MetricClass = MeanSquaredError
        else:
            raise ValueError(f"Unknown metrics type: {self.metrics_type}")

        # metrics for natural tensors
        self.metrics = nn.ModuleDict(
            {
                f"metrics_{mode}_{rank}": MeanMetric(nan_strategy="disable")
                for mode in ["train", "val", "test", "val_ema", "test_ema"]
                for rank in self.loss_hparams["target_signature"]
            }
        )

        #
        # The below is only needed for cartesian tensors
        #

        # metrics for cartesian tensors
        self.representation = self.loss_hparams["representation"]

        name = self.loss_hparams["target_name"]
        self.reference = f"{name}_voigt" if self.representation == "voigt" else name
        symmetry = self.loss_hparams.get("target_symmetry")
        if self.representation == "natural" and not symmetry:
            self.register_buffer("metrics_cartesian", None)
            self.register_buffer("converter", None)
        elif self.representation in ["natural", "full", "voigt"]:
            self.metrics_cartesian = nn.ModuleDict(
                {
                    f"metrics_{mode}_cartesian": MetricClass()
                    for mode in ["train", "val", "test", "val_ema", "test_ema"]
                }
            )

            # values needed to convert natural tensors to cartesian tensors
            if symmetry is None:
                raise ValueError('"target_symmetry" must be provided in loss_hparams.')
            self.converter = TensorConverter(symmetry)

        else:
            raise ValueError(f"Unknown loss representation: {self.representation}")

        # values needed to convert cartesian tensors to Voigt tensors
        if self.representation == "voigt":
            # TODO, this is hard coded for elastic tensor
            # C_ab = M_ijkl^ab C_ijkl
            M = get_voigt_projection_tensor()

            # Reshape it to M_xy, where x represents ijkl and y represents ab,
            # so we can do multiplication
            M = M.reshape(-1, 6 * 6)

            self.register_buffer("M", M, persistent=False)
        else:
            self.register_buffer("M", None)

    def forward(self, batch):
        """Predict natural tensor blocks using the online weights."""
        return self._forward(batch, self.model)

    def forward_ema(self, batch):
        """Predict natural tensor blocks using the EMA weights."""
        return self._forward(batch, self.ema)

    def _forward(self, batch, func):
        return func(
            edge_vector=batch.edge_vector,
            edge_idx=batch.edge_index,
            atom_type=batch.atom_type,
            num_atoms=batch.num_atoms,
            atomic_selector=batch.y.get("atomic_selector"),
            batch=batch.batch,
            reciprocal=getattr(batch, "reciprocal", None),
        )

    def training_step(self, batch, batch_idx):
        batch_size = batch.num_graphs

        ref_nat = batch.y[self.loss_hparams["target_name"] + "_natural"]
        pred_nat = self(batch)

        # Get predictions
        if self.representation == "natural":
            losses = self.compute_loss_nat(pred_nat, ref_nat)
            metrics = self.compute_metrics(pred_nat, ref_nat, mode="train")

        elif self.representation in ["full", "voigt"]:
            pred = self.to_cartesian(pred_nat)
            ref = batch.y[self.reference]

            losses = self.compute_loss_cart(pred, ref)
            metrics = self.compute_metrics(pred_nat, ref_nat, pred, ref, mode="train")
        else:
            raise ValueError(f"Unknown loss representation: {self.representation}")

        d = {**losses, **metrics}

        self.log_dict(
            d, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size
        )

        return losses["train/loss_total"]

    def validation_step(self, batch, batch_idx):
        self._val_test_step(batch, batch_idx, mode="val")

    def test_step(self, batch, batch_idx):
        self._val_test_step(batch, batch_idx, mode="test")

    def _val_test_step(self, batch, batch_idx, mode: str):
        batch_size = batch.num_graphs

        ref_nat = batch.y[self.loss_hparams["target_name"] + "_natural"]
        ref = batch.y[self.reference] if self.converter is not None else None

        # use current model
        pred_nat = self(batch)

        if ref is not None:
            pred = self.to_cartesian(pred_nat)
        else:
            pred = None

        metrics = self.compute_metrics(pred_nat, ref_nat, pred, ref, mode)

        # use EMA model
        pred_nat = self.forward_ema(batch)
        if ref is not None:
            pred = self.to_cartesian(pred_nat)
        else:
            pred = None

        metrics_ema = self.compute_metrics(pred_nat, ref_nat, pred, ref, mode + "_ema")
        metrics.update(metrics_ema)

        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

    def compute_loss_nat(self, pred: dict, ref: dict):
        """Sum rank losses with the configured weights."""
        losses = {}
        kind = self.loss_hparams["type"]
        for rank, value in pred.items():
            error = value - ref[str(rank)]
            loss = self._rank_error(rank, error, kind).mean()
            losses[f"train/loss_rank-{rank}"] = self.loss_hparams["ratio"][rank] * loss

        losses["train/loss_total"] = sum(losses.values())

        return losses

    def _rank_error(self, rank, error, kind):
        # Preserve the component mean over all 3**rank entries, including repeats.
        if kind == "mse":
            if rank < 2:
                return error.square()

            return self.converter.squared_norm(rank, error) / 3**rank

        if rank >= 2:
            error = self.converter.components(rank, error)

        if kind == "huber":
            return self.loss_func(error, torch.zeros_like(error))

        return error.abs()

    def compute_loss_cart(self, pred: Tensor, ref: Tensor):
        return {"train/loss_total": self.loss_func(pred, ref)}

    def compute_metrics(
        self,
        pred_nat: dict,
        ref_nat: dict,
        pred_cart: Tensor = None,
        ref_cart: Tensor = None,
        mode: str = "train",
    ):

        metrics = self.compute_metrics_nat(pred_nat, ref_nat, mode)
        if pred_cart is not None:
            metrics_cart = self.compute_metrics_cart(pred_cart, ref_cart, mode)
            metrics.update(metrics_cart)

        return metrics

    @torch.no_grad()
    def compute_metrics_nat(self, pred: dict, ref: dict, mode: str):
        """Accumulate component errors for each rank across the epoch."""
        metrics = {}
        for rank, value in pred.items():
            metric = self.metrics[f"metrics_{mode}_{rank}"]
            error = self._rank_error(rank, value - ref[str(rank)], self.metrics_type)
            # Count each structure or selected atom once, including short batches.
            metric.update(error.flatten(1).mean(1))
            metrics[f"{mode}/{self.metrics_type}_rank-{rank}"] = metric

        return metrics

    def compute_metrics_cart(self, pred: Tensor, ref: Tensor, mode: str):
        name = f"metrics_{mode}_cartesian"
        # Natto can return strided Cartesian axes. TorchMetrics uses view(-1).
        self.metrics_cartesian[name](pred.contiguous(), ref.contiguous())

        return {f"{mode}/{self.metrics_type}_cartesian": self.metrics_cartesian[name]}

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        self.ema.update()

    def configure_optimizers(self):
        # optimizer
        # use self.model.parameters() instead of self.parameters() because the latter
        # also includes the ema model parameters
        model_params = self.model.parameters()
        optimizer = instantiate_class(model_params, self.optimizer_hparams)

        # lr scheduler
        class_path = self.lr_scheduler_hparams.get("class_path")
        if class_path is None or class_path == "none":
            scheduler = None
            monitor = None
        else:
            if class_path == "torch.optim.lr_scheduler.ReduceLROnPlateau":
                monitor = self.lr_scheduler_hparams.get("monitor")
                if monitor is None:
                    raise ValueError(
                        "Please provide a `monitor` for the learning rate scheduler: "
                        "ReduceLROnPlateau."
                    )
            else:
                monitor = None
            scheduler = instantiate_class(optimizer, self.lr_scheduler_hparams)

        if scheduler is None:
            return optimizer
        else:
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "monitor": monitor},
            }

    def to_cartesian(self, pred: dict):
        """
        Convert the predicted tensors to Cartesian tensors.
        """

        if self.M is None:
            return self.converter.to_cartesian_tensor(pred)

        return (
            self.converter.to_cartesian_tensor(pred, flatten_tensor_dim=True) @ self.M
        )
