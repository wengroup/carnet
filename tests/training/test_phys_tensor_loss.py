"""Check natural losses against explicit Cartesian component errors."""

import pytest
import torch
from natto.ops import lift

from carnet.training.pl_phys_tensor import PhysicalTensorLightningModule


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize("kind", ["mse", "mae", "huber"])
def test_natural_loss_and_gradient(kind):
    signature = {0: 2, 2: 2, 4: 1}
    weights = {0: 1.0, 2: 0.5, 4: 2.0}
    metric = "mse" if kind == "mse" else "mae"
    module = PhysicalTensorLightningModule(
        torch.nn.Linear(1, 1),
        loss_hparams=dict(
            type=kind,
            delta=0.3,
            representation="natural",
            ratio=weights,
            target_name="elastic",
            target_symmetry="ijkl=jikl=klij",
            target_signature=signature,
        ),
        metrics_hparams=dict(type=metric),
        ema_hparams=dict(beta=0.9),
    )
    pred = {
        r: torch.randn(3, n, 2 * r + 1, requires_grad=True)
        for r, n in signature.items()
    }
    ref = {str(r): torch.randn_like(x) for r, x in pred.items()}
    actual = module.compute_loss_nat(pred, ref)["train/loss_total"]

    for batch in (slice(0, 2), slice(2, 3)):
        metrics = module.compute_metrics_nat(
            {r: x[batch] for r, x in pred.items()},
            {r: y[batch] for r, y in ref.items()},
            mode="val",
        )

    expected = 0
    for rank, x in pred.items():
        projection = x.new_tensor(lift(rank)).T
        a, b = x @ projection, ref[str(rank)] @ projection
        expected += weights[rank] * module.loss_func(a, b)
        error = (a - b).abs()
        reference = error.square().mean() if metric == "mse" else error.mean()
        torch.testing.assert_close(
            metrics[f"val/{metric}_rank-{rank}"].compute(), reference
        )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, tuple(pred.values())),
        torch.autograd.grad(expected, tuple(pred.values())),
    )
