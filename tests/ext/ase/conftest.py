"""Shared trained NaCl checkpoint and reference outputs for ASE calculator tests."""

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from lightning import Trainer
from tests.nacl import nacl_config, nacl_data
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from carnet.model.ip import build_potential
from carnet.training.pl_ip import PotentialLightningModule
from carnet.training.utils import load_potential_checkpoint


@dataclass
class TrainedPotential:
    checkpoint: Path
    device: str
    restored: PotentialLightningModule
    batch: Batch
    before: tuple
    r_cut: float


@pytest.fixture(scope="module")
def trained_potential(request, tmp_path_factory):
    backend, strategy = request.param
    device = "cpu" if backend == "dense" else "cuda"
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        pytest.importorskip(backend)
    tmp_path = tmp_path_factory.mktemp(f"ase-{backend}-{strategy}")
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if device == "cuda" else []
        ):
            run = _train(tmp_path, backend, strategy, device)
        yield run
    finally:
        torch.set_default_dtype(previous_dtype)


def _train(tmp_path, backend, strategy, device):
    torch.manual_seed(23)
    config = nacl_config()
    if backend != "dense":
        config.update(edge_strategy=strategy, atom_strategy="fused", backend=backend)
    model = build_potential(**config)
    initial = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    module = PotentialLightningModule(
        model,
        loss_hparams=dict(
            type="mse",
            normalize=True,
            energy_ratio=1.0,
            forces_ratio=1.0,
            stress_ratio=1.0,
        ),
        metrics_hparams=dict(type="mae", normalize=True),
        ema_hparams=dict(beta=0.9, update_after_step=0, update_every=1),
        optimizer_hparams=dict(class_path="torch.optim.AdamW", init_args=dict(lr=1e-4)),
        other_hparams=dict(model=config, data=dict(r_cut=6.0, atomic_number=[11, 17])),
    )
    loader = DataLoader([nacl_data(repeat=2)], batch_size=1)
    trainer = Trainer(
        accelerator="cpu" if device == "cpu" else "gpu",
        devices=1,
        max_steps=3,
        max_epochs=3,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, train_dataloaders=loader)
    assert trainer.global_step == 3
    assert any(
        not torch.equal(parameter.detach().cpu(), initial[name])
        for name, parameter in model.named_parameters()
    )
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    checkpoint = tmp_path / "compact.ckpt"
    trainer.save_checkpoint(checkpoint)
    restored = load_potential_checkpoint(checkpoint, map_location=device)
    restored.eval()
    batch = next(iter(loader)).to(device)
    # Lightning releases its GPU placement when fit returns.
    module.to(device).eval()
    before = module(batch.clone())[:3]

    return TrainedPotential(
        checkpoint, device, restored, batch, before, config["r_cut"]
    )
