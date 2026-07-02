"""Probe the largest dynamic-batch budget (``max_num``) that trains without CUDA OOM.

Edge- or node-budgeted batching (see
:class:`carnet.data.sampler.LengthAwareDynamicBatchSampler`) caps the number of
edges (or nodes) per batch, but a good cap depends on the model, the GPU, and
the loss terms in play (force/stress gradients roughly double the activation
memory). Rather than guess, this utility searches the budget: for each candidate
it builds a real worst-case batch, runs a full forward + backward, records peak
GPU memory, and treats a CUDA out-of-memory error as "too big".

From a single starting guess, the search first brackets the boundary by
exponential growth (or shrinkage), then binary-searches that bracket -- keeping
the lower bound fitting and the upper OOMing -- so the largest known-fitting
budget lands within a relative tolerance of the true limit. Peak memory is
reported for every probe so the (roughly linear) scaling is visible and you can
judge head-room yourself. The largest surviving budget is scaled by a safety
factor and reported.

This is a standalone calibration tool, deliberately decoupled from a training
run -- you run it once for a (config, GPU) pair, then set ``batch_size_mode`` to
``"edge"`` or ``"node"`` and paste the reported value into the corresponding
``*_batch_size`` config fields. It reuses ``train_ip.py``'s build path
(:func:`probe_from_config`) so the model, dataset, and loss exactly match what
training would construct; only the batching budget is swept.

Reliability note: a plain allocation OOM is recoverable -- PyTorch raises before
corrupting state, and the search clears the cache between probes -- so sweeping
many budgets in one process is normally fine. An OOM that instead surfaces as a
sticky async CUDA error (illegal memory access) is *not* recoverable in-process;
for that level of paranoia, run each probe in a fresh subprocess.

Run as a script after editing the ``__main__`` block to pick a config/model, or
import :func:`probe_from_config` (config-driven) or :func:`find_max_num`
(bring your own model + dataset).
"""

import heapq
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch_geometric.loader import DataLoader

from carnet.data.sampler import LengthlessDynamicBatchSampler
from carnet.model.ip import InteratomicPotentialMagnetic
from carnet.training.config import read_config

# from carnet.model.ip import InteratomicPotential
# from carnet.training.config_ip import process_config, resolve_model_config
# from carnet.model.ip import InteratomicPotentialCollinear
# from carnet.training.config_ip_collinear import process_config, resolve_model_config
from carnet.training.config_ip_magnetic import process_config, resolve_model_config
from carnet.training.run import get_dataset, get_model

# CPU mock mode uses one synthetic byte per edge/node so the limit is easy to read:
# in edge mode, `MOCK_CPU_MEMORY_LIMIT = 7000` behaves like a 7k-edge card.
MOCK_CPU_BYTES_PER_UNIT: int = 1
MOCK_CPU_MEMORY_LIMIT: int | None = 7000 * MOCK_CPU_BYTES_PER_UNIT
MAX_SAMPLER_PASSES: int = 4


@dataclass
class ProbeResult:
    """Outcome of probing a single budget.

    Records both the budget set on the sampler and the realized worst-case batch
    that was actually run, so the gap between requested and realized size (and
    the memory it cost) is visible.

    Attributes:
        budget: The ``max_num`` set on the sampler for this probe (edges or nodes
            depending on ``mode``).
        fits: Whether the training step completed without running out of memory.
        num_edges: Edge count of the realized worst-case batch.
        num_nodes: Node (atom) count of the realized worst-case batch.
        num_graphs: Structure count of the realized worst-case batch -- the
            effective batch size in structures.
        peak_alloc: Peak bytes of live tensors during the step (``None`` off CUDA
            or on OOM).
        peak_reserved: Peak bytes reserved by the caching allocator -- the true
            footprint that competes for the card (``None`` off CUDA or on OOM).
    """

    budget: int
    fits: bool
    num_edges: int
    num_nodes: int
    num_graphs: int
    peak_alloc: int | None
    peak_reserved: int | None


def probe_from_config(
    config: dict,
    model_class: type,
    *,
    start: int | None = None,
    mode: str = "edge",
    device: str | torch.device = "cuda",
    safety_factor: float = 0.9,
    num_trial_batches: int = 3,
    growth: float = 2.0,
    rel_tol: float = 0.05,
    seed: int = 42,
    verbose: bool = True,
) -> int:
    """Build model + dataset from a training config, then probe ``max_num``.

    Mirrors the construction in ``scripts/train_ip.py`` -- ``process_config``,
    ``get_dataset`` (the training set only), ``resolve_model_config``,
    ``get_model`` -- so the probed model, data, and loss terms match a real run.
    Only the training set is built (no val/test datasets or dataloaders), and its
    configured batching keys are ignored; only the budget is swept.

    Args:
        config: Parsed training config dict (e.g. from ``read_config``).
        model_class: The IP model class to build, e.g. ``InteratomicPotential``.
        start: Initial trial budget, in edges/nodes. The search brackets out from
            here in either direction, so a rough guess is fine. ``None`` derives a
            neutral guess (~16 average structures) from the dataset.
        mode: ``"edge"`` or ``"node"`` -- which count the budget caps. Defaults
            to ``"edge"``.
        device: Device to run on. Defaults to ``"cuda"``.
        safety_factor: Multiplier (0, 1] applied to the largest surviving budget.
            Defaults to 0.9.
        num_trial_batches: Number of largest batches (by the budgeted quantity,
            found by scanning the whole epoch) actually run per candidate. The
            budget is rejected if any of them OOMs. Defaults to 3.
        growth: Multiplier for the exponential bracketing phase. Defaults to 2.0.
        rel_tol: Binary-search stop tolerance. Defaults to 0.05.
        seed: Seed for the sampler shuffle. Defaults to 42.
        verbose: Whether to print progress. Defaults to True.

    Returns:
        The recommended ``max_num`` from :func:`find_max_num`.
    """
    config = process_config(config)

    # Build only the training set -- the probe sweeps batching on it alone, so
    # there is no need for val/test datasets or dataloaders. The `.get(...)`
    # defaults mirror `get_dataloaders`.
    data = config["data"]
    dataset = get_dataset(
        filename=data["trainset_filename"],
        target_names=data.get("target_names", ("energy", "forces")),
        atomic_number=data["atomic_number"],
        r_cut=data["r_cut"],
        collinear=data.get("collinear", False),
        column_names=data.get("column_names", {}),
    )

    config = resolve_model_config(config, dataset)
    model = get_model(
        model_class,
        config["model"],
        loss_hparams=config.pop("loss"),
        metrics_hparams=config.pop("metrics"),
        ema_hparams=config.pop("ema"),
        optimizer_hparams=config.pop("optimizer"),
        lr_scheduler_hparams=config.pop("lr_scheduler"),
        other_hparams=config,
    )

    return find_max_num(
        model,
        dataset,
        start=start,
        mode=mode,
        device=device,
        safety_factor=safety_factor,
        num_trial_batches=num_trial_batches,
        growth=growth,
        rel_tol=rel_tol,
        seed=seed,
        verbose=verbose,
    )


def find_max_num(
    model: torch.nn.Module,
    dataset: Any,
    *,
    start: int | None = None,
    mode: str = "edge",
    device: str | torch.device = "cuda",
    safety_factor: float = 0.9,
    step_fn: Callable[[torch.nn.Module, Any], None] | None = None,
    num_trial_batches: int = 3,
    growth: float = 2.0,
    rel_tol: float = 0.05,
    seed: int = 42,
    verbose: bool = True,
) -> int:
    """Search the largest edge/node budget that survives a training step.

    For a candidate budget the sampler is scanned over a whole epoch to find the
    ``num_trial_batches`` largest batches (by the budgeted quantity); each is run
    through ``step_fn``, which performs a forward and backward pass while peak GPU
    memory is recorded. Scanning the full epoch matters because a realized batch
    can fall well short of its budget, so the true worst case is not among just
    the first few. A CUDA out-of-memory error on any of them marks the budget as
    too big; anything else is treated as a genuine failure and re-raised.

    The search needs only a single ``start`` guess (a rough one is fine) and runs
    in two phases:

    1. **Bracket** -- from ``start``, multiply by ``growth`` while it fits, or
       halve while it OOMs, until a fitting budget and an OOMing budget straddle
       the limit. Growth is capped at the whole-dataset size, beyond which a
       batch cannot grow.
    2. **Binary** -- narrow that bracket, keeping the invariant that the lower
       bound fits and the upper OOMs, until the gap is below ``rel_tol``. The
       lower bound is then the largest known-fitting budget, within ``rel_tol``
       of the true limit.

    The largest fitting budget is then scaled by ``safety_factor`` and returned.

    Args:
        model: The model (or LightningModule) to stress. Moved to ``device`` and
            put in train mode in place.
        dataset: PyG dataset to draw batches from.
        start: Initial trial budget, in edges/nodes. Bracketing expands from here
            in either direction, so a rough guess suffices. ``None`` derives a
            neutral guess (~16 average structures) from the dataset.
        mode: ``"edge"`` or ``"node"`` -- which count the budget caps and how the
            worst-case batch is chosen. Defaults to ``"edge"``.
        device: Device to run on. OOM probing and memory reporting are only
            meaningful on CUDA.
        safety_factor: Multiplier (0, 1] applied to the largest surviving budget
            to leave head-room for fragmentation and larger-than-sampled batches.
            Defaults to 0.9.
        step_fn: Callable ``(model, batch) -> None`` doing one forward + backward.
            Defaults to :func:`default_ip_step`, suited to the IP LightningModule.
        num_trial_batches: Number of largest batches (by the budgeted quantity,
            found by scanning the whole epoch) actually run per candidate. The
            budget is rejected if any of them OOMs, and memory is reported for the
            heaviest. Defaults to 3.
        growth: Multiplier (> 1) for the exponential bracketing phase. Defaults
            to 2.0.
        rel_tol: Binary-search stop tolerance; the returned budget is within this
            fraction of the true limit. Defaults to 0.05.
        seed: Seed for the sampler's shuffle, for reproducibility. Defaults to 42.
        verbose: Whether to print each probe (budget, fit/OOM, peak memory).
            Defaults to True.

    Returns:
        The recommended budget: the largest value that ran without OOM, scaled by
        ``safety_factor`` and floored to an int.

    Raises:
        ValueError: If ``mode`` is invalid, ``growth <= 1``, ``start <= 0``, or
            ``safety_factor`` is not in (0, 1].
        RuntimeError: If even a single-structure batch runs out of memory.
    """
    if mode not in ("edge", "node"):
        raise ValueError(f"`mode` should be 'edge' or 'node' (got '{mode}').")
    if growth <= 1.0:
        raise ValueError(f"`growth` must be > 1 (got {growth}).")
    if not 0.0 < safety_factor <= 1.0:
        raise ValueError(f"`safety_factor` must be in (0, 1] (got {safety_factor}).")
    device = torch.device(device)
    if device.type == "cpu" and MOCK_CPU_MEMORY_LIMIT is None:
        raise ValueError(
            "CPU probing needs `MOCK_CPU_MEMORY_LIMIT` to simulate OOM behavior. "
            "Set the module-level `MOCK_CPU_MEMORY_LIMIT` before calling "
            "`find_max_num`, or use a CUDA device for real memory probing."
        )
    step_fn = step_fn or default_ip_step
    model.to(device)
    model.train()

    total_mem = _device_total_memory(device)

    # A batch can never exceed the whole dataset, so budgets above this are
    # equivalent -- it caps the growth phase.
    key = "num_edges" if mode == "edge" else "num_nodes"
    sizes = [getattr(dataset[i], key) for i in range(len(dataset))]
    max_possible = sum(sizes)

    if start is None:
        # Neutral guess: ~16 average structures. Bracketing corrects it either way.
        start = max(1, int(16 * max_possible / len(sizes)))
    elif start <= 0:
        raise ValueError(f"`start` must be positive (got {start}).")
    start = min(start, max_possible)

    # Seed once for the whole search (not per probe): the sampler shuffles via
    # the global RNG, so re-seeding each probe would force every budget to see
    # the identical permutation. Seeding once lets the draws vary across probes
    # while keeping the search reproducible.
    torch.manual_seed(seed)

    # The ProbeResult at the largest fitting budget, reused in the final summary.
    best: ProbeResult | None = None
    printed_header = False

    def fits(budget: int) -> bool:
        nonlocal best, printed_header
        results = _probe_budget(
            model,
            dataset,
            budget,
            mode,
            device,
            step_fn,
            num_trial_batches,
        )
        result = _representative_probe(results)
        if verbose:
            if not printed_header:
                print("\nDynamic batch budget probe")
                print("=" * 40)
                printed_header = True
            unit = "edges" if mode == "edge" else "nodes"
            print(f"\n{'-' * 40}")
            print(f"budget {budget} {unit} ({len(results)}/{num_trial_batches} trials)")
            for i, trial_result in enumerate(results, start=1):
                print(_fmt_probe(trial_result, mode, total_mem, trial=i))
        if result.fits:
            best = result

        return result.fits

    # Phase 1: exponential bracketing into `low` (fits) and `high` (OOMs).
    if fits(start):
        low = start
        while True:
            if low >= max_possible:
                # The whole dataset fits in one batch; no OOM regime exists.
                return _report(low, best, mode, safety_factor, total_mem, verbose)
            high = min(int(low * growth), max_possible)
            if fits(high):
                low = high
            else:
                break
    else:
        high = start
        low = start
        while True:
            low = low // 2
            if low < 1:
                raise RuntimeError(
                    "Even a single-structure batch runs out of memory; the model "
                    "does not fit on this device."
                )
            if fits(low):
                break
            high = low

    # Phase 2: binary search for the boundary. The invariant `low` fits / `high`
    # OOMs is preserved, so on exit `low` is the largest known-fitting budget,
    # within `rel_tol` of the true limit -- no extra refinement is needed.
    while high - low > rel_tol * high:
        mid = (low + high) // 2
        if mid == low:
            break
        if fits(mid):
            low = mid
        else:
            high = mid

    return _report(low, best, mode, safety_factor, total_mem, verbose)


def default_ip_step(model: torch.nn.Module, batch: Any) -> None:
    """Run one forward + backward for an IP LightningModule on ``batch``.

    Calls the module to get energy/forces/stress/magnetic-force predictions,
    backpropagates a dummy scalar loss over whichever are present, and clears
    grads. The point is to build the same autograd graph (including the
    force-gradient double-backward) that training does, so peak memory matches.
    A dummy loss is used instead of the real ``training_step`` so no Lightning
    ``Trainer`` (which ``self.log`` requires) needs to be attached.

    Args:
        model: An :class:`InteratomicPotentialLitModule`-like module whose call
            returns ``(e_pred, f_pred, s_pred, mf_pred)``.
        batch: A PyG batch already moved to the target device.
    """
    model.zero_grad(set_to_none=True)
    e_pred, f_pred, s_pred, mf_pred = model(batch)

    loss = e_pred.float().pow(2).mean()
    for tensor in (f_pred, s_pred, mf_pred):
        if tensor is not None:
            loss = loss + tensor.float().pow(2).mean()

    loss.backward()
    model.zero_grad(set_to_none=True)


def _fmt_mem(result: ProbeResult, total: int | None) -> str:
    """Format measured CUDA memory or synthetic CPU mock memory."""
    if result.peak_alloc is None:
        return "memory n/a"
    text = f"{_fmt_bytes(result.peak_alloc)} alloc"
    if result.peak_reserved is not None:
        text += f", {_fmt_bytes(result.peak_reserved)} reserved"
        if total:
            target = "limit" if MOCK_CPU_MEMORY_LIMIT is not None else "card"
            text += f" ({100 * result.peak_reserved / total:.0f}% of {target})"

    return text


def _fmt_bytes(num_bytes: int) -> str:
    """Format memory with enough precision for small CPU mock values."""
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(value) < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(value)} {unit}"

            return f"{value:.2f} {unit}"
        value /= 1024.0

    raise RuntimeError("unreachable")


def _fmt_probe(
    result: ProbeResult, mode: str, total: int | None, trial: int | None = None
) -> str:
    """Format a single probe line: budget, realized batch, and outcome/memory."""
    unit = "edges" if mode == "edge" else "nodes"
    budget = f"budget {result.budget:>8d} {unit}"
    batch = (
        f"batch data: {result.num_edges:>7d} edges, "
        f"{result.num_nodes:>6d} nodes, {result.num_graphs:>4d} graphs"
    )
    status = "OK " if result.fits else "OOM"
    outcome = f"{status}   {_fmt_mem(result, total)}"
    trial_label = "" if trial is None else f" | trial {trial:>2d}"

    return f"  {budget}{trial_label} | {batch} | {outcome}"


def _report(
    largest_ok: int,
    best: ProbeResult | None,
    mode: str,
    safety_factor: float,
    total: int | None,
    verbose: bool,
) -> int:
    """Print a summary (when ``verbose``) and return the recommended budget.

    The recommendation is ``largest_ok`` scaled by ``safety_factor``; the summary
    also shows the realized worst-case batch and its peak memory at that budget.
    """
    recommended = int(largest_ok * safety_factor)
    if verbose:
        label = f"max_num_{mode}s"
        lines = [f"\nLargest fitting {label}: {largest_ok}"]
        if best is not None:
            lines.append(
                f"  realized worst batch: {best.num_edges} edges, "
                f"{best.num_nodes} nodes, {best.num_graphs} graphs"
            )
            mem = _fmt_mem(best, total)
            if mem:
                lines.append(f"  peak memory: {mem}")
        lines.append(f"Recommended {label} (x{safety_factor}): {recommended}")
        print("\n".join(lines))

    return recommended


def _probe_budget(
    model: torch.nn.Module,
    dataset: Any,
    budget: int,
    mode: str,
    device: torch.device,
    step_fn: Callable[[torch.nn.Module, Any], None],
    num_trial_batches: int,
) -> list[ProbeResult]:
    """Probe one budget and return one :class:`ProbeResult` per trial batch.

    Scans the whole epoch to keep the ``num_trial_batches`` largest batches (by
    the budgeted quantity) -- a realized batch can fall well short of its budget,
    so the worst case is not among just the first few -- then runs each, largest
    first. The budget fails if any OOMs (stopping at the first one), so the
    returned list contains all trial batches that actually ran.
    """
    size_attr = "num_edges" if mode == "edge" else "num_nodes"

    # Keep the largest `num_trial_batches` index lists via a min-heap keyed on size.
    # If one shuffled pass has fewer batches than requested, scan a few more passes
    # so CPU mock runs and tiny datasets can still exercise the requested trial count.
    # We collate only when running each probe so previously run batches are not kept
    # alive after `.to(device)` mutates them onto the GPU.
    largest: list[tuple[int, int, list[int]]] = []
    counter = 0
    for _ in range(MAX_SAMPLER_PASSES):
        sampler = LengthlessDynamicBatchSampler(
            dataset, max_num=budget, mode=mode, shuffle=True
        )
        for indices in sampler:
            size = sum(int(getattr(dataset[i], size_attr)) for i in indices)
            if len(largest) < num_trial_batches:
                heapq.heappush(largest, (size, counter, indices))
            elif size > largest[0][0]:
                heapq.heapreplace(largest, (size, counter, indices))
            counter += 1
        if len(largest) >= num_trial_batches:
            break

    if not largest:
        return [ProbeResult(budget, True, 0, 0, 0, None, None)]

    batches = [indices for _, _, indices in sorted(largest, reverse=True)]
    ran: list[ProbeResult] = []
    for indices in batches:
        batch = next(iter(DataLoader(dataset, batch_sampler=[indices])))
        result = _run_one_batch(
            model,
            batch,
            budget,
            mode,
            device,
            step_fn,
        )
        ran.append(result)
        if not result.fits:
            break
    return ran


def _representative_probe(results: list[ProbeResult]) -> ProbeResult:
    """Return the result that decides whether a budget fits and summarizes memory."""
    failed = [r for r in results if not r.fits]
    if failed:
        return failed[0]

    return max(results, key=lambda r: r.peak_reserved or 0)


def _run_one_batch(
    model: torch.nn.Module,
    batch: Any,
    budget: int,
    mode: str,
    device: torch.device,
    step_fn: Callable[[torch.nn.Module, Any], None],
) -> ProbeResult:
    """Run ``step_fn`` on one batch and return its :class:`ProbeResult`.

    The batch composition is recorded regardless of outcome (it is known before
    the step). Peak memory is filled in on success and only on CUDA; a CUDA OOM
    sets ``fits=False`` after syncing and freeing the cache. Any non-OOM error
    propagates.
    """
    result = ProbeResult(
        budget=budget,
        fits=True,
        num_edges=int(batch.num_edges),
        num_nodes=int(batch.num_nodes),
        num_graphs=int(batch.num_graphs),
        peak_alloc=None,
        peak_reserved=None,
    )

    if device.type == "cpu" and MOCK_CPU_MEMORY_LIMIT is not None:
        mock_reserved = _mock_cpu_reserved(batch, mode)
        result.peak_alloc = mock_reserved
        result.peak_reserved = mock_reserved
        if mock_reserved > MOCK_CPU_MEMORY_LIMIT:
            result.fits = False

            return result
        step_fn(model, batch.to(device))

        return result

    try:
        _reset_memory_stats(device)
        step_fn(model, batch.to(device))
        _sync_device(device)
        result.peak_alloc, result.peak_reserved = _memory_stats(device)
    except torch.cuda.OutOfMemoryError:
        # Surface any async error now, while we can still attribute it to OOM.
        _sync_device(device)
        result.fits = False
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        result.fits = False
    finally:
        _empty_cache(device)
        _reset_memory_stats(device)

    return result


def _mock_cpu_reserved(batch: Any, mode: str) -> int:
    """Return synthetic CPU reserved memory for smoke-testing OOM search logic."""
    num = batch.num_edges if mode == "edge" else batch.num_nodes

    return int(num) * MOCK_CPU_BYTES_PER_UNIT


def _device_total_memory(device: torch.device) -> int | None:
    """Return total CUDA device memory, or None for CPU smoke tests."""
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).total_memory
    if device.type == "cpu":
        return MOCK_CPU_MEMORY_LIMIT

    return None


def _reset_memory_stats(device: torch.device) -> None:
    """Reset peak memory stats on devices that support it."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _memory_stats(device: torch.device) -> tuple[int | None, int | None]:
    """Return CUDA peak allocated/reserved memory, or None off CUDA."""
    if device.type == "cuda":
        return (
            torch.cuda.max_memory_allocated(device),
            torch.cuda.max_memory_reserved(device),
        )

    return None, None


def _sync_device(device: torch.device) -> None:
    """Synchronize CUDA work before reading memory or classifying failures."""
    if device.type == "cuda":
        torch.cuda.synchronize()


def _empty_cache(device: torch.device) -> None:
    """Release cached CUDA memory between probes when available."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    # Pick the same config/model you train with; only batching is swept.
    model_class = InteratomicPotentialMagnetic
    config_file = (
        Path(__file__).parent.parent / "scripts" / "configs" / "config_ip_magnetic.yaml"
    )

    config = read_config(config_file)
    probe_from_config(
        config,
        model_class,
        start=None,  # auto-derive a starting guess from the dataset
        mode="edge",
        device="cuda",  # use `cpu` to do a mock test
        safety_factor=0.9,
        num_trial_batches=20,
        growth=2.0,
        rel_tol=0.05,
        seed=42,
        verbose=True,
    )
