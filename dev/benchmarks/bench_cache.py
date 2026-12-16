"""Share immutable CPU inputs across isolated benchmark workers in one run."""

import hashlib
import json
import tempfile
import time
from pathlib import Path

import torch


class BenchmarkCache:
    """Store seeded reference states, graph inputs and exported models per sweep."""

    def __init__(self, directory, record, graph_directory=None):
        self.directory = directory
        self.graph_directory = graph_directory or directory
        self.hits = record["cache_hits"] = {}
        self.times = record["prepare_ms"] = {}

    def path(self, kind, *inputs):
        """Return a path keyed by all inputs to one artifact, or None without caching."""
        directory = self.graph_directory if kind == "graph" else self.directory
        if directory is None:
            return None

        directory.mkdir(parents=True, exist_ok=True)
        key = json.dumps((torch.__version__, inputs), sort_keys=True, default=str)
        digest = hashlib.sha256(key.encode()).hexdigest()
        path = directory / f"{kind}-{digest}.pt"
        self.hits[kind] = path.exists()

        return path

    def model(self, config, seed, reference, compact=None):
        """Build fresh modules from the same seeded CPU initialization."""
        start = time.perf_counter()
        path = self.path("weights", config, seed, str(torch.get_default_dtype()))
        if compact is None or path is None or not path.exists():
            model = reference()
            state = model.state_dict()
            if path and not path.exists():
                _save(state, path)
            if compact is None:
                self.hits.pop("weights", None)
                self.times["model"] = 1000 * (time.perf_counter() - start)
                return model
            del model
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)

        model = compact()
        model.load_state_dict(state, strict=True)
        self.times["model"] = 1000 * (time.perf_counter() - start)

        return model

    def graph(self, spec, build, reciprocal):
        """Keep pair indices with the exact CPU edge ordering that produced them."""
        start = time.perf_counter()
        path = self.path("graph", spec)
        hit = path and path.exists()
        if hit:
            graph, indices = torch.load(
                path, map_location="cpu", weights_only=True, mmap=True
            )
        else:
            graph, indices = build(), None

        self.times["graph"] = 1000 * (time.perf_counter() - start)
        start = time.perf_counter()
        if path and reciprocal:
            self.hits["reciprocal"] = indices is not None
        need_pairs = reciprocal and indices is None
        if reciprocal:
            from natto.ops import WeightRows

            from carnet.module.reciprocal import ReciprocalEdges

        if need_pairs:
            indices = ReciprocalEdges.graph_indices(
                graph["edge_idx"], graph["shifts"].long()
            )
        self.times["pairing"] = 1000 * (time.perf_counter() - start)
        if path and (not hit or need_pairs):
            start = time.perf_counter()
            _save((graph, indices), path)
            self.times["graph_write"] = 1000 * (time.perf_counter() - start)
        if not reciprocal:
            return graph, None

        pairs, rows = indices
        forward, reverse = pairs.unbind()

        return graph, ReciprocalEdges(forward, WeightRows(rows, len(forward)), reverse)


def _save(data, path):
    # Parallel workers must never see a partially written file.
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        torch.save(data, temporary)
        temporary.replace(path)
