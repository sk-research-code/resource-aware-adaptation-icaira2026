"""
Resource measurement helpers per the research plan's Section 7 measurement
procedure: reset peak-memory stats before training, synchronize GPU around
timed blocks, record peak allocated/reserved memory and wall time using one
consistent definition for every run.
"""

import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch


class ResourceLogger:
    """One instance per run. Call reset() before training starts, then
    wrap each timed phase (e.g. a training epoch) in `epoch()`, and call
    save() at the end to write resource_metrics.json.
    """

    def __init__(self, strategy: str, label_budget, seed: int, device: str = "cuda"):
        self.strategy = strategy
        self.label_budget = label_budget
        self.seed = seed
        self.device = device
        self.epoch_times_s = []
        self._wall_start = None
        self._wall_end = None

    def reset_peak_memory(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

    def start_wall_clock(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self._wall_start = time.perf_counter()

    def stop_wall_clock(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self._wall_end = time.perf_counter()

    @contextmanager
    def epoch(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        yield
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self.epoch_times_s.append(time.perf_counter() - t0)

    def peak_memory_gb(self) -> dict:
        if not torch.cuda.is_available():
            return {"peak_allocated_memory_gb": None, "peak_reserved_memory_gb": None}
        return {
            "peak_allocated_memory_gb": round(torch.cuda.max_memory_allocated(self.device) / 1e9, 4),
            "peak_reserved_memory_gb": round(torch.cuda.max_memory_reserved(self.device) / 1e9, 4),
        }

    def summary(self, extra: dict = None) -> dict:
        wall_time_hours = None
        if self._wall_start is not None and self._wall_end is not None:
            wall_time_hours = round((self._wall_end - self._wall_start) / 3600, 6)

        out = {
            "strategy": self.strategy,
            "label_budget": self.label_budget,
            "seed": self.seed,
            "num_epochs_recorded": len(self.epoch_times_s),
            "mean_epoch_time_minutes": round(sum(self.epoch_times_s) / len(self.epoch_times_s) / 60, 4)
            if self.epoch_times_s else None,
            "total_wall_time_hours": wall_time_hours,
            **self.peak_memory_gb(),
        }
        if extra:
            out.update(extra)
        return out

    def save(self, path, extra: dict = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summary(extra), indent=2))
        return path
