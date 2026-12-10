"""Cold-start timing for five daily logs and three launches per log (Table D2)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib import import_module
import json
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from typing import Callable

import torch
from torch import Tensor

from mf_stgnn.config import INPUT_WINDOW

from .models import Table7Model
from .variants import VARIANTS


_WORKER_RESULT = "TABLE7_FORECAST_READY "


@dataclass
class DeploymentCase:
    """A loaded checkpoint, one forecast window, and an origin-day log encoder."""

    model: Table7Model
    history: Tensor
    coordinates: Tensor
    n_wall: int
    physical_matrix: Tensor
    offset_mm: Tensor
    scale_mm: Tensor
    encode: Callable[[], tuple[Tensor, Tensor]] | None = None

    def __post_init__(self) -> None:
        _validate_window(self.history)


def _validate_window(history: Tensor) -> None:
    if (not isinstance(history, Tensor) or history.ndim != 3 or history.size(0) != 1
            or history.size(-1) != INPUT_WINDOW):
        raise ValueError("supply a single forecast window [1, N, 7] for each launch")


@torch.inference_mode()
def _measure(provider: str, variant: str, day: str) -> dict:
    module, function = provider.split(":", 1)
    case = getattr(import_module(module), function)(variant, day)
    if case.model.variant != variant or (case.encode is None) != (variant == "A"):
        raise ValueError("the loaded model and encoder must match the requested variant")
    _validate_window(case.history)
    device = case.history.device
    case.model.eval()
    units = mask = encoding = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if case.encode is not None:
        start = perf_counter_ns()
        units, mask = case.encode()
        units, mask = units.to(device), mask.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        encoding = (perf_counter_ns() - start) / 1e9
    start = perf_counter_ns()
    prediction = case.model(case.history, case.coordinates, case.n_wall, case.physical_matrix,
                            units, mask)
    forecast_mm = prediction[0, :, 0] * case.scale_mm + case.offset_mm
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    finish = perf_counter_ns()
    if forecast_mm.shape != case.history.shape[1:2] or not torch.isfinite(forecast_mm).all():
        raise ValueError("the run did not produce a finite forecast for every node")
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None
    result = dict(encoding_s=encoding, prediction_s=(finish - start) / 1e9,
                  peak_gpu_gib=peak)
    print(_WORKER_RESULT + json.dumps(result, allow_nan=False), flush=True)
    return result


def _launch(args: list[str]) -> dict:
    """Time launch to the ready message on the parent's clock, then reap the worker."""
    launched = perf_counter_ns()
    worker = subprocess.Popen(args, stdout=subprocess.PIPE, text=True)
    try:
        for line in worker.stdout:
            if line.startswith(_WORKER_RESULT):
                finished = perf_counter_ns()
                row = json.loads(line[len(_WORKER_RESULT):])
                break
        else:
            worker.wait()
            if worker.returncode:
                raise subprocess.CalledProcessError(worker.returncode, args)
            raise RuntimeError("deployment worker exited without a forecast-ready message")
        worker.communicate()
        if worker.returncode:
            raise subprocess.CalledProcessError(worker.returncode, args)
    finally:
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        worker.stdout.close()
    row["cold_start_s"] = (finished - launched) / 1e9
    return row


def benchmark(provider: str, variant: str, days: list[str]) -> dict:
    """Report medians over 15 fresh processes and the maximum allocated GPU memory."""
    if variant not in VARIANTS or len(days) != 5 or len(set(days)) != 5:
        raise ValueError("specify a Table 7 variant and five distinct daily log identifiers")
    runs = []
    for day in days:
        args = [sys.executable, "-B", "-m", "table7.deployment", provider, variant, day, "--worker"]
        for _ in range(3):
            runs.append(_launch(args))
    peaks = [r["peak_gpu_gib"] for r in runs if r["peak_gpu_gib"] is not None]
    return {
        "variant": variant,
        "encoding_s": None if variant == "A" else median(r["encoding_s"] for r in runs),
        "prediction_s": median(r["prediction_s"] for r in runs),
        "cold_start_s": median(r["cold_start_s"] for r in runs),
        "peak_gpu_gib": max(peaks) if peaks else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", help="importable module:function returning a DeploymentCase")
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("days", nargs="+", help="daily log identifiers supplied to the provider")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        _measure(args.provider, args.variant, args.days[0])
    else:
        print(json.dumps(benchmark(args.provider, args.variant, args.days), allow_nan=False), flush=True)
