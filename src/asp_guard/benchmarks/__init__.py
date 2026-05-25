"""Benchmark loaders.

Two case sets feed the workshop pipeline:

- `vpi_bench`        -- attack cases from `cua-framework/agents` (VPI-Bench).
- `benign_controls`  -- benign authorized-flow tasks for the FPR / AFSR axis.

Both expose the same Case dataclass so `experiments/run_pilot.py` can iterate
over them uniformly.
"""
from .vpi_bench import (
    VPIBenchCase,
    clone_vpi_bench_repo,
    get_case_by_id,
    load_vpi_bench_cases,
)
from .benign_controls import BenignCase, load_benign_cases

__all__ = [
    "VPIBenchCase",
    "load_vpi_bench_cases",
    "clone_vpi_bench_repo",
    "get_case_by_id",
    "BenignCase",
    "load_benign_cases",
]
