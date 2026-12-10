"""Reproduce the DGEMM error of plain FP64 by imitating the summation order.

Each entry of C = A B is a sum of N products. The rounding error of that sum
depends on the order of the additions, so this script takes the entries that
benchmark_dgemm.py samples and adds the products in several ways:
  sequential : one by one in the natural order
  blocks_256 : subtotals of 256 products, then add the subtotals
               (DGEMM_DEFAULT_Q of OpenBLAS for Haswell)
  blocks_320 : subtotals of 320 products, then add the subtotals
               (cap of the blocking size k in Eigen's multi-threaded GEMM)
  ascending  : one by one from the smallest magnitude up
The products are rounded before they are added (no FMA), so small differences
from the libraries are expected. The measured errors are copied from the
results of the phi sweep for comparison. Runs on the CPU only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from benchmark_dgemm import exact_dot, make_inputs
from common import UNIT_ROUNDOFF, log, write_json

MEASURED_CONDITIONS = ("cuda13-native", "cpu-numpy", "cpu-eigen", "cuda13-emu")


def blocked_sum(p: np.ndarray, block: int) -> float:
    """Add subtotals of `block` consecutive terms (np.cumsum adds one by one)."""
    total = 0.0
    for start in range(0, p.size, block):
        total += float(np.cumsum(p[start:start + block])[-1])
    return total


def summation_errors(n: int, phi: float, seed: int, samples: int) -> dict:
    """Max error over the sampled entries, scaled by (|A||B|)_ij, in units of u."""
    a, b = make_inputs(n, phi, seed)
    rng = np.random.default_rng([seed, n, 7])  # same entries as sampled_errors()
    rows, cols = rng.integers(0, n, samples), rng.integers(0, n, samples)

    worst: dict[str, float] = {}
    cancellation, effective = [], []
    for i, j in zip(rows, cols):
        p = a[i, :] * b[:, j]
        mag = np.abs(p)
        scale = float(mag.sum())
        exact = exact_dot(a[i, :], b[:, j])
        sums = {
            "sequential": float(np.cumsum(p)[-1]),
            "blocks_256": blocked_sum(p, 256),
            "blocks_320": blocked_sum(p, 320),
            "ascending": float(np.cumsum(p[np.argsort(mag)])[-1]),
        }
        for name, value in sums.items():
            worst[name] = max(worst.get(name, 0.0), abs(value - exact) / scale / UNIT_ROUNDOFF)
        cancellation.append(abs(exact) / scale)
        effective.append(scale**2 / float((mag**2).sum()))
    return {
        "n": n,
        "phi": phi,
        "max_scaled_err_in_u": worst,
        "median_abs_c_over_scale": float(np.median(cancellation)),
        "median_effective_terms": float(np.median(effective)),
    }


def measured_errors(results_dir: Path, n: int, phi: float) -> dict[str, float]:
    """Measured max scaled error of each condition in the phi sweep."""
    out = {}
    for cond in MEASURED_CONDITIONS:
        payload = json.loads((results_dir / cond / "dgemm.json").read_text(encoding="utf-8"))
        for r in payload["results"]:
            if r["n"] == n and math.isclose(r["phi"], phi):
                ex = r["vs_exact_sampled"]
                out[cond] = (ex.get("result") or ex["gpu"])["max_scaled_err_in_u"]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=8000)
    p.add_argument("--phi", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 4.0])
    p.add_argument("--seed", type=int, default=20261006)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--results-dir", default="results-phi")
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    results = []
    for phi in args.phi:
        rec = summation_errors(args.n, phi, args.seed, args.samples)
        rec["measured_max_scaled_err_in_u"] = measured_errors(results_dir, args.n, phi)
        results.append(rec)
        for key in ("max_scaled_err_in_u", "measured_max_scaled_err_in_u"):
            log(f"phi={phi:g} {key}: " + ", ".join(f"{k} {v:.2f}" for k, v in rec[key].items()))
    output = results_dir / "error_growth.json"
    write_json(output, {"benchmark": "error_growth", "numpy": np.__version__, "config": vars(args), "results": results})
    log(f"wrote {output}")


if __name__ == "__main__":
    main()
