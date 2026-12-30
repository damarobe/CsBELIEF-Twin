#!/usr/bin/env python3
"""Measure isolated-process batch-64 runtime and true OS peak RSS memory (GB) for Table XI.

Running each model in its own subprocess guarantees that `ru_maxrss` reflects the
true peak resident set size of that model's execution without contamination from
other models loaded in the same process.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

OUT_PATH = Path("outputs/manuscript/table_rollout_runtime_cf.json")
MODELS = ("Transformer", "Mamba-2", "Deep factor graph", "CsBELIEF-Twin")


def _profile_single(model_name: str) -> None:
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)

    import torch

    from csbelief_twin.config import CsBELIEFConfig
    from csbelief_twin.data.schema import CovariateRobustScaler, collate_site_windows
    from csbelief_twin.data.splits import split_blocked_by_site
    from csbelief_twin.evaluation.diagnostics import profile_model_runtime
    from scripts.run_manuscript_experiments import build_model, load_zenodo_multicomp

    torch.set_num_threads(4)
    ws, _ = load_zenodo_multicomp()
    tr_ws, _, _ = split_blocked_by_site(ws, seed=11)
    sc = CovariateRobustScaler().fit(tr_ws)
    b64 = collate_site_windows(sc.transform_windows(tr_ws[:64]))

    cfg = CsBELIEFConfig(num_sites=2048)
    model = build_model(model_name, cfg, seed=11)
    res = profile_model_runtime(model, b64, n_warmup=2, n_runs=5, num_samples=64)
    print(json.dumps(res))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    if args.model is not None:
        _profile_single(args.model)
        return

    profile: dict = {}
    for m in MODELS:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--model", m],
            capture_output=True,
            text=True,
            check=True,
        )
        # Last non-empty line is the JSON payload
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        res = json.loads(lines[-1])
        profile[m] = res
        print(
            f"[RSS-Prof] {m:20s} | Params={res['params_m']:.3f}M "
            f"| {res['ms_per_batch']:.1f} ms/batch | Peak RSS={res['peak_gb']:.3f} GB",
            flush=True,
        )

    data = json.loads(OUT_PATH.read_text())
    data["runtime_profile_bs64"] = profile
    OUT_PATH.write_text(json.dumps(data, indent=2))
    print(f"Updated runtime_profile_bs64 in {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
