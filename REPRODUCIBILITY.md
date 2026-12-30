# Reproducibility Guide

This guide maps every table (Tables III–XI), figure, and diagnostic in the **CsBELIEF-Twin** manuscript to the exact command, seed set, and logged JSON output required to reproduce it.

## Fixed Random Seeds
All multi-seed benchmarks use the deterministic seed set:
```python
SEEDS = [11, 29, 47, 71, 101]
```
Sensitivity sweeps (Table VIII, 60 runs across 6 hyperparameter grids) use `SEEDS[:3] = [11, 29, 47]`.

## Mapping Manuscript Tables to Commands & Logged Outputs

| Manuscript Table | Description | Logged Output File | Reproduction Command |
|---|---|---|---|
| **Table III** | BP convergence, iterations, $>1\%$ projection rate, $^{134}\text{Cs}/^{137}\text{Cs}$ log-ratio MAE, $^{137}\text{Cs}/^{133}\text{Cs}$ CV$^\dagger$ | `outputs/manuscript/table_main_and_diag.json` & `table_process_aux.json` | `python3 scripts/run_manuscript_experiments.py --stage main --epochs-main 20 --workers 4` |
| **Table IV** | Main 11-model comparison on 586 multi-compartment Zenodo sites (5 seeds) + Wilcoxon–Holm tests | `outputs/manuscript/table_main_and_diag.json` | Same `--stage main` command (also saves 5 seed checkpoints to `outputs/manuscript/checkpoints/`) |
| **Table V** | Generalization across 6 split regimes (random-record, blocked-site, blocked forest-type, 2016–2017 Zenodo, 2019–2020$^\dagger$, 2022–2024 litterfall$^\dagger$) | `outputs/manuscript/table_splits.json` | `python3 scripts/run_manuscript_experiments.py --stage splits --epochs-aux 15 --workers 4` |
| **Table VI** | Independent process-factor reconstruction (Zenodo 1,069 soil profiles + process benchmark$^\dagger$) | `outputs/manuscript/table_main_and_diag.json` & `table_process_aux.json` | `python3 scripts/run_manuscript_experiments.py --stage process --epochs-aux 15 --workers 4` |
| **Table VII** | 9 ablation variants vs. Full CsBELIEF-Twin (5 seeds, paired differences) | `outputs/manuscript/table_ablations.json` | `python3 scripts/run_manuscript_experiments.py --stage ablations --epochs-aux 12 --workers 4` |
| **Table VIII** | 6 hyperparameter sensitivity sweeps × 3 seeds (60 runs) | `outputs/manuscript/table_sensitivity.json` | `python3 scripts/run_manuscript_experiments.py --stage sensitivity --epochs-aux 10 --workers 4` |
| **Table IX** | Evidence-removal uncertainty response across 6 modalities | `outputs/manuscript/table_rollout_runtime_cf.json` & `table_process_aux.json` | `python3 scripts/run_manuscript_experiments.py --stage final` |
| **Table X** | 10 / 30 / 50-year open-loop stability, closure, and PICP$_{95}^\dagger$ | `outputs/manuscript/table_rollout_runtime_cf.json` & `table_process_aux.json` | Same `--stage final` + `--stage process` |
| **Table XI** | Batch-64 computational profile (Params M, ms/batch, isolated-process OS Peak RSS GB) | `outputs/manuscript/table_rollout_runtime_cf.json` | `python3 scripts/profile_runtime_isolated.py` |
| **Sec. IX–X** | Counterfactuals (5 scenarios), species stem falsification, FES–uptake confounding, 2-hop support graph | `outputs/manuscript/table_rollout_runtime_cf.json` | `python3 scripts/run_manuscript_experiments.py --stage final` |
| **Manuscript `.tex`** | Populate all 9 results tables from JSON outputs | `manuscript/CsBELIEF_Twin_IEEE_12page_filled.tex` | `python3 scripts/fill_manuscript_tables.py` |
| **Tutorial Visuals** | Regenerate all four 300-DPI PNG figures from JSON + seed-11 checkpoint | `docs/figures/fig1..fig4.png` | `python3 scripts/generate_tutorial_figures.py` |

## Fast Smoke Test (~30 seconds)
To verify installation, physical invariants (exact IAEA decay, mass closure $E_{\text{bal}} < 10^{-6}$, non-negativity, Tobit censoring, counterfactuals), and end-to-end training without running the full 5-seed study:
```bash
pytest -v
python3 scripts/run_experiments.py --dataset simulated --mode quick --output-dir outputs
```

## Notes on Resumable Caching & Hardware
- `scripts/run_manuscript_experiments.py` automatically caches each `(stage, model/variant, seed)` job atomically under `outputs/manuscript/cache/` and sets `OMP_NUM_THREADS=1` per worker to avoid OpenMP contention across parallel workers.
- Reference experiments were executed on a 4-core CPU Linux VM (15 GB RAM, Python 3.12, PyTorch CPU). Peak memory at batch size 64 never exceeds `0.46 GB` RSS (`Table XI`).
