# REOS and out-of-distribution rings

[run_reos_ood_evals.py](run_reos_ood_evals.py) checks relaxed molecules in `combined_rowwise.pkl` from `generate.py --evaluate`. It uses `molblocks_post_opt` when present and falls back to `molblocks` only if the column is absent. The benchmark preserves formal charges and explicit hydrogens because some rules depend on atom degree. The first run may download the alert definitions and ChEMBL ring counts.

```bash
uv pip install useful_rdkit_utils
python examples/experiments/reos_ood_evals/run_reos_ood_evals.py --output-dir out/charge_m1
```

To evaluate existing benchmark results, pass the path to `combined_results.pkl` with `--rowwise`.

The script writes `reos_ood_rowwise.pkl` in the input row order and reuses it on subsequent runs unless you pass `--overwrite`.

| Column | Meaning |
| --- | --- |
| `reos_count` | Number of distinct alerts exceeding their allowed match count, grouped by rule set and description |
| `reos_flag` | 1 if at least one rule was exceeded |
| `ood_ring` | 1 if any ring system has zero occurrences in ChEMBL, 0 for acyclic molecules or all known rings |
| `structural_error` | Parsing or ring lookup failure, empty on success |

In `reos_ood_summary.json`, `flag_rate` and `ood_rate` are fractions of molecules. Both rates exclude missing or unparseable molblocks and are null if no molecules could be parsed. A failed ring lookup counts as OOD and is recorded in `structural_error`, matching the benchmark's treatment of unknown ring systems.
