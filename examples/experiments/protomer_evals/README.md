# Charge and protomer evaluation

Post-hoc evaluation of generated molecules against their reference net charge and their own
protomer/tautomer distribution at a given pH.

| file | what it is |
| --- | --- |
| [run_protomer_evals.py](run_protomer_evals.py) | the CLI and the evaluation |
| [dimorphite_correction.py](dimorphite_correction.py) | the single plausibility-corrected Dimorphite-DL state, ported from [PatWalters/protonate_utils](https://github.com/PatWalters/protonate_utils) |

For each relaxed sample it records whether the formal charge matches the reference
(`charge_match`) and, per method, whether the sample is one of its own enumerated protomers
(`in_<method>_protomer_dist`); `charge_and_tautomer_<method>` requires both. Rates are over
samples that are valid after relaxation. Results go to `<output-dir>/protomer_rowwise.pkl`
and `<output-dir>/protomer_summary.json`; methods already present in an existing
`protomer_rowwise.pkl` are skipped unless `--overwrite` is given.

Methods: `molscrub`, `dimorphite`, `dimorphite_corrected`, `chemaxon`. Molscrub is installed with shepherd-score. The two Dimorphite
methods need `uv pip install dimorphite-dl`; `chemaxon` needs a license plus `--cxcalc` and
`--molconvert`.

```bash
python generate.py --model max --molblock-charges refs.pkl --charge -1 --evaluate --output-dir out/charge_m1
python examples/experiments/protomer_evals/run_protomer_evals.py --output-dir out/charge_m1 \
  --methods molscrub dimorphite_corrected
```

It also runs as part of [run_zinc20_benchmark.py](../run_zinc20_benchmark.py), which imports
it (`from protomer_evals import main`) and calls it on `combined_results.pkl` once the
benchmark has finished.
