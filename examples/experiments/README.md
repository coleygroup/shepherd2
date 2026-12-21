# Experiment scripts

Scripts used for preprint generation, evaluation, and optimization. Run any script with `--help` for all options.

While the basic operations for interaction-conditioned generation and composition can be done using this repository alone, to run the exact experiments you will need to download the `shepherd2-moses-input_data.zip` (e.g., reference molecules, PDBQTs for docking, etc.) from [Zenodo](https://doi.org/10.5281/zenodo.22798054).

## Evaluation


### Interaction conditioned generation

#### MOSES
[run_moses_benchmark.py](run_moses_benchmark.py): 20 samples for each of 100 MOSES-aq references.

Add `--model max` and choose a separate output directory to run any mode with ShEPhERD-2 Max. All MOSES-aq references are neutral, so Max targets a net charge of zero.

```bash
# Interaction-conditioned generation
python examples/experiments/run_moses_benchmark.py \
    --mode conditional --output-dir out/moses_conditional

python examples/experiments/run_moses_benchmark.py \
    --mode conditional --output-dir out/moses_conditional_add4_atoms_2_pharms \
    --add-atoms 4 --add-pharms 2

python examples/experiments/run_moses_benchmark.py \
    --mode conditional --output-dir out/moses_conditional_add8_atoms_4_pharms \
    --add-atoms 8 --add-pharms 4

# Pharmacophore conditioned generation
python examples/experiments/run_moses_benchmark.py \
    --mode pharm-full --output-dir out/moses_pharm_full

python examples/experiments/run_moses_benchmark.py \
    --mode pharm-priority --output-dir out/moses_pharm_priority

python examples/experiments/run_moses_benchmark.py \
    --mode pharm-priority-only --output-dir out/moses_pharm_priority_only

# Scaffold conditioned generation
python examples/experiments/run_moses_benchmark.py \
    --mode scaffold-random-hetero --output-dir out/moses_scaffold_random_hetero

python examples/experiments/run_moses_benchmark.py \
    --mode scaffold-brics --output-dir out/moses_scaffold_brics
```

#### MolGenBench
[run_molgenbench_generate.py](run_molgenbench_generate.py): 200 samples for each of 600 MolGenBench references.

Automatically loads data from [molgenbench/](/data/conformers/molgenbench/). With the default `--model mosesaq`, charged references have their ESP neutralized because MOSES-aq was trained on neutral molecules. With `--model max`, we do *not* neutralize the ESP and we condition on the reference's formal charge.

```bash
# Ligand-based: Sh+E+Ph
python examples/experiments/run_molgenbench_generate.py \
  --mode conditional --output-dir out/molgenbench_conditional

# Structure-based: Sh+E+IPh
python examples/experiments/run_molgenbench_generate.py \
  --mode pharm-priority --output-dir out/molgenbench_pharm_priority

# Structure-based: Sh+E+IPh+IA
python examples/experiments/run_molgenbench_generate.py \
  --mode pharm-priority-scaffold --output-dir out/molgenbench_pharm_priority_scaffold

# Structure-based: Sh+E+Ph+IA
python examples/experiments/run_molgenbench_generate.py \
  --mode scaffold --output-dir out/molgenbench_scaffold

# ShEPhERD-2 Max (any mode)
python examples/experiments/run_molgenbench_generate.py \
  --model max --mode conditional --output-dir out/molgenbench_conditional_max
```

### Interaction conditioned composition
[run_moses_composition_evals.py](run_moses_composition_evals.py): compose pairs of MOSES-aq conditions and evaluate against both references.

While this constructs the pairs on-the-fly with a fixed seed, we may also provide the exact pairs from the Zenodo in `shepherd2-moses/input_data/interaction_conditioned_composition/moses_test_scaffold_molblock_charges_pairs_n100_seed42.pkl` that can be directly supplied to `--test-path`. Note that `--composition-mode conditional` is used here because we do not include an unconditional component.

```bash
# AND
python examples/experiments/run_moses_composition_evals.py \
  --composition-mode conditional \
  --weights-conditions 0.5 0.5 \
  --output-dir out/moses_composition

# AND NOT
python examples/experiments/run_moses_composition_evals.py \
  --composition-mode conditional \
  --weights-conditions 0.5 -0.5 \
  --output-dir out/moses_composition
```

### ZINC20 benchmark (net-charge conditioning)
[run_zinc20_benchmark.py](run_zinc20_benchmark.py): full conditional generation (no scaffold or pharmacophore-prioritization modes) over `data/conformers/zinc20/zinc20_test_molblock_charges.pkl` with ShEPhERD-2 Max. Each reference's formal charge is passed both to `model.generate(charge=...)` and to shepherd-score as `expected_charge` (requires shepherd-score 1.4.1 or newer); `--no-charge-conditioning` turns both off. The combined results gain `ref_charge`, `charge_post_opt` and `charge_match`, and the charge/protomer evaluation below runs afterwards (default `--protomer-methods molscrub dimorphite_corrected`) unless `--skip-protomer-evals` is given.

```bash
python examples/experiments/run_zinc20_benchmark.py --output-dir out/zinc20_conditional
# writes combined_results.pkl, combined_results_stats.json,
# protomer_rowwise.pkl and protomer_summary.json
```

### Charge and protomer evaluation
[protomer_evals/](protomer_evals/): post-hoc check on `generate.py --evaluate` output. For each relaxed sample, it records whether the formal charge matches the reference (`charge_match`) and whether the sample appears among its own enumerated pH 7.4 protomers under each method (`charge_and_tautomer_<method>` requires both). Methods: `molscrub`, `dimorphite`, `dimorphite_corrected` ([dimorphite_correction.py](protomer_evals/dimorphite_correction.py), ported from [protonate_utils](https://github.com/PatWalters/protonate_utils)), and `chemaxon` (licensed). The Dimorphite methods need `uv pip install dimorphite-dl`.

```bash
python generate.py --model max --molblock-charges refs.pkl --charge -1 --evaluate --output-dir out/charge_m1
python examples/experiments/protomer_evals/run_protomer_evals.py --output-dir out/charge_m1 \
  --methods molscrub dimorphite_corrected
# writes out/charge_m1/protomer_rowwise.pkl and protomer_summary.json
```

### REOS and out-of-distribution rings
[reos_ood_evals/](reos_ood_evals/) checks relaxed molecules for REOS alerts and ring systems absent from ChEMBL. Install `useful_rdkit_utils` and run the standalone evaluator on existing `generate.py --evaluate` output.

```bash
python examples/experiments/reos_ood_evals/run_reos_ood_evals.py --output-dir out/charge_m1
# writes out/charge_m1/reos_ood_rowwise.pkl and reos_ood_summary.json
```

### Inference timing
[run_timing_benchmark.py](run_timing_benchmark.py): time conditional generation on one MOSES-aq test reference (default index 27: N_x1=50, N_x4=8), replicated across a batch-size ladder (24 ... 2048). Only the `generate` call is timed: each batch size gets one warmup call and the median of three timed repeats, and the ladder stops at the first out-of-memory size. It runs on any device (`--device cuda|mps|cpu`, chosen automatically by default). Compare runs by mol/s at each run's best batch size, which is printed at the end and stored under `best` in the JSON.

```bash
python examples/experiments/run_timing_benchmark.py --out out/timing/mosesaq_base.json
python examples/experiments/run_timing_benchmark.py --fast --out out/timing/mosesaq_fast.json
python examples/experiments/run_timing_benchmark.py --model max --fast --out out/timing/max_fast.json
```


## Docking optimization

- [run_ga_docking_exploration.py](run_ga_docking_exploration.py): merge fragments while optimizing docking score and ligand efficiency.
- [run_ga_docking_exploitation.py](run_ga_docking_exploitation.py): optimize docking score from seed molecules.

### Bioisosteric fragment merging

For the case study, you will need to download the `shepherd2-moses-input_data.zip`. The relevant files are in `shepherd2-moses/input_data/bioisosteric_fragment_merging/`. In particular, the PDBQT for PDB docking is `8cnx_rec.pdbqt`, and the fragments are `fragments/*.mol`. Note that the fragments subfolder is also in this repo: [fragments/](/data/conformers/fragment_merging/fragments/).

```bash
# Exploration strategy to merge fragments
python examples/experiments/run_ga_docking_exploration.py \
  --frag-dir data/conformers/fragment_merging/fragments \
  --receptor-pdbqt path/to/8cnx_rec.pdbqt \
  --center -6.87 -5.28 -3.86 \
  --output ga_frag_merge_exploration_results.pkl

# Stage 2: single-objective refinement from exploration results
python examples/experiments/run_ga_docking_exploitation.py \
  --input-mols ga_frag_merge_exploration_results.pkl \
  --input-format past_ga \
  --receptor-pdbqt path/to/8cnx_rec.pdbqt \
  --center -6.87 -5.28 -3.86 \
  --output ga_frag_merge_exploitation_results.pkl
```



## Utilities

- [molgenbench/convert_shepherd_outputs_to_molgenbench.py](molgenbench/convert_shepherd_outputs_to_molgenbench.py): convert generated SDFs to MolGenBench's Hit-to-Lead layout. Requires a downloaded MolGenBench dataset from [Zenodo](https://zenodo.org/records/18183463).
- [mannwhitney_stats.py](mannwhitney_stats.py): pairwise two-sided Mann-Whitney U tests with Holm-adjusted p-values and Cliff's delta. Settings used for the tables:
  - ShEPhERD vs ShEPhERD-2: `by=["block", "setting"]`, `holm_by="block"`.
  - Pharmacophore arms: all 6 pairs of the 4 arms, `by="Metric"` (Holm within each feature set), on samples with graph similarity ≤ 0.3.
  - Scaffold validity and strain: `group_col="arm"`, `by=` the scaffold definition, explicit `pairs` (Baseline vs inpainting, Baseline vs conditioning, conditioning vs inpainting).

  `combine_runs` turns per-run `combined_results.pkl` files into the long table it takes.
- [molgenbench/run_molgenbench_generate_wrapper.py](molgenbench/run_molgenbench_generate_wrapper.py) and [moses_aq/run_moses_benchmark_wrapper.py](moses_aq/run_moses_benchmark_wrapper.py): examples using [generate.py](/generate.py); only for demonstrations.

