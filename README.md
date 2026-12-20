# *ShEPhERD-2*

[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.09.10.750648-b31b1b.svg)](https://www.biorxiv.org/content/10.64898/2026.09.10.750648v2)
[![Website](https://img.shields.io/badge/Website-ShEPhERD--2-blue.svg)](https://kentoabeywardane.github.io/shepherd2.html)

This repository contains the code for [*ShEPhERD-2*](https://doi.org/10.64898/2026.09.10.750648), a 3D molecular generative model that operates on an interaction profile composed of shape, electrostatics, and pharmacophores.

*ShEPhERD-2* samples diverse molecular structures conditioned on specified interaction profiles, and introduces precise control through pharmacophore prioritization, substructure constraints, and composition of multiple interaction profiles. These features enable bioisosteric fragment merging, dual-target design, selectivity engineering, and modality hopping.

![shepherd2](./docs/images/shepherd2_summary.png)

<sup>**ShEPhERD**: **S**hape, **E**lectrostatics, and **Ph**armacophores **E**xplicit **R**epresentation **D**iffusion</sup>


## Table of Contents
1. [Installation](#installation)
2. [Quick start](#quick-start)
   - [CLI](#cli)
   - [Python](#python)
3. [Training and inference data](#training-and-inference-data)
4. [Training](#training)
5. [Inference](#inference)
6. [Evaluations](#evaluations)


## Installation

We suggest using a conda environment as shown below, or using `uv sync --extra cu[version]` and using a GFN2-xTB on your `PATH` built from source.

```bash
git clone https://github.com/coleygroup/shepherd2.git
cd shepherd2

conda create -n shepherd2 python==3.11 conda-forge::xtb
conda activate shepherd2
# GPU: replace <version> with 118, 124, 126, 128, or 130
uv pip install -e .[cu<version>]
```

For development and testing, we used PyTorch 2.6 with CUDA 12.4. Selecting CUDA > 12.4 pulls the x86_64-specific PyTorch wheels; on aarch64, install PyTorch and the PyTorch Geometric packages from ARM-compatible wheels instead.

xTB is required and is not pip-installable. If you run into issues with the conda-installed version, try installing it from [source](https://xtb-docs.readthedocs.io/en/latest/setup.html) and putting `xtb` on your `PATH`.


## Quick start

Here, we demonstrate the most straightforward application of interaction-conditioned generation with ShEPhERD-2. Full tutorials can be found in [examples/tutorials](examples/tutorials/).

Two model variants are supported: *ShEPhERD-2* and *ShEPhERD-2 Max* which vary by training distribution and elemental coverage. *ShEPhERD-2* was trained on the 1.6M neutral molecules from MOSES while *ShEPhERD-2 Max* was trained on 101.2M protomers from ZINC20 and supports charge conditioning. For details please reference the [model cards](docs/model_cards.md).

Public weights are hosted on [Hugging Face](https://huggingface.co/kabeywar/shepherd2) and are downloaded automatically on first use.

### CLI

```bash
# Recommended: from supplied 3D structures
python generate.py --sdf refs.sdf --output-dir outputs/refs

# Alternatively, from SMILES
python generate.py --smiles "Cc1cnc(N[CH]c2ccc(C)c(F)c2)s1" --output-dir outputs/test
```

See [Inference](#inference) for input formats, output files, and the most important options.

### Python

```python
from shepherd import load_model
from shepherd.interaction_profile import extract_interaction_profile
from shepherd.extract import mol_charges_from_samples
from shepherd_score.conformer_generation import embed_conformer_from_smiles

model = load_model() # Load model

# Interaction-conditioned generation from a reference molecule (shape + ESP + pharmacophores)
# RDKit Mol with a 3D conformer and explicit H
ref_mol = embed_conformer_from_smiles('Cc1cnc(N[CH]c2ccc(C)c(F)c2)s1', random_seed=0)
ref_profile = extract_interaction_profile(ref_mol)
samples = model.generate(
    batch_size=24,
    N_x1=ref_profile.n_atoms,
    N_x4=ref_profile.n_pharms,
    condition=ref_profile,
)
```
Note that the first model call will take a minute or two to compile. We offer accelerators at inference for CUDA GPUs (sm_80+) which can be loaded with the model: `load_model(fast_inference=True)`.

For multi-GPU inference, call `model.generate_distributed(...)` or `model.generate_composition_distributed(...)` inside an `if __name__ == "__main__":` block. The total batch is divided across the selected GPUs, and the guard prevents workers from launching more workers.

Convert the samples to RDKit `Mol` objects. By default, we relax all samples with xTB after inferring the charge from the original molecular graph.

```python
results = mol_charges_from_samples(samples, num_workers=20) # list of (mol, charges)
valid_mols = [mol for mol, charges in results if mol is not None]

# Or directly extract an interaction profile from a generated sample
profile = samples[0].to_interaction_profile()
```

> **Coordinate frame:** `extract_interaction_profile` centers the reference at the origin by default (`center=True`). Keep `center=True` for generation — ShEPhERD-2 generates in a zero-centered frame (COM is subtracted during standard conditional denoising), so uncentered profiles far from the origin degrade sample quality. To return generated molecules to `ref_mol`'s original frame (e.g. a crystal or docked pose), add `ref_profile.com_before_centering` back to the coordinates (the CLI `generate.py` does this automatically for 3D inputs).

## Training and inference data
`data/conformers/` contains the relevant 3D structures, scaffold indices, and pharmacophore prioritization masks used for model evaluation and case studies. Generally, 3D molecular structures are stored as pickle files containing a list of tuples of (molblock, partial charges).

The training datasets (MOSES-aq for *ShEPhERD-2* and ZINC20 for *ShEPhERD-2 Max*) formatted as `.h5` files can be accessed on [Zenodo](https://doi.org/10.5281/zenodo.22675705). The code used to generate the ZINC20 dataset for *ShEPhERD-2 Max* is available at [coleygroup/zinc20](https://github.com/coleygroup/zinc20).

## Training

`training/train.py` is our main training script. It can be run from the command line by specifying a parameter file and a seed. Training parameters are in `training/parameters/base.yaml`; adjust the batch size and `num_gpus` accordingly. Set `data_dir` in the parameter file, or provide it on the command line:

```bash
python -u training/train.py base.yaml 0 --data-dir /path/to/hdf5-files
```

Surfaces are generated on the fly by default. To speed up training, precompute them with `training/generate_surfaces.py` and set `dataset.surface_cache_dir` to the output directory. Each cache file must match its source by index (`molblock_charges_NNN.h5` → `surfaces_NNN.h5`).

Checkpoints are saved under `jobs/<output_dir>`, as configured by `training.output_dir`. If `last.ckpt` already exists there, the script creates a timestamped backup (`last.backup-<timestamp>.ckpt`) and automatically resumes training from `last.ckpt`. Remove or rename `last.ckpt` to start a fresh run.

## Inference

We provide a simple CLI for interaction-conditioned generation. See our [examples](examples/) for more detailed workflows and the scripts used in our experiments.

Generate molecules conditioned on a reference's shape, electrostatics (ESP), and pharmacophores. Choose one input: `--sdf` (preferred), `--molblock-charges` (a pickle of `(molblock, partial charges)` pairs, as under `data/conformers/`), `--smiles`, or `--smiles-file` (one SMILES per line) and supply `--output-dir`. SMILES are embedded and xTB-relaxed; SDF poses are preserved by default and optionally relaxed. Valid molecules are saved to `<output-dir>/results/reference_NNN/molecules.sdf`.

Key options (see `python generate.py --help` for all options):

| Option | Description |
|---|---|
| **Model** | |
| `--model` | `mosesaq` or `max` (default `mosesaq`) |
| `--fast` | Recommended for sm_80+ GPUs: 8×–9× faster generation and 1.6×–9.9× less GPU memory at the same batch size. See [GPU recommendations](docs/gpu_recommendations.md). |
| **Conditioning** | |
| `--charge` | Target net charge for Max. Defaults to the reference formal charge when available, otherwise zero. |
| `--condition all\|shape\|esp\|pharm` | Repeat to combine; default `all`. |
| `--scaffold-atoms JSON` | Atom indices to fix during generation (`--sdf` or `--molblock-charges` only). |
| `--pharm-mode MODE` | `pharm-full`: fix all; `pharm-priority`: fix selected, inpaint rest; `pharm-priority-only`: fix selected and drop rest. |
| `--pharm-atoms JSON`, `--pharm-masks JSON` | Specifies priority pharmacophores (`--sdf` or `--molblock-charges` only; required for `pharm-priority`). |
| `--condition-com origin\|auto` | Frame the condition is generated in. `origin` (default, recommended) uses the reference molecule's frame; `auto` centers generation on the scaffold/pharmacophore condition. |
| **Sampling** | |
| `--indices N [N ...]` | Input positions to run (default all). Output is laid out by input position, so several shards can share one `--output-dir`. |
| `--n-samples N` | Samples per reference (default 20). |
| `--batch-size N` | Samples per model call (default `min(50, n_samples)`). |
| `--add-atoms N`, `--add-pharms N` | Diffuse extra atom/pharmacophores relative to the reference (default 0). |
| `--add-atoms-range MIN MAX`, `--add-pharms-range MIN MAX` | Uniformly sample added atoms/pharmacophores per molecule from inclusive `[MIN, MAX]` (accepts negatives). |
| **Relaxation and evaluation** | |
| `--relax-references` | xTB-relax 3D references; charges are recomputed from the relaxed pose, discarding any supplied by `--molblock-charges`. |
| `--neutralize-esp` | Neutralize conditioning ESP. |
| `--sample-xtb relax\|charges\|none` | xTB spent on each generated sample: `relax` (default) geometry-optimizes, `charges` keeps only single-point charges, `none` converts geometries only. Ignored with `--evaluate`. |
| `--evaluate` | Run shepherd-score evaluation suite. |
| `--num-workers N` | xTB worker processes (default automatic). |
| `--parallel-over reference\|sample` | Spend `--num-workers` on whole references in parallel (default) or on the samples of one reference at a time. |
| **Run settings** | |
| `--checkpoint PATH`, `--device cpu\|cuda` | Override downloaded checkpoint or automatic device choice. |
| `--seed N` | Embedding and sampling seed (default 1). |
| `--overwrite` | Regenerate existing results; otherwise resume. |

Atom-selection JSON uses zero-based atom indices based on the input record, including explicit hydrogens:
`[[1, 2, 3], [4, 5]]` in record order, or `{"0": [1, 2, 3]}` keyed by record index.
Pharmacophore/scaffold modes require `--sdf` or `--molblock-charges` input and pharmacophore conditioning.

### Choosing `batch_size`

`batch_size` should be tuned depending on the number of atoms in your system and your GPU. For 8×–9× faster CUDA generation with 1.6×–9.9× less GPU memory at the same batch size, use `--fast` (CLI) or `load_model(fast_inference=True)` (Python). This acceleration requires sm_80+ and is tuned for sm_89/sm_90 (see [tested hardware](docs/gpu_recommendations.md#tested-hardware-fast-inference)). See [GPU recommendations](docs/gpu_recommendations.md) for benchmarks and batch-size estimates for both *ShEPhERD-2* and *ShEPhERD-2 Max*, with and without `--fast`.


## Evaluations

For MOSES evaluations, we use [shepherd-score](https://github.com/coleygroup/shepherd-score) by passing `model.to_shepherd_score_inputs(samples, condition=profile)` into the `ConditionalEvalPipeline`. We also use [MolGenBench](https://github.com/Intelligent-Drug-Discovery-Lab/MolGenBench/) for benchmarking against other models.

`examples/experiments/` also contains scripts that we used to run the experiments in our preprint. Some of the scripts (`examples/experiments/run_*.py`) take a few additional command-line arguments, which are detailed in those corresponding scripts by argparse commands.

## License

This project is licensed under the MIT License

## Citation

If you use or adapt *ShEPhERD-2* or [shepherd-score](https://github.com/coleygroup/shepherd-score) in your work, please cite us:

```bibtex
@article{Abeywardane2026shepherd2,
  title = {Interaction Profiles as a Universal Language for Generative Molecular Design with {{ShEPhERD-2}}},
  author = {Abeywardane, Kento A and Walker, Kenji and Coley, Connor W},
  year = 2026,
  journal = {bioRxiv : the preprint server for biology},
  eprint = {https://www.biorxiv.org/content/early/2026/09/12/2026.09.10.750648.full.pdf},
  publisher = {Cold Spring Harbor Laboratory},
  doi = {10.64898/2026.09.10.750648},
  elocation-id = {2026.09.10.750648}
}

@inproceedings{adams2025shepherd,
title={Sh{EP}h{ERD}: Diffusing shape, electrostatics, and pharmacophores for bioisosteric drug design},
author={Keir Adams and Kento Abeywardane and Jenna Fromer and Connor W. Coley},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=KSLkFYHlYg}
}
```
