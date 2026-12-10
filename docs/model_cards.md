# Model cards

Weights for both models are hosted on [kabeywar/shepherd2](https://huggingface.co/kabeywar/shepherd2) and are downloaded automatically on first use.

| Model name | **ShEPhERD-2** | **ShEPhERD-2 Max** |
|---|---|---|
| Training data | MOSES-aq | ZINC20 |
| Parameters | 6.3 M | 67.9 M |
| Elements | H, C, N, O, F, Cl, Br, S, **I, P, Si** | H, C, N, O, F, Cl, Br, S |
| Max spherical harmonic degree (`lmax`/`mmax`) | 1 / 1 | 2 / 2 |
| Node channels | 64 | 128 |
| Molecular-charge conditioning | no | yes |
| Config | `training/parameters/base.yaml` | `training/parameters/experiments/shepherd2-max-zinc20-charge.yaml` |

---

## Pharmacophores

Shared by both models:
- **Pharmacophore types**: `Acceptor`, `Donor`, `Aromatic`, `Hydrophobe`, `Halogen`, `Cation`, `Anion`, `ZnBinder`, plus `Dummy` and a virtual node (10 channels total).

## Conditioning features

| Feature | ShEPhERD-2 | ShEPhERD-2 Max |
|---|:--:|:--:|
| Shape / ESP / pharmacophore conditioning | ✅ | ✅ |
| Partial-scaffold conditioning (`--scaffold-atoms`) | ✅ | ✅ |
| Pharmacophore prioritization (`--pharm-mode`) | ✅ | ✅ |
| Interaction-profile composition | ✅ | ✅ |
| Target molecular net charge (`--charge`) | ❌ | ✅ |

---

## Architecture

Both models share the same topology but they differ in width, angular resolution, and AdaLN charge conditioning.

| | ShEPhERD-2 | ShEPhERD-2 Max |
|---|---:|---:|
| Total parameters | 6,311,229 | 67,908,614 |
| Trainable parameters | 6,293,483 | 67,877,751 |
| `lmax` / `mmax` | 1 / 1 | 2 / 2 |
| FFN grid resolution | 4 x 4 | 8 x 8 |


## Diffusion settings (EDM)

| | ShEPhERD-2 | ShEPhERD-2 Max |
|---|---:|---:|
| `sigma_data_pos` | 3.0 | 3.1345 |
| `sigma_data_esp` | 0.46 | 1.4949 |
| `sigma_data_atom_one_hot` | 0.3 | 0.3385 |
| `sigma_data_pharm_one_hot` | 0.27 | 0.3 |
| `sigma_data_bond` | 0.43 | 0.4 |
| `sigma_data_direction` | — | 0.4255 |
| `sigma_max` | 3.0 | 3.0 |
| `rho` | 7.0 | 7.0 |

The larger `sigma_data_esp` for Max reflects the wider electrostatic range of ZINC20 relative to MOSES-aq, which includes formally charged species.

## Size priors

`N_x1` (atoms, including explicit H) and `N_x4` (pharmacophores) are drawn from an empirical joint distribution when not supplied by a reference molecule.

| | ShEPhERD-2 | ShEPhERD-2 Max |
|---|---|---|
| Prior file | `data/conformers/distributions/atom_pharm_count.npz` (`moses_aq`) | `data/conformers/distributions/zinc20_atom_pharm_count.npz` |
| Atom count support | 11 – 61 | 8 – 87 |
| Pharmacophore count support | 3 – 19 | 2 – 25 |
| Molecules in histogram | 321,882 | 1,000,000 |

The histogram counts are the molecules sampled from the training set and may not exactly describe the limits.

## Throughput

Sampling cost is governed by the model, `N_x1`, and `batch_size`; see [GPU recommendations](gpu_recommendations.md) for measured batch sizes across cards for both *ShEPhERD-2* and *ShEPhERD-2 Max*.

For CUDA inference, enabling fast inference (`load_model(fast_inference=True)`) gives **8×–9×** higher peak throughput and substantially lower memory per sample (recommended starting point on H100: `batch_size ≈ 20,000 / N_x1`, or half that for lower per-batch latency). Without the fast path, *ShEPhERD-2 Max* uses ~3.4× more memory per sample and requires smaller batches.
