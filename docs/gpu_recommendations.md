# GPU recommendations

`batch_size` is the number of molecules denoised in one pass. It should be tuned for both the number of atoms in the system and the available GPU.

## Minimum wall time

These are the fastest measured batch sizes.

| card                | estimate        | druglike (`N_x1` ~ 50) bs (s/batch; mol/s) | large (`N_x1` ~ 80) bs (s/batch; mol/s) | extra large (`N_x1` ~ 120) bs (s/batch; mol/s) |
| ------------------- | --------------- | ------------------------------------------ | --------------------------------------- | ---------------------------------------------- |
| RTX 2080 Ti (11 GB) | `5,000 / N_x1`  | 96 [253; 0.38]                             | 48 [226; 0.21]                          | 48 [417; 0.12]                                 |
| RTX 4090 (24 GB)    | `12,000 / N_x1` | 192 [190; 1.01]                            | 192 [334; 0.57]                         | 96 [312; 0.31]                                 |
| L40S (45 GB)        | `15,000 / N_x1` | 384 [537; 0.72]                            | 192 [479; 0.40]                         | 96 [443; 0.22]                                 |
| H100 (80 GB)        | `24,000 / N_x1` | 384 [205; 1.87]                            | 384 [366; 1.05]                         | 192 [340; 0.56]                                |
| H200 (140 GB)       | `24,000 / N_x1` | 384 [191; 2.01]                            | 384 [341; 1.13]                         | 192 [316; 0.61]                                |

## Point of saturation

These are the smallest measured batch sizes within 7% of the best throughput.

| card                | estimate        | druglike (`N_x1` ~ 50) bs (s/batch; mol/s) | large (`N_x1` ~ 80) bs (s/batch; mol/s) | extra large (`N_x1` ~ 120) bs (s/batch; mol/s) |
| ------------------- | --------------- | ------------------------------------------ | --------------------------------------- | ---------------------------------------------- |
| RTX 2080 Ti (11 GB) | `2,000 / N_x1`  | 48 [130; 0.37]                             | 24 [117; 0.21]                          | 12 [111; 0.11]                                 |
| RTX 4090 (24 GB)    | `6,000 / N_x1`  | 96 [100; 0.96]                             | 96 [172; 0.56]                          | 48 [160; 0.30]                                 |
| L40S (45 GB)        | `3,000 / N_x1`  | 48 [70; 0.69]                              | 48 [124; 0.39]                          | 24 [114; 0.21]                                 |
| H100 (80 GB)        | `10,000 / N_x1` | 192 [108; 1.78]                            | 96 [98; 0.98]                           | 96 [174; 0.55]                                 |
| H200 (140 GB)       | `10,000 / N_x1` | 192 [100; 1.92]                            | 96 [89; 1.08]                           | 96 [159; 0.60]                                 |

Each entry reports the batch size followed by seconds per batch and molecules per second. Use a smaller batch when requesting fewer molecules or on OOM, and avoid operating near the GPU memory limit.

The RTX 2080 Ti used the same checkpoint, but does not support TF32, so its shared `fp32`/`matmul-precision=high` settings execute FP32 matmuls while the Ada and Hopper cards use TF32. Use these tables for per-card batch-size selection, not as a direct performance ranking between GPU models.
