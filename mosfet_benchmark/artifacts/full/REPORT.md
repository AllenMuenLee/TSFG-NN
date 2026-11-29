# IHP SG13G2 NMOS-HV modeling benchmark

**Full benchmark in progress**

The neural run matrix has 1,900 entries. 440 succeeded, 0 failed and 1,460 are pending. Physical evaluations have 200 successful entries.

## Measurements

The pinned IHP revision is e73adb4045731ddec21634146d536380057f6a26. The five DC sweep types supply **49,599 measurements** and **27 distinct W/L geometries** across 135 source files. The parser found 0 invalid records and 0 exact duplicates within a sweep. The 207 shared operating-point groups include independent sweep observations, which remain grouped during splitting. [IHP measurement source](https://github.com/IHP-GmbH/IHP-Open-PDK/tree/e73adb4045731ddec21634146d536380057f6a26/ihp-sg13g2/libs.doc/meas/MOS)

The MDM files label the sweep family 300 K and specify 27 °C in the temperature field. The NMOS-HV devices use one finger and one parallel device. VGS, VDS and VBS are the gate, drain and bulk voltages relative to source. ID is positive into the drain in forward conduction. The low-current signed readings were retained. Dimensions and junction areas/perimeters come from the per-file device metadata. [IHP verification project](https://gitlab.com/dmt-development/ihp_sg13g2_compact_models)

| Variable | Minimum | Maximum |
|---|---:|---:|
| vgs_v | -0.5 V | 3.6 V |
| vds_v | 0 V | 3.6 V |
| vbs_v | -3.6 V | 0 V |
| w_m | 1.5e-07 m | 1e-05 m |
| l_m | 3e-07 m | 1e-05 m |
| id_a | -5.4e-13 A | 0.0085982 A |

The median drain current was 1.113e-05 A. There were 949 negative and 536 zero readings. See the current distribution and the row and geometry counts in the processed metadata.

Bafarassat, Yazici and Tokgöz report 78,972 records across 27 geometries and an 80/20 split, with 11.16% DNN MAPE and 9.84% DNN + GAN MAPE. The different record counts and evaluation protocols limit those numbers to literature context. [2025 IEEE paper](https://ieeexplore.ieee.org/abstract/document/11092163)

## Protocol

- Every trial uses the same seed-specific partition as the other models. The in-domain and voltage experiments shuffle unique operating-point groups, with rounded 70/15/15 group counts. The voltage experiments reserve the top ceil(0.2 × levels) distinct voltages before splitting and verify that all reserved voltages exceed the training maximum.
- The geometry experiment partitions entire W/L groups and classifies test devices with a convex hull fitted to training W/L coordinates. The held-out geometry gap compares all held-out devices to training. The geometry extrapolation gap compares the outside-hull subset to the inside-hull subset when both are present.
- Training minima and ranges define the affine maps to [−1, 1] for features and target. Extrapolation inputs retain values outside these bounds. The epoch-selected checkpoint minimizes validation normalized MSE. The final training losses use measured training rows, including for DNN + GAN.
- MSE, RMSE and MAE are computed in physical units after inversion. Both MAPE and log RMSE use a common split-specific threshold equal to the first percentile of nonzero absolute training ID. They exclude measured currents below that threshold. Log RMSE uses log10 magnitude and floors prediction magnitudes at the threshold. Metrics include the threshold, exclusion fraction and sign disagreements.
- Float64, AdamW, batch size 256, LR 0.001 and weight decay 0.00001. This stage caps training at 500 epochs. The full protocol uses 50-epoch early stopping, 15-epoch scheduler patience, 0.5 LR factor, 0.000001 minimum LR and gradient norm clipping at 1. Epoch curves show active successful runs at each epoch, with ±1 sample SD when available. The accompanying CSV includes per-epoch contributor counts.
- TaylorHyperNN uses the existing Horner polynomial and exponential corrections. Degree d has d + 1 polynomial slots for each of five inputs and one output. Additive adds a·exp(bx) and multiplicative scales by exp(λx), with generated coefficients and unrestricted exponential arguments. The predictor uses 1,995 trainable parameters and the hypernetwork width search targets the repository's 500-parameter allocation. Hypernetwork widths vary by degree and correction. Predictor initializations match across all Taylor variants, and corresponding hypernetwork draws are shared where shapes overlap. The multiplicative slope was active in smoke gradient checks, so each multiplicative run uses its own checkpoint.
- KAN uses official pykan 0.2.8, numeric cubic splines on a fixed three-interval grid and no symbolic branch. The KAN and classical predictors use the same optimizer and validation protocol. [pykan](https://github.com/KindXiaoming/pykan)
- DNN + GAN uses a separate three-hidden-layer ReLU predictor sized to the parameter budget. Its conditional GAN trains only on measured training rows for 30 epochs in this stage, then adds one generated ID for a seeded 50% subset of training bias/geometry inputs. The GAN uses a BCE adversarial loss with a paired L1 generator term. The generator and discriminator are training-only components and are counted and timed separately from the inference predictor. Evaluation targets are all measured. The DNN + GAN epoch training curve includes the generated labels. Comparisons with the classical ReLU include the effects of predictor depth and augmentation.
- Square law uses cutoff, the linear and saturation regions, body-effect threshold and channel-length modulation. Five bounded coefficients are fit by least squares using measured training rows only. The physical baselines are exempt from parameter matching.
- Neural inference is timed with float64 inputs in identical 256-row batches, after 12 warm-up passes, using 32 synchronized repetitions. CPU timing forwards use the same reserved logical CPU. The square-law NumPy forward is timed separately from fitting. The ngspice wall time includes process startup, netlist parsing, solve and output.

Official PSP 103.6 uses cornerMOShv.lib with mos_tt, 27 °C, and the measured W/L, bias, junction geometry and finger count. ngspice returned 49,392 unique operating-point currents for 49,599 measurements. The card's published W/L/VDS bounds cover 28,624 measurement rows, or 57.7%. The same card was evaluated across the full measured domain. [IHP card](https://github.com/IHP-GmbH/IHP-Open-PDK/blob/e73adb4045731ddec21634146d536380057f6a26/ihp-sg13g2/libs.tech/ngspice/models/cornerMOShv.lib) [IHP model compilation](https://ihp-open-pdk-docs.readthedocs.io/en/latest/install/installation.html)

PSP 256-point end-to-end simulation batches took 2.32e+03 ms on average. See the seven-point current verification and simulator logs in the physical artifacts.

## Benchmark tables

Entries are mean ± sample SD across successful runs. A single available run is shown without a dispersion estimate. N/A denotes an unavailable or inapplicable metric. MSE and normalized loss use distinct units. Held-out geometry RMSE is the geometry test result. The geometry extrapolation column uses only outside-hull devices.

### In-domain

| Model | Degree | Parameters | Train Loss | Test Loss | RMSE (A) | MAE (A) | MSE (A²) | Generalization Gap | Extrapolation RMSE (A) | Inference Time (ms/256) | OK / Failed / Pending / Unavailable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical NN (ReLU) | N/A | 2499 | 5.294e-05 ± 2.39e-05 | 6.09e-05 ± 2.81e-05 | 3.287e-05 ± 7.15e-06 | 1.901e-05 ± 3.11e-06 | 1.123e-09 ± 5.22e-10 | 7.959e-06 ± 5.06e-06 | N/A | 0.1826 ± 0.035 | 6 / 0 / 19 / 0 |
| Classical NN (Tanh) | N/A | 2499 | 0.00184 ± 8.38e-05 | 0.001971 ± 0.000115 | 0.0001904 ± 5.85e-06 | 8.323e-05 ± 2.47e-06 | 3.63e-08 ± 2.23e-09 | 0.0001316 ± 6.75e-05 | N/A | 0.6443 ± 0.182 | 6 / 0 / 19 / 0 |
| KAN | N/A | 2496 | 1.385e-05 ± 1.03e-06 | 1.434e-05 ± 1.36e-06 | 1.623e-05 ± 7.56e-07 | 8.621e-06 ± 6.19e-07 | 2.64e-10 ± 2.46e-11 | 4.951e-07 ± 9.6e-07 | N/A | 9.671 ± 2.15 | 6 / 0 / 19 / 0 |
| DNN + GAN | N/A | 2500 | 0.0006892 ± 1.97e-05 | 0.0007366 ± 6.57e-05 | 0.0001164 ± 5.35e-06 | 4.816e-05 ± 2.04e-06 | 1.356e-08 ± 1.26e-09 | 4.738e-05 ± 6.21e-05 | N/A | 0.2391 ± 0.147 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 2 | 2494 | 3.023e-05 ± 1.24e-05 | 3.176e-05 ± 1.31e-05 | 2.373e-05 ± 5.17e-06 | 1.35e-05 ± 2.93e-06 | 5.853e-10 ± 2.43e-10 | 1.535e-06 ± 2.31e-06 | N/A | 0.6398 ± 0.0592 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 2 | 2495 | 1.801e-05 ± 6.4e-06 | 1.883e-05 ± 5.9e-06 | 1.843e-05 ± 3e-06 | 1.085e-05 ± 1.72e-06 | 3.473e-10 ± 1.1e-10 | 8.192e-07 ± 9.06e-07 | N/A | 0.7041 ± 0.17 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 2 | 2496 | 1.317e-05 ± 5.61e-06 | 1.367e-05 ± 5.35e-06 | 1.564e-05 ± 3.01e-06 | 8.635e-06 ± 1.5e-06 | 2.52e-10 ± 9.96e-11 | 4.989e-07 ± 1.37e-06 | N/A | 1.018 ± 0.374 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 6 | 2494 | 1.057e-05 ± 2.7e-06 | 1.12e-05 ± 2.68e-06 | 1.427e-05 ± 1.58e-06 | 7.821e-06 ± 1.14e-06 | 2.058e-10 ± 4.71e-11 | 6.267e-07 ± 1.01e-06 | N/A | 0.7517 ± 0.123 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 6 | 2495 | 1.256e-05 ± 2.51e-06 | 1.359e-05 ± 3.05e-06 | 1.573e-05 ± 1.82e-06 | 8.64e-06 ± 1.19e-06 | 2.503e-10 ± 5.62e-11 | 1.038e-06 ± 1.62e-06 | N/A | 0.8317 ± 0.108 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 6 | 2496 | 8.601e-06 ± 1.81e-06 | 8.91e-06 ± 2.11e-06 | 1.274e-05 ± 1.51e-06 | 7.183e-06 ± 9.06e-07 | 1.641e-10 ± 3.95e-11 | 3.093e-07 ± 5.91e-07 | N/A | 1.075 ± 0.293 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 10 | 2495 | 6.744e-06 ± 1.98e-06 | 7.248e-06 ± 2.07e-06 | 1.146e-05 ± 1.62e-06 | 6.371e-06 ± 9.27e-07 | 1.334e-10 ± 3.83e-11 | 5.043e-07 ± 6.7e-07 | N/A | 0.8302 ± 0.158 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 10 | 2495 | 7.281e-06 ± 1.26e-06 | 7.777e-06 ± 1.42e-06 | 1.193e-05 ± 1.12e-06 | 6.557e-06 ± 5.79e-07 | 1.433e-10 ± 2.67e-11 | 4.965e-07 ± 1.05e-06 | N/A | 1.014 ± 0.185 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 10 | 2497 | 7.763e-06 ± 1.38e-06 | 8.348e-06 ± 1.93e-06 | 1.233e-05 ± 1.47e-06 | 6.704e-06 ± 7.9e-07 | 1.538e-10 ± 3.61e-11 | 5.846e-07 ± 8.56e-07 | N/A | 0.9799 ± 0.245 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 14 | 2493 | 8.351e-06 ± 3.15e-06 | 9.048e-06 ± 4.05e-06 | 1.266e-05 ± 2.82e-06 | 6.723e-06 ± 1.12e-06 | 1.669e-10 ± 7.53e-11 | 6.967e-07 ± 1.11e-06 | N/A | 1.02 ± 0.398 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 14 | 2495 | 6.657e-06 ± 2.28e-06 | 7.109e-06 ± 2.12e-06 | 1.135e-05 ± 1.66e-06 | 6.362e-06 ± 7.87e-07 | 1.31e-10 ± 3.95e-11 | 4.521e-07 ± 7.43e-07 | N/A | 1.029 ± 0.242 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 14 | 2496 | 6.614e-06 ± 1e-06 | 7.096e-06 ± 1.37e-06 | 1.138e-05 ± 1.13e-06 | 6.268e-06 ± 6.43e-07 | 1.307e-10 ± 2.53e-11 | 4.823e-07 ± 6.39e-07 | N/A | 0.9883 ± 0.216 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 18 | 2497 | 7.635e-06 ± 1.63e-06 | 8.365e-06 ± 1.87e-06 | 1.234e-05 ± 1.49e-06 | 6.581e-06 ± 7.22e-07 | 1.541e-10 ± 3.5e-11 | 7.302e-07 ± 8.9e-07 | N/A | 1.262 ± 0.338 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 18 | 2495 | 7.539e-06 ± 1.95e-06 | 8.033e-06 ± 2.28e-06 | 1.208e-05 ± 1.62e-06 | 6.474e-06 ± 6.8e-07 | 1.48e-10 ± 4.25e-11 | 4.94e-07 ± 7.46e-07 | N/A | 1.318 ± 0.703 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 18 | 2495 | 6.499e-06 ± 9.9e-07 | 6.921e-06 ± 1.42e-06 | 1.124e-05 ± 1.14e-06 | 6.034e-06 ± 3.16e-07 | 1.275e-10 ± 2.64e-11 | 4.216e-07 ± 6.4e-07 | N/A | 1.117 ± 0.199 | 6 / 0 / 19 / 0 |
| Square law | N/A | N/A | 0.001808 ± 2.23e-05 | 0.001833 ± 8.11e-05 | 0.0001837 ± 3.94e-06 | 6.937e-05 ± 1.48e-06 | 3.374e-08 ± 1.44e-09 | 2.462e-05 ± 9.35e-05 | N/A | 0.05461 ± 0.0633 | 25 / 0 / 0 / 0 |
| PSP 103.6 | N/A | N/A | 0.001427 ± 1.63e-05 | 0.001416 ± 7.05e-05 | 0.0001614 ± 3.99e-06 | 5.534e-05 ± 1.55e-06 | 2.608e-08 ± 1.29e-09 | -1.091e-05 ± 8.15e-05 | N/A | N/A | 25 / 0 / 0 / 0 |

### VGS holdout

| Model | Degree | Parameters | Train Loss | Test Loss | RMSE (A) | MAE (A) | MSE (A²) | Generalization Gap | Extrapolation RMSE (A) | Inference Time (ms/256) | OK / Failed / Pending / Unavailable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical NN (ReLU) | N/A | 2499 | 0.00019 ± 3.84e-05 | 0.0002249 ± 4.59e-05 | 3.528e-05 ± 3.79e-06 | 1.771e-05 ± 1.66e-06 | 1.256e-09 ± 2.56e-10 | 3.483e-05 ± 1.61e-05 | 0.0004036 ± 7.47e-05 | 0.2747 ± 0.232 | 6 / 0 / 19 / 0 |
| Classical NN (Tanh) | N/A | 2499 | 0.004126 ± 0.00017 | 0.004351 ± 0.000581 | 0.0001556 ± 1.02e-05 | 5.861e-05 ± 3.56e-06 | 2.431e-08 ± 3.24e-09 | 0.0002255 ± 0.00046 | 0.0005324 ± 1.6e-05 | 0.6426 ± 0.205 | 6 / 0 / 19 / 0 |
| KAN | N/A | 2496 | 3.673e-05 ± 5.1e-06 | 3.861e-05 ± 6.19e-06 | 1.465e-05 ± 1.17e-06 | 7.325e-06 ± 4.59e-07 | 2.157e-10 ± 3.46e-11 | 1.874e-06 ± 4.88e-06 | 0.0005932 ± 0.000126 | 10.83 ± 3.3 | 6 / 0 / 19 / 0 |
| DNN + GAN | N/A | 2500 | 0.001039 ± 8.24e-05 | 0.001068 ± 0.000115 | 7.714e-05 ± 4.16e-06 | 2.914e-05 ± 2.95e-06 | 5.965e-09 ± 6.42e-10 | 2.899e-05 ± 8.47e-05 | 0.0007712 ± 0.000156 | 0.1503 ± 0.0438 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 2 | 2494 | 0.0001367 ± 2.2e-05 | 0.000146 ± 2.75e-05 | 2.846e-05 ± 2.73e-06 | 1.324e-05 ± 1.15e-06 | 8.159e-10 ± 1.54e-10 | 9.351e-06 ± 9.02e-06 | 0.0004764 ± 0.000237 | 0.6423 ± 0.156 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 2 | 2495 | 8.646e-05 ± 6.67e-05 | 9.233e-05 ± 7.26e-05 | 2.113e-05 ± 9.12e-06 | 1.013e-05 ± 3.6e-06 | 5.159e-10 ± 4.06e-10 | 5.875e-06 ± 7.87e-06 | 0.000483 ± 0.000126 | 0.9704 ± 0.452 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 2 | 2496 | 7.647e-05 ± 5.85e-05 | 7.811e-05 ± 6.05e-05 | 1.932e-05 ± 8.7e-06 | 9.045e-06 ± 3.21e-06 | 4.365e-10 ± 3.38e-10 | 1.645e-06 ± 1.12e-05 | 0.0005893 ± 0.000167 | 0.7676 ± 0.221 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 6 | 2494 | 0.0001039 ± 3.47e-05 | 0.0001088 ± 3.99e-05 | 2.43e-05 ± 4.58e-06 | 1.141e-05 ± 1.82e-06 | 6.079e-10 ± 2.23e-10 | 4.888e-06 ± 9.08e-06 | 0.001556 ± 0.000443 | 0.7617 ± 0.127 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 6 | 2495 | 0.000134 ± 6.15e-05 | 0.0001362 ± 6.17e-05 | 2.675e-05 ± 7.37e-06 | 1.2e-05 ± 2.83e-06 | 7.61e-10 ± 3.45e-10 | 2.184e-06 ± 1.12e-05 | 0.001138 ± 0.000421 | 0.9104 ± 0.242 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 6 | 2496 | 0.0001103 ± 4.52e-05 | 0.0001171 ± 4.69e-05 | 2.515e-05 ± 5.09e-06 | 1.13e-05 ± 1.84e-06 | 6.541e-10 ± 2.62e-10 | 6.764e-06 ± 9.61e-06 | 0.001936 ± 0.00121 | 1.19 ± 0.428 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 10 | 2495 | 2.653e-05 ± 3.14e-05 | 2.641e-05 ± 3.05e-05 | 1.106e-05 ± 5.5e-06 | 5.651e-06 ± 2.68e-06 | 1.476e-10 ± 1.7e-10 | -1.233e-07 ± 1.2e-06 | 0.002204 ± 0.000802 | 1.018 ± 0.506 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 10 | 2495 | 3.221e-05 ± 2.54e-05 | 3.538e-05 ± 2.9e-05 | 1.316e-05 ± 5.42e-06 | 6.396e-06 ± 2.14e-06 | 1.977e-10 ± 1.62e-10 | 3.176e-06 ± 6.41e-06 | 0.02177 ± 0.0495 | 1.041 ± 0.321 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 10 | 2497 | 3.752e-05 ± 5.56e-05 | 3.851e-05 ± 5.71e-05 | 1.257e-05 ± 8.29e-06 | 6.176e-06 ± 3.63e-06 | 2.152e-10 ± 3.19e-10 | 9.927e-07 ± 1.58e-06 | 0.002044 ± 0.000363 | 1.252 ± 0.451 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 14 | 2493 | 1.297e-05 ± 7.57e-06 | 1.375e-05 ± 8.57e-06 | 8.497e-06 ± 2.36e-06 | 4.282e-06 ± 1.16e-06 | 7.685e-11 ± 4.79e-11 | 7.808e-07 ± 1.04e-06 | 0.01152 ± 0.0168 | 0.9933 ± 0.16 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 14 | 2495 | 1.144e-05 ± 3.83e-06 | 1.208e-05 ± 4.39e-06 | 8.115e-06 ± 1.4e-06 | 4.11e-06 ± 6.24e-07 | 6.749e-11 ± 2.45e-11 | 6.361e-07 ± 6.76e-07 | 0.0023 ± 0.000747 | 0.9298 ± 0.229 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 14 | 2496 | 2.465e-05 ± 2.4e-05 | 2.531e-05 ± 2.41e-05 | 1.111e-05 ± 4.65e-06 | 5.664e-06 ± 2.24e-06 | 1.414e-10 ± 1.34e-10 | 6.656e-07 ± 3.32e-07 | 0.006497 ± 0.00999 | 1.167 ± 0.464 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 18 | 2497 | 1.465e-05 ± 3.64e-06 | 1.556e-05 ± 3.78e-06 | 9.263e-06 ± 1.16e-06 | 4.614e-06 ± 4.65e-07 | 8.693e-11 ± 2.11e-11 | 9.038e-07 ± 1.02e-06 | 0.002108 ± 0.000762 | 0.9022 ± 0.178 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 18 | 2495 | 1.322e-05 ± 5.31e-06 | 1.38e-05 ± 5.82e-06 | 8.628e-06 ± 1.78e-06 | 4.269e-06 ± 7.82e-07 | 7.708e-11 ± 3.25e-11 | 5.765e-07 ± 5.94e-07 | 0.002229 ± 0.00072 | 1.147 ± 0.265 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 18 | 2495 | 1.282e-05 ± 2.26e-06 | 1.367e-05 ± 2.63e-06 | 8.705e-06 ± 8.7e-07 | 4.399e-06 ± 4.17e-07 | 7.641e-11 ± 1.47e-11 | 8.503e-07 ± 4.09e-07 | 0.01247 ± 0.0241 | 1.654 ± 0.948 | 6 / 0 / 19 / 0 |
| Square law | N/A | N/A | 0.002206 ± 7.99e-05 | 0.002163 ± 0.000183 | 0.0001089 ± 4.02e-06 | 3.576e-05 ± 1.25e-06 | 1.186e-08 ± 8.71e-10 | -4.359e-05 ± 0.000191 | 0.0006479 ± 7.15e-06 | 0.06485 ± 0.0721 | 25 / 0 / 0 / 0 |
| PSP 103.6 | N/A | N/A | 0.003489 ± 0.000119 | 0.003439 ± 0.000319 | 0.0001372 ± 5.54e-06 | 4.024e-05 ± 1.72e-06 | 1.887e-08 ± 1.53e-09 | -5.011e-05 ± 0.000319 | 0.0002039 ± 0 | N/A | 25 / 0 / 0 / 0 |

### VDS holdout

| Model | Degree | Parameters | Train Loss | Test Loss | RMSE (A) | MAE (A) | MSE (A²) | Generalization Gap | Extrapolation RMSE (A) | Inference Time (ms/256) | OK / Failed / Pending / Unavailable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical NN (ReLU) | N/A | 2499 | 7.192e-05 ± 1.42e-05 | 7.949e-05 ± 1.62e-05 | 3.7e-05 ± 3.73e-06 | 2.121e-05 ± 1.91e-06 | 1.381e-09 ± 2.83e-10 | 7.571e-06 ± 4.57e-06 | 0.0002658 ± 3.01e-05 | 0.1409 ± 0.0249 | 6 / 0 / 19 / 0 |
| Classical NN (Tanh) | N/A | 2499 | 0.001816 ± 8.23e-05 | 0.001759 ± 0.000148 | 0.0001746 ± 7.24e-06 | 7.732e-05 ± 1.83e-06 | 3.054e-08 ± 2.5e-09 | -5.765e-05 ± 7.9e-05 | 0.0003688 ± 1.22e-05 | 0.5726 ± 0.0826 | 6 / 0 / 19 / 0 |
| KAN | N/A | 2496 | 1.44e-05 ± 2.23e-06 | 1.561e-05 ± 2.45e-06 | 1.642e-05 ± 1.33e-06 | 8.488e-06 ± 8.46e-07 | 2.711e-10 ± 4.33e-11 | 1.212e-06 ± 9.88e-07 | 9.202e-05 ± 2.46e-05 | 8.878 ± 2.2 | 5 / 0 / 20 / 0 |
| DNN + GAN | N/A | 2500 | 0.0007933 ± 8.87e-05 | 0.0007976 ± 9.02e-05 | 0.0001175 ± 6.65e-06 | 4.714e-05 ± 3.07e-06 | 1.385e-08 ± 1.57e-09 | 4.224e-06 ± 4.77e-05 | 0.0002986 ± 2.01e-05 | 0.148 ± 0.0318 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 2 | 2494 | 3.573e-05 ± 1.24e-05 | 3.744e-05 ± 1.36e-05 | 2.502e-05 ± 5.35e-06 | 1.44e-05 ± 2.84e-06 | 6.5e-10 ± 2.36e-10 | 1.709e-06 ± 1.33e-06 | 0.0001219 ± 4.66e-05 | 0.6848 ± 0.126 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 2 | 2495 | 1.586e-05 ± 3.56e-06 | 1.667e-05 ± 3.58e-06 | 1.694e-05 ± 1.79e-06 | 9.698e-06 ± 8.26e-07 | 2.895e-10 ± 6.18e-11 | 8.082e-07 ± 8.67e-07 | 0.0001225 ± 9.25e-05 | 0.8774 ± 0.256 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 2 | 2496 | 1.391e-05 ± 5.08e-06 | 1.433e-05 ± 4.96e-06 | 1.56e-05 ± 2.56e-06 | 8.715e-06 ± 1.24e-06 | 2.489e-10 ± 8.64e-11 | 4.256e-07 ± 9.59e-07 | 4.126e-05 ± 6.45e-06 | 0.7581 ± 0.107 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 6 | 2494 | 1.145e-05 ± 2.1e-06 | 1.163e-05 ± 1.71e-06 | 1.418e-05 ± 1.08e-06 | 7.701e-06 ± 4.93e-07 | 2.021e-10 ± 3.02e-11 | 1.874e-07 ± 9.47e-07 | 0.0001806 ± 0.000103 | 0.9484 ± 0.46 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 6 | 2495 | 1.257e-05 ± 1.73e-06 | 1.257e-05 ± 1.75e-06 | 1.474e-05 ± 9.94e-07 | 8.207e-06 ± 6.77e-07 | 2.182e-10 ± 2.97e-11 | -2.087e-09 ± 1.08e-06 | 0.0001309 ± 6.71e-05 | 0.965 ± 0.242 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 6 | 2496 | 1.228e-05 ± 2.16e-06 | 1.265e-05 ± 2.1e-06 | 1.478e-05 ± 1.2e-06 | 8.316e-06 ± 6.08e-07 | 2.196e-10 ± 3.61e-11 | 3.735e-07 ± 9.26e-07 | 0.0001078 ± 5.96e-05 | 1.073 ± 0.373 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 10 | 2495 | 7.094e-06 ± 1.56e-06 | 7.462e-06 ± 1.56e-06 | 1.133e-05 ± 1.21e-06 | 6.515e-06 ± 7.27e-07 | 1.296e-10 ± 2.7e-11 | 3.679e-07 ± 3.24e-07 | 0.00159 ± 0.000824 | 1.269 ± 0.616 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 10 | 2495 | 8.108e-06 ± 8.91e-07 | 8.261e-06 ± 6.6e-07 | 1.197e-05 ± 4.66e-07 | 6.802e-06 ± 4.53e-07 | 1.435e-10 ± 1.14e-11 | 1.531e-07 ± 3.78e-07 | 0.003557 ± 0.00415 | 1.269 ± 0.48 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 10 | 2497 | 9.323e-06 ± 1.7e-06 | 9.638e-06 ± 1.9e-06 | 1.288e-05 ± 1.28e-06 | 7.392e-06 ± 8.18e-07 | 1.673e-10 ± 3.27e-11 | 3.151e-07 ± 4.77e-07 | 0.0006355 ± 0.000699 | 0.9945 ± 0.244 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 14 | 2493 | 8.188e-06 ± 1.68e-06 | 8.725e-06 ± 2.37e-06 | 1.222e-05 ± 1.61e-06 | 6.618e-06 ± 4.86e-07 | 1.514e-10 ± 4.07e-11 | 5.369e-07 ± 7.64e-07 | 0.02063 ± 0.0246 | 1.333 ± 0.466 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 14 | 2495 | 7.255e-06 ± 1.34e-06 | 7.684e-06 ± 1.72e-06 | 1.149e-05 ± 1.26e-06 | 6.424e-06 ± 4.89e-07 | 1.334e-10 ± 2.96e-11 | 4.285e-07 ± 5.97e-07 | 0.01016 ± 0.0115 | 1.284 ± 0.392 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 14 | 2496 | 7.746e-06 ± 2.19e-06 | 8.306e-06 ± 2.84e-06 | 1.188e-05 ± 1.92e-06 | 6.595e-06 ± 1.14e-06 | 1.442e-10 ± 4.94e-11 | 5.598e-07 ± 7.22e-07 | 0.01514 ± 0.0353 | 1.136 ± 0.269 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 18 | 2497 | 9.264e-06 ± 2.35e-06 | 9.941e-06 ± 2.9e-06 | 1.302e-05 ± 1.94e-06 | 7.086e-06 ± 9.12e-07 | 1.726e-10 ± 5.04e-11 | 6.763e-07 ± 7.82e-07 | 0.09958 ± 0.138 | 0.9872 ± 0.22 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Additive exp | 18 | 2495 | 7.043e-06 ± 2.12e-06 | 7.507e-06 ± 2.53e-06 | 1.13e-05 ± 1.8e-06 | 5.995e-06 ± 7.23e-07 | 1.302e-10 ± 4.32e-11 | 4.648e-07 ± 4.69e-07 | 0.04961 ± 0.0736 | 1.48 ± 0.473 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Multiplicative exp | 18 | 2495 | 7.727e-06 ± 1.83e-06 | 8.175e-06 ± 1.98e-06 | 1.184e-05 ± 1.47e-06 | 6.578e-06 ± 7.12e-07 | 1.419e-10 ± 3.42e-11 | 4.481e-07 ± 3.82e-07 | 0.02858 ± 0.0462 | 2.093 ± 1.49 | 5 / 0 / 20 / 0 |
| Square law | N/A | N/A | 0.001356 ± 2.88e-05 | 0.001351 ± 8.59e-05 | 0.000153 ± 4.74e-06 | 5.503e-05 ± 1.45e-06 | 2.343e-08 ± 1.44e-09 | -5.444e-06 ± 0.000104 | 0.0002648 ± 2.36e-06 | 0.0585 ± 0.0564 | 25 / 0 / 0 / 0 |
| PSP 103.6 | N/A | N/A | 0.001227 ± 2.27e-05 | 0.001224 ± 7.19e-05 | 0.0001456 ± 4.17e-06 | 4.756e-05 ± 1.39e-06 | 2.122e-08 ± 1.22e-09 | -3.541e-06 ± 8.13e-05 | 0.0001955 ± 0 | N/A | 25 / 0 / 0 / 0 |

### Unseen geometry

| Model | Degree | Parameters | Train Loss | Test Loss | RMSE (A) | MAE (A) | MSE (A²) | Generalization Gap | Extrapolation RMSE (A) | Inference Time (ms/256) | OK / Failed / Pending / Unavailable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical NN (ReLU) | N/A | 2499 | 0.003941 ± 0.00401 | 0.01207 ± 0.0133 | 0.000365 ± 0.000253 | 0.0002086 ± 0.000134 | 1.865e-07 ± 1.95e-07 | 0.008126 ± 0.0127 | 0.0004795 ± 0.000549 | 0.2406 ± 0.086 | 6 / 0 / 19 / 0 |
| Classical NN (Tanh) | N/A | 2499 | 0.006605 ± 0.00251 | 0.01303 ± 0.0125 | 0.000398 ± 0.00022 | 0.0002469 ± 0.000133 | 1.989e-07 ± 1.79e-07 | 0.006423 ± 0.0143 | 0.0005038 ± 0.000514 | 1.077 ± 1.18 | 6 / 0 / 19 / 0 |
| KAN | N/A | 2496 | 0.0009579 ± 0.00195 | 0.008656 ± 0.0139 | 0.0002465 ± 0.000287 | 0.0001388 ± 0.000154 | 1.266e-07 ± 2.03e-07 | 0.007698 ± 0.0121 | 0.000393 ± 0.000556 | 8.328 ± 0.762 | 5 / 0 / 20 / 0 |
| DNN + GAN | N/A | 2500 | 0.001904 ± 0.00206 | 0.009848 ± 0.0166 | 0.00027 ± 0.000293 | 0.0001435 ± 0.000141 | 1.444e-07 ± 2.42e-07 | 0.007944 ± 0.0148 | 0.0004604 ± 0.00062 | 0.1571 ± 0.0304 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 2 | 2494 | 0.001389 ± 0.00223 | 0.008982 ± 0.0176 | 0.0002454 ± 0.000294 | 0.0001377 ± 0.000167 | 1.32e-07 ± 2.57e-07 | 0.007593 ± 0.0155 | 0.0004147 ± 0.000631 | 0.646 ± 0.111 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 2 | 2495 | 0.001135 ± 0.00232 | 0.008935 ± 0.0177 | 0.0002385 ± 0.000298 | 0.0001301 ± 0.000165 | 1.311e-07 ± 2.59e-07 | 0.007799 ± 0.0155 | 0.0004299 ± 0.000634 | 0.945 ± 0.475 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Multiplicative exp | 2 | 2496 | 0.000885 ± 0.00157 | 0.006306 ± 0.0123 | 0.0001909 ± 0.000259 | 0.0001067 ± 0.000142 | 9.232e-08 ± 1.79e-07 | 0.005421 ± 0.0108 | 0.0003795 ± 0.000544 | 0.7957 ± 0.188 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Original | 6 | 2494 | 0.0005897 ± 0.00101 | 0.004978 ± 0.00902 | 0.0001758 ± 0.000224 | 9.745e-05 ± 0.000119 | 7.281e-08 ± 1.32e-07 | 0.004388 ± 0.00808 | 0.0003404 ± 0.000471 | 0.839 ± 0.241 | 6 / 0 / 19 / 0 |
| TaylorHyperNN Additive exp | 6 | 2495 | 0.0003226 ± 0.000327 | 0.003461 ± 0.00435 | 0.0001695 ± 0.000165 | 9.202e-05 ± 9.04e-05 | 5.057e-08 ± 6.35e-08 | 0.003138 ± 0.00419 | 0.000249 ± 0.000298 | 1.274 ± 0.629 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Multiplicative exp | 6 | 2496 | 0.0002788 ± 0.000514 | 0.002172 ± 0.00258 | 0.0001494 ± 0.000113 | 7.487e-05 ± 5.62e-05 | 3.257e-08 ± 3.73e-08 | 0.001894 ± 0.00276 | 0.0001743 ± 0.000185 | 1.096 ± 0.497 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Original | 10 | 2495 | 0.0005535 ± 0.00112 | 0.005655 ± 0.00886 | 0.0001987 ± 0.000232 | 0.0001055 ± 0.000125 | 8.267e-08 ± 1.29e-07 | 0.005101 ± 0.00782 | 0.000314 ± 0.000445 | 0.8887 ± 0.232 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Additive exp | 10 | 2495 | 6.78e-05 ± 3.47e-05 | 0.002032 ± 0.00287 | 0.0001305 ± 0.000126 | 6.585e-05 ± 6.37e-05 | 2.981e-08 ± 4.17e-08 | 0.001964 ± 0.00285 | 0.0001899 ± 0.000209 | 1.2 ± 0.54 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Multiplicative exp | 10 | 2497 | 0.0006812 ± 0.00136 | 0.006209 ± 0.0107 | 0.0002085 ± 0.000244 | 0.0001061 ± 0.000126 | 9.097e-08 ± 1.56e-07 | 0.005528 ± 0.00936 | 0.0003436 ± 0.000497 | 0.9889 ± 0.186 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Original | 14 | 2493 | 5.411e-05 ± 4.46e-05 | 0.001613 ± 0.00211 | 0.0001179 ± 0.000111 | 5.837e-05 ± 5.58e-05 | 2.373e-08 ± 3.06e-08 | 0.001559 ± 0.0021 | 0.0001662 ± 0.000196 | 1.182 ± 0.502 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Additive exp | 14 | 2495 | 7.076e-05 ± 6.06e-05 | 0.001781 ± 0.00243 | 0.0001239 ± 0.000116 | 6.434e-05 ± 6.08e-05 | 2.618e-08 ± 3.54e-08 | 0.00171 ± 0.00242 | 0.0001711 ± 0.000186 | 1.168 ± 0.271 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Multiplicative exp | 14 | 2496 | 0.000467 ± 0.000925 | 0.004512 ± 0.00721 | 0.0001818 ± 0.000203 | 9.391e-05 ± 0.000109 | 6.618e-08 ± 1.05e-07 | 0.004045 ± 0.00634 | 0.0002856 ± 0.000411 | 0.9761 ± 0.196 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Original | 18 | 2497 | 6.641e-05 ± 4.16e-05 | 0.001593 ± 0.00177 | 0.0001264 ± 0.0001 | 5.967e-05 ± 5.04e-05 | 2.404e-08 ± 2.55e-08 | 0.001527 ± 0.00176 | 0.0001609 ± 0.000179 | 1.243 ± 0.5 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Additive exp | 18 | 2495 | 5.567e-05 ± 4.91e-05 | 0.001063 ± 0.00133 | 9.862e-05 ± 8.65e-05 | 5.001e-05 ± 4.44e-05 | 1.571e-08 ± 1.92e-08 | 0.001007 ± 0.0013 | 0.0001458 ± 0.000177 | 1.161 ± 0.355 | 5 / 0 / 20 / 0 |
| TaylorHyperNN Multiplicative exp | 18 | 2495 | 5.768e-05 ± 4.78e-05 | 0.001458 ± 0.00176 | 0.0001164 ± 0.0001 | 5.591e-05 ± 5.01e-05 | 2.161e-08 ± 2.55e-08 | 0.0014 ± 0.00175 | 0.0001656 ± 0.00019 | 2.302 ± 2.27 | 5 / 0 / 20 / 0 |
| Square law | N/A | N/A | 0.001851 ± 0.000454 | 0.002921 ± 0.00317 | 0.0001749 ± 0.000118 | 7.475e-05 ± 5.26e-05 | 4.407e-08 ± 4.41e-08 | 0.00107 ± 0.00351 | 0.0002107 ± 0.000269 | 0.06164 ± 0.072 | 25 / 0 / 0 / 0 |
| PSP 103.6 | N/A | N/A | 0.001435 ± 0.000506 | 0.002159 ± 0.00281 | 0.0001394 ± 0.000116 | 6.108e-05 ± 5.2e-05 | 3.239e-08 ± 4e-08 | 0.0007236 ± 0.00319 | 0.0002346 ± 0.000246 | N/A | 25 / 0 / 0 / 0 |

## Statistical interpretation

The aggregate CSV and JSON include mean, sample SD, median, minimum, maximum, IQR and a two-sided t interval for the mean across available seeds. These intervals describe repeated split and training variability. Paired, two-sided Wilcoxon signed-rank tests compare seed-matched RMSE with ReLU and with Tanh. Holm adjustment is applied within each reference × experimental set × test partition family. The effect is signed rank-biserial correlation and the difference is model minus reference, so negative values favor the model. The paired tables retain the seed list and count for each comparison. Successful-run summaries may differ in coverage when a model fails.

## Matched TaylorHyperNN comparisons

Each row averages RMSE over seeds with a result for every model in that test. Each Taylor degree uses its lowest-RMSE variant for that test. Positive Taylor advantages favor TaylorHyperNN.

| Test | Seeds | Best TaylorHyperNN | RMSE (µA) | Best other model | RMSE (µA) | Taylor advantage (µA) | Taylor advantage (%) |
|---|---:|---|---:|---|---:|---:|---:|
| In-domain test | 6 | TaylorHyperNN Multiplicative exp (d=18) | 11.24 | KAN | 16.23 | +4.99 | +30.8% |
| VGS in-domain test | 6 | TaylorHyperNN Additive exp (d=14) | 8.11 | KAN | 14.65 | +6.53 | +44.6% |
| VDS in-domain test | 5 | TaylorHyperNN Additive exp (d=18) | 11.30 | KAN | 16.42 | +5.12 | +31.2% |
| Unseen geometry | 5 | TaylorHyperNN Additive exp (d=18) | 98.62 | PSP 103.6 | 155.64 | +57.02 | +36.6% |
| VGS extrapolation | 6 | TaylorHyperNN Original (d=2) | 476.41 | PSP 103.6 | 203.88 | -272.53 | -133.7% |
| VDS extrapolation | 5 | TaylorHyperNN Multiplicative exp (d=2) | 42.43 | KAN | 92.02 | +49.59 | +53.9% |
| Outside training geometry hull | 4 | TaylorHyperNN Additive exp (d=18) | 145.81 | Square law | 239.99 | +94.18 | +39.2% |

### Best variant at each TaylorHyperNN degree

Cells show mean RMSE in µA. Bold marks the lowest TaylorHyperNN RMSE in each test.

| Test | Degree 2 | Degree 6 | Degree 10 | Degree 14 | Degree 18 |
|---|---:|---:|---:|---:|---:|
| In-domain test | 15.64 | 12.74 | 11.46 | 11.35 | **11.24** |
| VGS in-domain test | 19.32 | 24.30 | 11.06 | **8.11** | 8.63 |
| VDS in-domain test | 15.93 | 13.96 | 11.57 | 11.55 | **11.30** |
| Unseen geometry | 216.21 | 149.38 | 130.51 | 117.86 | **98.62** |
| VGS extrapolation | **476.41** | 1137.60 | 2044.33 | 2299.62 | 2108.37 |
| VDS extrapolation | **42.43** | 114.28 | 689.70 | 11778.46 | 28578.86 |
| Outside training geometry hull | 379.54 | 174.34 | 189.90 | 166.19 | **145.81** |

## Current prediction error percentages

Each signed percentage is 100 × (predicted current − measured current) / |measured current|. Negative values indicate underprediction. The percentages use matched prediction rows and exclude measured magnitudes below the split's training-only current threshold and all zero-current rows.

| Test | Seeds | Best Taylor by median absolute % | Median absolute % | Best other model | Median absolute % |
|---|---:|---|---:|---|---:|
| In-domain test | 6 | TaylorHyperNN Multiplicative exp (d=18) | 26.1% | KAN | 32.5% |
| VGS in-domain test | 6 | TaylorHyperNN Multiplicative exp (d=18) | 180% | PSP 103.6 | 81% |
| VDS in-domain test | 5 | TaylorHyperNN Additive exp (d=18) | 30% | PSP 103.6 | 34.3% |
| Unseen geometry | 5 | TaylorHyperNN Original (d=14) | 54.5% | PSP 103.6 | 32.9% |
| VGS extrapolation | 6 | TaylorHyperNN Additive exp (d=2) | 45.3% | PSP 103.6 | 5.7% |
| VDS extrapolation | 5 | TaylorHyperNN Multiplicative exp (d=2) | 37.5% | PSP 103.6 | 35% |
| Outside training geometry hull | 4 | TaylorHyperNN Additive exp (d=14) | 41.2% | Square law | 46.5% |

The percentage CSV shows median absolute percentage, MAPE, the 95th percentile of absolute percentage, signed percentage intervals and threshold exclusions for every matched model and measured-current band.

## Research questions

The six research questions remain open while the full seed matrix is pending. The tables in an incomplete stage describe completed trials and checkpoint behavior.

## Artifacts

- [Protocol and environment](config.json) · [Parameter counts](parameters.csv) · [Run outcomes](runs.csv)
- [Per-partition metrics](metrics.csv) · [Full summary statistics](aggregated.csv) · [Paired tests](paired_wilcoxon.csv) · [Correction contrasts](correction_contrasts.csv)
- [Per-epoch training histories](histories.csv) · [Extrapolation distance bins](distance_metrics.csv) · [Held-out geometry metrics](geometry_metrics.csv)
- [Data metadata](../processed/metadata.json) · [Geometry counts](../processed/geometries.csv) · [Raw file manifest](../raw/manifest.json) · [PSP verification](../physical/verification.csv)
- [Per-epoch active seed counts](epoch_summary.csv)
- [Matched TaylorHyperNN comparisons](matched_taylor_comparisons.csv) · [Matched polynomial degree sweep](matched_degree_sweep.csv)
- [Current error percentages by model and measured-current band](current_error_percentages.csv)
- [Infrastructure interruptions](infrastructure_interruptions.csv)
