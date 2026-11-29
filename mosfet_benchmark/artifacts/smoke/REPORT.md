# IHP SG13G2 NMOS-HV modeling benchmark

**One-epoch implementation smoke test**

The neural run matrix has 76 entries. 76 succeeded, 0 failed and 0 are pending. Physical evaluations have 8 successful entries.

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
- Float64, AdamW, batch size 256, LR 0.001 and weight decay 0.00001. This stage caps training at 1 epochs. The full protocol uses 50-epoch early stopping, 15-epoch scheduler patience, 0.5 LR factor, 0.000001 minimum LR and gradient norm clipping at 1. Epoch curves show active successful runs at each epoch, with ±1 sample SD when available. The accompanying CSV includes per-epoch contributor counts.
- TaylorHyperNN uses the existing Horner polynomial and exponential corrections. Degree d has d + 1 polynomial slots for each of five inputs and one output. Additive adds a·exp(bx) and multiplicative scales by exp(λx), with generated coefficients and unrestricted exponential arguments. The predictor uses 1,995 trainable parameters and the hypernetwork width search targets the repository's 500-parameter allocation. Hypernetwork widths vary by degree and correction. Predictor initializations match across all Taylor variants, and corresponding hypernetwork draws are shared where shapes overlap. The multiplicative slope was active in smoke gradient checks, so each multiplicative run uses its own checkpoint.
- KAN uses official pykan 0.2.8, numeric cubic splines on a fixed three-interval grid and no symbolic branch. The KAN and classical predictors use the same optimizer and validation protocol. [pykan](https://github.com/KindXiaoming/pykan)
- DNN + GAN uses a separate three-hidden-layer ReLU predictor sized to the parameter budget. Its conditional GAN trains only on measured training rows for 1 epochs in this stage, then adds one generated ID for a seeded 50% subset of training bias/geometry inputs. The GAN uses a BCE adversarial loss with a paired L1 generator term. The generator and discriminator are training-only components and are counted and timed separately from the inference predictor. Evaluation targets are all measured. The DNN + GAN epoch training curve includes the generated labels. Comparisons with the classical ReLU include the effects of predictor depth and augmentation.
- Square law uses cutoff, the linear and saturation regions, body-effect threshold and channel-length modulation. Five bounded coefficients are fit by least squares using measured training rows only. The physical baselines are exempt from parameter matching.
- Neural inference is timed with float64 inputs in identical 256-row batches, after 12 warm-up passes, using 32 synchronized repetitions. CPU timing forwards use the same reserved logical CPU. The square-law NumPy forward is timed separately from fitting. The ngspice wall time includes process startup, netlist parsing, solve and output.

Official PSP 103.6 uses cornerMOShv.lib with mos_tt, 27 °C, and the measured W/L, bias, junction geometry and finger count. ngspice returned 49,392 unique operating-point currents for 49,599 measurements. The card's published W/L/VDS bounds cover 28,624 measurement rows, or 57.7%. The same card was evaluated across the full measured domain. [IHP card](https://github.com/IHP-GmbH/IHP-Open-PDK/blob/e73adb4045731ddec21634146d536380057f6a26/ihp-sg13g2/libs.tech/ngspice/models/cornerMOShv.lib) [IHP model compilation](https://ihp-open-pdk-docs.readthedocs.io/en/latest/install/installation.html)

PSP 256-point end-to-end simulation batches took 2.32e+03 ms on average. See the seven-point current verification and simulator logs in the physical artifacts.

## Benchmark tables

Entries are mean ± sample SD across successful runs. A single available run is shown without a dispersion estimate. N/A denotes an unavailable or inapplicable metric. MSE and normalized loss use distinct units. Held-out geometry RMSE is the geometry test result. The geometry extrapolation column uses only outside-hull devices.

### In-domain

| Model | Degree | Parameters | Train Loss | Test Loss | RMSE (A) | MAE (A) | MSE (A²) | Generalization Gap | Extrapolation RMSE (A) | Inference Time (ms/256) | OK / Failed / Pending / Unavailable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical NN (ReLU) | N/A | 2499 | 0.01753 | 0.01831 | 0.0005817 | 0.0003208 | 3.384e-07 | 0.0007799 | N/A | 0.1762 | 1 / 0 / 0 / 0 |
| Classical NN (Tanh) | N/A | 2499 | 0.02673 | 0.02862 | 0.0007273 | 0.0004374 | 5.289e-07 | 0.001885 | N/A | 0.9716 | 1 / 0 / 0 / 0 |
| KAN | N/A | 2496 | 0.03557 | 0.03984 | 0.0008581 | 0.000462 | 7.364e-07 | 0.00427 | N/A | 27.21 | 1 / 0 / 0 / 0 |
| DNN + GAN | N/A | 2500 | 0.04579 | 0.04678 | 0.0009298 | 0.0008113 | 8.645e-07 | 0.0009895 | N/A | 0.1176 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 2 | 2494 | 0.01484 | 0.01503 | 0.0005271 | 0.0003059 | 2.778e-07 | 0.0001878 | N/A | 0.8528 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 2 | 2495 | 0.01515 | 0.01544 | 0.0005343 | 0.0003099 | 2.854e-07 | 0.0002923 | N/A | 0.6894 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 2 | 2496 | 0.0132 | 0.01328 | 0.0004955 | 0.0002962 | 2.455e-07 | 8.987e-05 | N/A | 0.6634 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 6 | 2494 | 0.009443 | 0.009595 | 0.0004211 | 0.0002348 | 1.773e-07 | 0.0001514 | N/A | 0.8744 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 6 | 2495 | 0.01104 | 0.01125 | 0.0004561 | 0.0002678 | 2.08e-07 | 0.0002142 | N/A | 1.076 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 6 | 2496 | 0.01145 | 0.01148 | 0.0004606 | 0.000249 | 2.122e-07 | 3.249e-05 | N/A | 1.549 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 10 | 2495 | 0.008216 | 0.008304 | 0.0003918 | 0.0002186 | 1.535e-07 | 8.761e-05 | N/A | 2.368 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 10 | 2495 | 0.0107 | 0.0109 | 0.0004488 | 0.0002633 | 2.014e-07 | 0.0001955 | N/A | 1.994 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 10 | 2497 | 0.01003 | 0.01066 | 0.0004439 | 0.0002482 | 1.97e-07 | 0.0006259 | N/A | 4.361 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 14 | 2493 | 0.009776 | 0.01005 | 0.0004309 | 0.0002276 | 1.857e-07 | 0.0002704 | N/A | 2.276 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 14 | 2495 | 0.009259 | 0.009422 | 0.0004173 | 0.0002204 | 1.741e-07 | 0.0001631 | N/A | 3.035 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 14 | 2496 | 0.01226 | 0.01317 | 0.0004934 | 0.0002682 | 2.434e-07 | 0.0009149 | N/A | 2.84 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 18 | 2497 | 0.01364 | 0.01456 | 0.0005188 | 0.000291 | 2.691e-07 | 0.000917 | N/A | 9.534 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 18 | 2495 | 0.008619 | 0.008858 | 0.0004046 | 0.0002053 | 1.637e-07 | 0.0002387 | N/A | 4.044 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 18 | 2495 | 0.009303 | 0.009596 | 0.0004211 | 0.0002345 | 1.774e-07 | 0.0002936 | N/A | 5.529 | 1 / 0 / 0 / 0 |
| Square law | N/A | N/A | 0.001792 | 0.001982 | 0.0001914 | 7.111e-05 | 3.662e-08 | 0.00019 | N/A | 0.0216 | 1 / 0 / 0 / 0 |
| PSP 103.6 | N/A | N/A | 0.001421 | 0.001431 | 0.0001627 | 5.597e-05 | 2.646e-08 | 1.043e-05 | N/A | N/A | 1 / 0 / 0 / 0 |

### VGS holdout

| Model | Degree | Parameters | Train Loss | Test Loss | RMSE (A) | MAE (A) | MSE (A²) | Generalization Gap | Extrapolation RMSE (A) | Inference Time (ms/256) | OK / Failed / Pending / Unavailable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical NN (ReLU) | N/A | 2499 | 0.02108 | 0.02214 | 0.0003517 | 0.0002004 | 1.237e-07 | 0.001056 | 0.001299 | 0.4554 | 1 / 0 / 0 / 0 |
| Classical NN (Tanh) | N/A | 2499 | 0.02413 | 0.02588 | 0.0003803 | 0.0002061 | 1.446e-07 | 0.00175 | 0.001388 | 1.652 | 1 / 0 / 0 / 0 |
| KAN | N/A | 2496 | 0.03075 | 0.03303 | 0.0004296 | 0.00019 | 1.846e-07 | 0.002283 | 0.00162 | 47.78 | 1 / 0 / 0 / 0 |
| DNN + GAN | N/A | 2500 | 0.07029 | 0.07151 | 0.0006321 | 0.0005798 | 3.996e-07 | 0.001219 | 0.001442 | 3.043 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 2 | 2494 | 0.01851 | 0.02003 | 0.0003346 | 0.0001654 | 1.119e-07 | 0.001529 | 0.00134 | 6.506 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 2 | 2495 | 0.01873 | 0.02022 | 0.0003361 | 0.0001679 | 1.13e-07 | 0.001496 | 0.001317 | 13.56 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 2 | 2496 | 0.01684 | 0.01824 | 0.0003192 | 0.0001624 | 1.019e-07 | 0.001399 | 0.001333 | 15.54 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 6 | 2494 | 0.01581 | 0.01718 | 0.0003098 | 0.0001614 | 9.599e-08 | 0.001373 | 0.002099 | 13.07 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 6 | 2495 | 0.01707 | 0.01851 | 0.0003216 | 0.0001699 | 1.034e-07 | 0.001447 | 0.002129 | 12.75 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 6 | 2496 | 0.01594 | 0.01732 | 0.000311 | 0.0001576 | 9.675e-08 | 0.001379 | 0.001893 | 8.419 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 10 | 2495 | 0.01403 | 0.01526 | 0.000292 | 0.0001485 | 8.525e-08 | 0.001223 | 0.002863 | 11.02 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 10 | 2495 | 0.01453 | 0.01588 | 0.0002978 | 0.0001412 | 8.871e-08 | 0.00135 | 0.002969 | 19.88 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 10 | 2497 | 0.01739 | 0.01866 | 0.0003229 | 0.0001837 | 1.042e-07 | 0.001263 | 0.003149 | 8.865 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 14 | 2493 | 0.01516 | 0.01653 | 0.0003039 | 0.0001541 | 9.238e-08 | 0.001369 | 0.003268 | 6.78 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 14 | 2495 | 0.01414 | 0.01547 | 0.000294 | 0.0001348 | 8.646e-08 | 0.001335 | 0.00314 | 2.999 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 14 | 2496 | 0.01643 | 0.01784 | 0.0003157 | 0.0001628 | 9.967e-08 | 0.001406 | 0.003367 | 4.444 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 18 | 2497 | 0.01741 | 0.01876 | 0.0003238 | 0.0001672 | 1.048e-07 | 0.001348 | 0.003463 | 3.044 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 18 | 2495 | 0.01529 | 0.01667 | 0.0003052 | 0.0001619 | 9.313e-08 | 0.001375 | 0.002969 | 4.221 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 18 | 2495 | 0.01859 | 0.02021 | 0.0003361 | 0.0001758 | 1.129e-07 | 0.001618 | 0.003412 | 4.383 | 1 / 0 / 0 / 0 |
| Square law | N/A | N/A | 0.00215 | 0.002101 | 0.0001084 | 3.557e-05 | 1.174e-08 | -4.881e-05 | 0.0006441 | 0.03571 | 1 / 0 / 0 / 0 |
| PSP 103.6 | N/A | N/A | 0.003351 | 0.00354 | 0.0001406 | 4.008e-05 | 1.978e-08 | 0.0001888 | 0.0002039 | N/A | 1 / 0 / 0 / 0 |

### VDS holdout

| Model | Degree | Parameters | Train Loss | Test Loss | RMSE (A) | MAE (A) | MSE (A²) | Generalization Gap | Extrapolation RMSE (A) | Inference Time (ms/256) | OK / Failed / Pending / Unavailable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical NN (ReLU) | N/A | 2499 | 0.01973 | 0.01947 | 0.0005819 | 0.0003534 | 3.386e-07 | -0.0002599 | 0.0009371 | 1.713 | 1 / 0 / 0 / 0 |
| Classical NN (Tanh) | N/A | 2499 | 0.0282 | 0.02742 | 0.0006905 | 0.0003408 | 4.768e-07 | -0.0007788 | 0.001033 | 1.871 | 1 / 0 / 0 / 0 |
| KAN | N/A | 2496 | 0.03544 | 0.0341 | 0.0007701 | 0.0003948 | 5.93e-07 | -0.00134 | 0.001179 | 134.9 | 1 / 0 / 0 / 0 |
| DNN + GAN | N/A | 2500 | 0.06608 | 0.06597 | 0.001071 | 0.0009737 | 1.147e-06 | -0.0001089 | 0.001099 | 0.8266 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 2 | 2494 | 0.01823 | 0.01755 | 0.0005524 | 0.0002736 | 3.051e-07 | -0.0006864 | 0.0008332 | 2.362 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 2 | 2495 | 0.01826 | 0.01757 | 0.0005527 | 0.0002696 | 3.055e-07 | -0.0006892 | 0.000839 | 2.042 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 2 | 2496 | 0.01614 | 0.01558 | 0.0005205 | 0.0002765 | 2.709e-07 | -0.0005566 | 0.0007706 | 3.501 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 6 | 2494 | 0.01524 | 0.01468 | 0.0005053 | 0.0002602 | 2.553e-07 | -0.0005555 | 0.0007185 | 4.034 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 6 | 2495 | 0.01797 | 0.01729 | 0.0005483 | 0.0002866 | 3.006e-07 | -0.0006838 | 0.000777 | 1.604 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 6 | 2496 | 0.01632 | 0.01569 | 0.0005224 | 0.0002632 | 2.729e-07 | -0.0006297 | 0.000758 | 1.529 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 10 | 2495 | 0.01371 | 0.01317 | 0.0004786 | 0.0002603 | 2.29e-07 | -0.0005336 | 0.0007561 | 2.81 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 10 | 2495 | 0.01367 | 0.0132 | 0.0004791 | 0.0002366 | 2.296e-07 | -0.0004716 | 0.0006936 | 2.795 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 10 | 2497 | 0.01531 | 0.01478 | 0.0005069 | 0.0002661 | 2.57e-07 | -0.0005336 | 0.001228 | 5.407 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 14 | 2493 | 0.0146 | 0.01406 | 0.0004944 | 0.0002342 | 2.444e-07 | -0.0005404 | 0.001104 | 2.689 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 14 | 2495 | 0.01293 | 0.01251 | 0.0004663 | 0.0002072 | 2.175e-07 | -0.000428 | 0.0009117 | 2.894 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 14 | 2496 | 0.01737 | 0.01678 | 0.0005401 | 0.0002822 | 2.918e-07 | -0.0005881 | 0.001373 | 1.413 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 18 | 2497 | 0.01878 | 0.01802 | 0.0005597 | 0.0002902 | 3.133e-07 | -0.0007674 | 0.001507 | 1.673 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 18 | 2495 | 0.01366 | 0.01307 | 0.0004767 | 0.0002341 | 2.272e-07 | -0.0005977 | 0.001406 | 4.82 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 18 | 2495 | 0.02018 | 0.01937 | 0.0005804 | 0.0002888 | 3.369e-07 | -0.0008084 | 0.001443 | 3.579 | 1 / 0 / 0 / 0 |
| Square law | N/A | N/A | 0.001341 | 0.001419 | 0.0001571 | 5.746e-05 | 2.468e-08 | 7.825e-05 | 0.0002655 | 0.09533 | 1 / 0 / 0 / 0 |
| PSP 103.6 | N/A | N/A | 0.00122 | 0.001287 | 0.0001496 | 4.916e-05 | 2.238e-08 | 6.686e-05 | 0.0001955 | N/A | 1 / 0 / 0 / 0 |

### Unseen geometry

| Model | Degree | Parameters | Train Loss | Test Loss | RMSE (A) | MAE (A) | MSE (A²) | Generalization Gap | Extrapolation RMSE (A) | Inference Time (ms/256) | OK / Failed / Pending / Unavailable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical NN (ReLU) | N/A | 2499 | 0.01923 | 0.02338 | 0.0006574 | 0.0003551 | 4.321e-07 | 0.004153 | 0.000145 | 0.1782 | 1 / 0 / 0 / 0 |
| Classical NN (Tanh) | N/A | 2499 | 0.02987 | 0.01382 | 0.0005053 | 0.0003442 | 2.554e-07 | -0.01606 | 0.0002299 | 3.721 | 1 / 0 / 0 / 0 |
| KAN | N/A | 2496 | 0.04361 | 0.01657 | 0.0005534 | 0.0004391 | 3.063e-07 | -0.02703 | 0.0003635 | 48.75 | 1 / 0 / 0 / 0 |
| DNN + GAN | N/A | 2500 | 0.04497 | 0.04589 | 0.000921 | 0.0008438 | 8.482e-07 | 0.0009206 | 0.0006663 | 2.971 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 2 | 2494 | 0.01554 | 0.0124 | 0.0004786 | 0.0002635 | 2.291e-07 | -0.003145 | 0.0001814 | 9.13 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 2 | 2495 | 0.01597 | 0.01224 | 0.0004756 | 0.0002627 | 2.262e-07 | -0.003734 | 0.0001963 | 11.47 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 2 | 2496 | 0.01336 | 0.01159 | 0.0004628 | 0.000253 | 2.142e-07 | -0.00177 | 0.0001708 | 8.172 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 6 | 2494 | 0.009685 | 0.005402 | 0.000316 | 0.0001696 | 9.984e-08 | -0.004283 | 0.0001551 | 8.995 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 6 | 2495 | 0.01042 | 0.005559 | 0.0003205 | 0.0001752 | 1.027e-07 | -0.004865 | 0.0001477 | 18.91 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 6 | 2496 | 0.0114 | 0.005933 | 0.0003311 | 0.0001457 | 1.097e-07 | -0.005462 | 0.0001342 | 13.19 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 10 | 2495 | 0.008035 | 0.004866 | 0.0002999 | 0.0001693 | 8.993e-08 | -0.00317 | 0.0001441 | 7.789 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 10 | 2495 | 0.01063 | 0.004732 | 0.0002957 | 0.0001645 | 8.745e-08 | -0.005902 | 0.0001673 | 14.42 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 10 | 2497 | 0.01179 | 0.006068 | 0.0003349 | 0.0002072 | 1.121e-07 | -0.005723 | 0.0002259 | 5.275 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 14 | 2493 | 0.01039 | 0.006149 | 0.0003371 | 0.0001733 | 1.136e-07 | -0.004242 | 0.0001713 | 5.813 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 14 | 2495 | 0.009479 | 0.004236 | 0.0002798 | 0.0001489 | 7.829e-08 | -0.005243 | 0.0001778 | 5.121 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 14 | 2496 | 0.01337 | 0.006219 | 0.000339 | 0.0002073 | 1.149e-07 | -0.007154 | 0.000281 | 4.192 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Original | 18 | 2497 | 0.01333 | 0.005901 | 0.0003303 | 0.00019 | 1.091e-07 | -0.007428 | 0.0002354 | 3.019 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Additive exp | 18 | 2495 | 0.00828 | 0.003416 | 0.0002513 | 0.0001202 | 6.314e-08 | -0.004863 | 0.000165 | 3.336 | 1 / 0 / 0 / 0 |
| TaylorHyperNN Multiplicative exp | 18 | 2495 | 0.006989 | 0.002702 | 0.0002235 | 0.0001112 | 4.994e-08 | -0.004287 | 0.0001379 | 2.675 | 1 / 0 / 0 / 0 |
| Square law | N/A | N/A | 0.001964 | 0.0002496 | 6.792e-05 | 2.893e-05 | 4.614e-09 | -0.001714 | 1.563e-05 | 0.1271 | 1 / 0 / 0 / 0 |
| PSP 103.6 | N/A | N/A | 0.001942 | 5.499e-05 | 3.188e-05 | 1.213e-05 | 1.016e-09 | -0.001887 | 6.135e-05 | N/A | 1 / 0 / 0 / 0 |

## Statistical interpretation

The aggregate CSV and JSON include mean, sample SD, median, minimum, maximum, IQR and a two-sided t interval for the mean across available seeds. These intervals describe repeated split and training variability. Paired, two-sided Wilcoxon signed-rank tests compare seed-matched RMSE with ReLU and with Tanh. Holm adjustment is applied within each reference × experimental set × test partition family. The effect is signed rank-biserial correlation and the difference is model minus reference, so negative values favor the model. The paired tables retain the seed list and count for each comparison. Successful-run summaries may differ in coverage when a model fails.

## Research questions

The six research questions remain open while the full seed matrix is pending. The tables in an incomplete stage describe completed trials and checkpoint behavior.

## Artifacts

- [Protocol and environment](config.json) · [Parameter counts](parameters.csv) · [Run outcomes](runs.csv)
- [Per-partition metrics](metrics.csv) · [Full summary statistics](aggregated.csv) · [Paired tests](paired_wilcoxon.csv) · [Correction contrasts](correction_contrasts.csv)
- [Per-epoch training histories](histories.csv) · [Extrapolation distance bins](distance_metrics.csv) · [Held-out geometry metrics](geometry_metrics.csv)
- [Data metadata](../processed/metadata.json) · [Geometry counts](../processed/geometries.csv) · [Raw file manifest](../raw/manifest.json) · [PSP verification](../physical/verification.csv)
- [Per-epoch active seed counts](epoch_summary.csv)
- [Infrastructure interruptions](infrastructure_interruptions.csv)
