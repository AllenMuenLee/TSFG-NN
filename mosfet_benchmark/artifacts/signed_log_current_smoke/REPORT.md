# TaylorHyperNN signed-log pilot

Matched measured IHP NMOS-HV splits, seeds [0], degrees 2, 10 and 18, and up to 1 hybrid epochs. The reference uses the saved linear-MSE fits, which allowed up to 500 epochs. Both versions use the same current output and model architecture.

The hybrid uses MSE on standardized signed-log currents with a 1 nA reference and an equally weighted linear Huber term. Global signed-log statistics and the linear 99th-percentile scale come from training rows.

## Paper comparison

| Aspect | Wang et al. | This IHP pilot |
|---|---|---|
| Data and task | SKY130 at 77 K. NGSpice generates the neural surrogate labels. Measured curves guide BSIM4 extraction. | Measured IHP SG13G2 NMOS-HV at 27 °C. TaylorHyperNN predicts each current directly. |
| Network output | All output and transfer curves per parameter vector, using four 1,024-unit GELU hidden layers. | One current per operating point, with the existing parameter-matched TaylorHyperNN variants. |
| Loss | Signed-log MSE with pointwise scaling over the simulator bank, plus Huber with curve-specific current scales. | Same two loss terms with train-only global scales. A measured operating point has one current target. |
| Training schedule | AdamW, LR 0.001, weight decay 0.00001, batch 512, cosine decay, 200 epochs, patience 25. | Same initial LR and weight decay, batch 256 and the existing plateau schedule with patience 50. |
| Evaluation | Per-curve RMSE divided by mean absolute measured current on fitted devices. NGSpice generates the final currents. | Percent errors and RMSE on the existing held-out measured rows and devices. |

36 of 36 results recorded. 0 training failures and 0 runs with a numerical evaluation failure.

## Paired test and holdout results

| Experiment | Partition | Model | Seed | Median % error, old → hybrid | MAPE, old → hybrid | Log RMSE (decades), old → hybrid | RMSE (µA), old → hybrid | Hybrid status |
|---|---|---|---:|---:|---:|---:|---:|---|
| domain | test | TaylorHyperNN Additive exp (d=10) | 0 | 28.2 → 1.65e+03 | 9e+08 → 1.06e+10 | 3.09 → 3.85 | 10.6 → 971 | ok |
| domain | test | TaylorHyperNN Additive exp (d=18) | 0 | 29.4 → 739 | 8.21e+08 → 4.12e+09 | 3.04 → 3.58 | 11.1 → 993 | ok |
| domain | test | TaylorHyperNN Additive exp (d=2) | 0 | 48.5 → 3.25e+03 | 1.21e+09 → 1.49e+10 | 3.2 → 4.01 | 19.5 → 959 | ok |
| domain | test | TaylorHyperNN Multiplicative exp (d=10) | 0 | 30.4 → 1.35e+03 | 9.92e+08 → 1.2e+10 | 3.16 → 3.78 | 13.5 → 966 | ok |
| domain | test | TaylorHyperNN Multiplicative exp (d=18) | 0 | 28.7 → 705 | 5.13e+08 → 3.85e+10 | 3 → 3.86 | 10.7 → 975 | ok |
| domain | test | TaylorHyperNN Multiplicative exp (d=2) | 0 | 38.1 → 4.13e+03 | 1.16e+09 → 2.43e+10 | 3.14 → 4.11 | 17.7 → 957 | ok |
| domain | test | TaylorHyperNN Original (d=10) | 0 | 35.2 → 1.4e+03 | 7.93e+08 → 1.59e+10 | 3.09 → 3.93 | 14.1 → 946 | ok |
| domain | test | TaylorHyperNN Original (d=18) | 0 | 28 → 1.59e+03 | 7.42e+08 → 5.62e+10 | 3.03 → 4.03 | 12.4 → 1.07e+03 | ok |
| domain | test | TaylorHyperNN Original (d=2) | 0 | 76.2 → 4.85e+03 | 1.9e+09 → 2.75e+10 | 3.29 → 4.19 | 29.2 → 1.01e+03 | ok |
| geometry | test | TaylorHyperNN Additive exp (d=10) | 0 | 141 → 888 | 1.51e+09 → 8.61e+09 | 3.43 → 3.91 | 58 → 156 | ok |
| geometry | geometry_outside | TaylorHyperNN Additive exp (d=10) | 0 | 61.6 → 462 | 6.77e+08 → 4.38e+09 | 2.72 → 3.13 | 15.4 → 128 | ok |
| geometry | test | TaylorHyperNN Additive exp (d=18) | 0 | 80.6 → 776 | 1.07e+09 → 5.65e+09 | 3.3 → 3.7 | 66.9 → 191 | ok |
| geometry | geometry_outside | TaylorHyperNN Additive exp (d=18) | 0 | 46.8 → 282 | 7.86e+08 → 2.48e+09 | 2.72 → 2.93 | 17.3 → 211 | ok |
| geometry | test | TaylorHyperNN Additive exp (d=2) | 0 | 140 → 3.14e+03 | 4.66e+09 → 1.62e+10 | 3.54 → 4.11 | 105 → 457 | ok |
| geometry | geometry_outside | TaylorHyperNN Additive exp (d=2) | 0 | 41.2 → 1.19e+03 | 2.38e+09 → 9.91e+09 | 2.8 → 3.26 | 16.2 → 453 | ok |
| geometry | test | TaylorHyperNN Multiplicative exp (d=10) | 0 | 120 → 1.95e+03 | 1.44e+09 → 3.57e+10 | 3.35 → 4.17 | 86.7 → 448 | ok |
| geometry | geometry_outside | TaylorHyperNN Multiplicative exp (d=10) | 0 | 16.3 → 1.67e+03 | 6.6e+08 → 6.75e+09 | 2.67 → 3.4 | 7.94 → 607 | ok |
| geometry | test | TaylorHyperNN Multiplicative exp (d=18) | 0 | 78.8 → 1.38e+03 | 9.25e+08 → 1.2e+10 | 3.22 → 3.96 | 88.1 → 279 | ok |
| geometry | geometry_outside | TaylorHyperNN Multiplicative exp (d=18) | 0 | 30.5 → 896 | 4.99e+08 → 3.12e+09 | 2.59 → 3.11 | 25.3 → 317 | ok |
| geometry | test | TaylorHyperNN Multiplicative exp (d=2) | 0 | 113 → 6.45e+03 | 2.17e+09 → 4.96e+10 | 3.49 → 4.43 | 53 → 683 | ok |
| geometry | geometry_outside | TaylorHyperNN Multiplicative exp (d=2) | 0 | 74.5 → 3.74e+03 | 7.8e+08 → 3.52e+10 | 2.74 → 3.75 | 22.6 → 742 | ok |
| geometry | test | TaylorHyperNN Original (d=10) | 0 | 67.4 → 1.42e+03 | 1.51e+09 → 3.64e+10 | 3.41 → 4.06 | 50.3 → 271 | ok |
| geometry | geometry_outside | TaylorHyperNN Original (d=10) | 0 | 20.8 → 631 | 1.3e+09 → 1.55e+10 | 2.77 → 3.21 | 8.53 → 320 | ok |
| geometry | test | TaylorHyperNN Original (d=18) | 0 | 86.3 → 1e+03 | 1.24e+09 → 1.58e+10 | 3.36 → 3.98 | 136 → 234 | ok |
| geometry | geometry_outside | TaylorHyperNN Original (d=18) | 0 | 36.5 → 562 | 4.96e+08 → 4.01e+09 | 2.58 → 3.18 | 25 → 277 | ok |
| geometry | test | TaylorHyperNN Original (d=2) | 0 | 153 → 2.62e+03 | 3.65e+09 → 1.45e+10 | 3.59 → 4.09 | 114 → 357 | ok |
| geometry | geometry_outside | TaylorHyperNN Original (d=2) | 0 | 62.8 → 1.29e+03 | 3.24e+09 → 8.55e+09 | 2.94 → 3.26 | 24.7 → 370 | ok |
| vds | extra | TaylorHyperNN Additive exp (d=10) | 0 | 95.4 → 1.09e+03 | 3.45e+09 → 5.68e+09 | 3.44 → 3.81 | 2.61e+03 → 1.15e+03 | ok |
| vds | test | TaylorHyperNN Additive exp (d=10) | 0 | 29.7 → 1.19e+03 | 7.7e+08 → 8.39e+09 | 3.05 → 3.75 | 11.7 → 816 | ok |
| vds | extra | TaylorHyperNN Additive exp (d=18) | 0 | 1.98e+04 → 1.61e+03 | 1.45e+12 → 9.54e+10 | 5.11 → 4.44 | 1.46e+04 → 1.23e+03 | ok |
| vds | test | TaylorHyperNN Additive exp (d=18) | 0 | 28.4 → 1.32e+03 | 4.82e+08 → 1.12e+10 | 2.92 → 3.77 | 10.3 → 759 | ok |
| vds | extra | TaylorHyperNN Additive exp (d=2) | 0 | 50.1 → 2.7e+03 | 1.22e+09 → 3.04e+10 | 3.25 → 4.27 | 67 → 1.16e+03 | ok |
| vds | test | TaylorHyperNN Additive exp (d=2) | 0 | 56.2 → 5.43e+03 | 8.02e+08 → 3.22e+10 | 3.07 → 4.17 | 15 → 873 | ok |
| vds | extra | TaylorHyperNN Multiplicative exp (d=10) | 0 | 98.7 → 959 | 1.36e+09 → 2.95e+10 | 3.33 → 4.12 | 424 → 1.17e+03 | ok |
| vds | test | TaylorHyperNN Multiplicative exp (d=10) | 0 | 40.1 → 1.61e+03 | 1.15e+09 → 5.69e+10 | 3.16 → 4.13 | 14.3 → 835 | ok |
| vds | extra | TaylorHyperNN Multiplicative exp (d=18) | 0 | 1e+03 → 3.07e+03 | 2.29e+11 → 7.83e+10 | 4.05 → 4.45 | 1.09e+05 → 1.23e+03 | ok |
| vds | test | TaylorHyperNN Multiplicative exp (d=18) | 0 | 40.7 → 3.52e+03 | 7.21e+08 → 2.34e+10 | 3.03 → 4.03 | 11.5 → 800 | ok |
| vds | extra | TaylorHyperNN Multiplicative exp (d=2) | 0 | 36.8 → 4.23e+03 | 1.28e+09 → 1.07e+11 | 3.28 → 4.55 | 41.5 → 1.32e+03 | ok |
| vds | test | TaylorHyperNN Multiplicative exp (d=2) | 0 | 51.2 → 3.47e+03 | 9.95e+08 → 3.31e+10 | 3.07 → 4.13 | 17.2 → 833 | ok |
| vds | extra | TaylorHyperNN Original (d=10) | 0 | 90.8 → 1.86e+03 | 8.77e+08 → 2.45e+10 | 3.24 → 4.17 | 2.12e+03 → 1.14e+03 | ok |
| vds | test | TaylorHyperNN Original (d=10) | 0 | 31 → 3.33e+03 | 8.12e+08 → 1.9e+10 | 3.08 → 4.04 | 11.2 → 817 | ok |
| vds | extra | TaylorHyperNN Original (d=18) | 0 | 3.56e+04 → 3.8e+03 | 1.1e+13 → 2.2e+11 | 5.28 → 4.66 | 2.93e+05 → 1.51e+03 | ok |
| vds | test | TaylorHyperNN Original (d=18) | 0 | 43.3 → 1.54e+03 | 9.04e+08 → 5.51e+09 | 3.02 → 3.68 | 15.3 → 811 | ok |
| vds | extra | TaylorHyperNN Original (d=2) | 0 | 90.5 → 2.89e+03 | 9.62e+09 → 5.18e+10 | 3.69 → 4.34 | 123 → 1.17e+03 | ok |
| vds | test | TaylorHyperNN Original (d=2) | 0 | 72.1 → 3.23e+03 | 1.84e+09 → 3.52e+10 | 3.26 → 4.12 | 25.8 → 803 | ok |
| vgs | extra | TaylorHyperNN Additive exp (d=10) | 0 | 115 → 95 | 1.56e+05 → 4.44e+04 | 1.03 → 1.05 | 1.31e+03 → 1.71e+03 | ok |
| vgs | test | TaylorHyperNN Additive exp (d=10) | 0 | 230 → 5.76e+03 | 7e+08 → 4.68e+09 | 3.58 → 4.3 | 10.5 → 428 | ok |
| vgs | extra | TaylorHyperNN Additive exp (d=18) | 0 | 1.92e+03 → 100 | 6.51e+05 → 9.57e+04 | 1.59 → 1.14 | 3.57e+03 → 1.74e+03 | ok |
| vgs | test | TaylorHyperNN Additive exp (d=18) | 0 | 280 → 4.87e+03 | 5.85e+08 → 1.41e+10 | 3.57 → 4.37 | 9.19 → 412 | ok |
| vgs | extra | TaylorHyperNN Additive exp (d=2) | 0 | 37.2 → 560 | 4.94e+03 → 2.04e+05 | 0.495 → 1.24 | 355 → 1.59e+03 | ok |
| vgs | test | TaylorHyperNN Additive exp (d=2) | 0 | 267 → 1.72e+04 | 6.85e+08 → 7.05e+10 | 3.67 → 5 | 13.1 → 445 | ok |
| vgs | extra | TaylorHyperNN Multiplicative exp (d=10) | 0 | 798 → 98.1 | 4.85e+05 → 3.45e+04 | 1.39 → 1.15 | 2.39e+03 → 1.74e+03 | ok |
| vgs | test | TaylorHyperNN Multiplicative exp (d=10) | 0 | 732 → 3.09e+03 | 1.27e+09 → 5.31e+09 | 3.82 → 4.26 | 29.4 → 438 | ok |
| vgs | extra | TaylorHyperNN Multiplicative exp (d=18) | 0 | 2.1e+03 → 96.4 | 7.92e+05 → 5.47e+04 | 1.64 → 1.05 | 3.65e+03 → 1.71e+03 | ok |
| vgs | test | TaylorHyperNN Multiplicative exp (d=18) | 0 | 240 → 1.65e+04 | 4.93e+08 → 9.36e+09 | 3.55 → 4.61 | 8.39 → 424 | ok |
| vgs | extra | TaylorHyperNN Multiplicative exp (d=2) | 0 | 48.7 → 396 | 1.06e+04 → 1.15e+05 | 0.527 → 1.13 | 384 → 1.53e+03 | ok |
| vgs | test | TaylorHyperNN Multiplicative exp (d=2) | 0 | 391 → 3.28e+04 | 1.32e+09 → 3.82e+10 | 3.78 → 4.95 | 12.9 → 465 | ok |
| vgs | extra | TaylorHyperNN Original (d=10) | 0 | 211 → 97.7 | 3.39e+05 → 9.09e+04 | 1.25 → 1.08 | 2.93e+03 → 1.73e+03 | ok |
| vgs | test | TaylorHyperNN Original (d=10) | 0 | 228 → 1.04e+04 | 5.15e+08 → 1.23e+10 | 3.57 → 4.59 | 9.27 → 442 | ok |
| vgs | extra | TaylorHyperNN Original (d=18) | 0 | 706 → 1.04e+03 | 3e+05 → 5.24e+05 | 1.3 → 1.44 | 1.64e+03 → 2.53e+03 | ok |
| vgs | test | TaylorHyperNN Original (d=18) | 0 | 289 → 3.28e+03 | 6.8e+08 → 4.61e+09 | 3.6 → 4.24 | 8.34 → 448 | ok |
| vgs | extra | TaylorHyperNN Original (d=2) | 0 | 39 → 320 | 1.15e+04 → 1.2e+05 | 0.554 → 1.1 | 393 → 1.59e+03 | ok |
| vgs | test | TaylorHyperNN Original (d=2) | 0 | 468 → 1.31e+04 | 1.56e+09 → 2.26e+10 | 3.82 → 4.68 | 28.6 → 423 | ok |

[Adapted from Wang et al., Appendix A](https://arxiv.org/pdf/2611.21594#page=9) · [Full metrics](metrics.csv) · [Run statuses](runs.csv)
