# TaylorHyperNN signed-log pilot

Matched measured IHP NMOS-HV splits, seeds [0], degrees 2, 10 and 18, and up to 1 hybrid epochs. The reference uses the saved linear-MSE fits, which allowed up to 500 epochs. The difference covers loss, target representation, and epoch cap.

The hybrid uses a standardized signed-log target with a 1 nA reference and equally weighted linear Huber loss. Both scaling statistics and the linear 99th-percentile scale come from training rows.

36 of 36 results recorded. 10 training failures and 4 runs with a numerical evaluation failure.

## Paired test and holdout results

| Experiment | Partition | Model | Seed | Median % error, old → hybrid | MAPE, old → hybrid | Log RMSE (decades), old → hybrid | RMSE (µA), old → hybrid | Hybrid status |
|---|---|---|---:|---:|---:|---:|---:|---|
| domain | test | TaylorHyperNN Additive exp (d=10) | 0 | 28.2 → 90.9 | 9e+08 → 2.47e+06 | 3.09 → 1.94 | 10.6 → 646 | ok |
| domain | test | TaylorHyperNN Additive exp (d=2) | 0 | 48.5 → 87.8 | 1.21e+09 → 3.65e+06 | 3.2 → 2.01 | 19.5 → 456 | ok |
| domain | test | TaylorHyperNN Multiplicative exp (d=10) | 0 | 30.4 → 89.7 | 9.92e+08 → 2.68e+06 | 3.16 → 1.96 | 13.5 → 618 | ok |
| domain | test | TaylorHyperNN Multiplicative exp (d=2) | 0 | 38.1 → 82.3 | 1.16e+09 → 2.74e+06 | 3.14 → 1.94 | 17.7 → 404 | ok |
| domain | test | TaylorHyperNN Original (d=10) | 0 | 35.2 → 89.4 | 7.93e+08 → 3.05e+11 | 3.09 → 1.91 | 14.1 → 5.21e+03 | ok |
| domain | test | TaylorHyperNN Original (d=2) | 0 | 76.2 → 85.2 | 1.9e+09 → 2.39e+06 | 3.29 → 1.96 | 29.2 → 495 | ok |
| geometry | test | TaylorHyperNN Additive exp (d=10) | 0 | 141 → 92.9 | 1.51e+09 → 1.67e+06 | 3.43 → 1.92 | 58 → 246 | ok |
| geometry | geometry_outside | TaylorHyperNN Additive exp (d=10) | 0 | 61.6 → 94.5 | 6.77e+08 → 1.76e+05 | 2.72 → 1.45 | 15.4 → 180 | ok |
| geometry | test | TaylorHyperNN Additive exp (d=2) | 0 | 140 → 90.6 | 4.66e+09 → 2.94e+06 | 3.54 → 2.05 | 105 → 246 | ok |
| geometry | geometry_outside | TaylorHyperNN Additive exp (d=2) | 0 | 41.2 → 90.1 | 2.38e+09 → 6.51e+05 | 2.8 → 1.5 | 16.2 → 142 | ok |
| geometry | test | TaylorHyperNN Multiplicative exp (d=10) | 0 | 120 → 91.4 | 1.44e+09 → 6.59e+07 | 3.35 → 2.01 | 86.7 → 375 | ok |
| geometry | geometry_outside | TaylorHyperNN Multiplicative exp (d=10) | 0 | 16.3 → 92.7 | 6.6e+08 → 6.3e+07 | 2.67 → 1.49 | 7.94 → 189 | ok |
| geometry | test | TaylorHyperNN Multiplicative exp (d=2) | 0 | 113 → 86.6 | 2.17e+09 → 2.63e+06 | 3.49 → 1.98 | 53 → 101 | ok |
| geometry | geometry_outside | TaylorHyperNN Multiplicative exp (d=2) | 0 | 74.5 → 89.6 | 7.8e+08 → 3.03e+05 | 2.74 → 1.44 | 22.6 → 124 | ok |
| geometry | test | TaylorHyperNN Original (d=10) | 0 | 67.4 → 89.4 | 1.51e+09 → 1.66e+11 | 3.41 → 1.99 | 50.3 → 1.51e+04 | ok |
| geometry | geometry_outside | TaylorHyperNN Original (d=10) | 0 | 20.8 → 92.6 | 1.3e+09 → 2.65e+05 | 2.77 → 1.49 | 8.53 → 124 | ok |
| geometry | test | TaylorHyperNN Original (d=2) | 0 | 153 → 87.3 | 3.65e+09 → 1.79e+06 | 3.59 → 1.99 | 114 → 181 | ok |
| geometry | geometry_outside | TaylorHyperNN Original (d=2) | 0 | 62.8 → 82.5 | 3.24e+09 → 6.54e+05 | 2.94 → 1.49 | 24.7 → 55.4 | ok |
| vds | extra | TaylorHyperNN Additive exp (d=10) | 0 | 95.4 → 93.7 | 3.45e+09 → 5.21e+06 | 3.44 → 2.05 | 2.61e+03 → 885 | ok |
| vds | test | TaylorHyperNN Additive exp (d=10) | 0 | 29.7 → 92.9 | 7.7e+08 → 3.23e+06 | 3.05 → 1.94 | 11.7 → 632 | ok |
| vds | extra | TaylorHyperNN Additive exp (d=2) | 0 | 50.1 → 94.5 | 1.22e+09 → 7.02e+06 | 3.25 → 2.08 | 67 → 732 | ok |
| vds | test | TaylorHyperNN Additive exp (d=2) | 0 | 56.2 → 88.3 | 8.02e+08 → 3.04e+06 | 3.07 → 2 | 15 → 514 | ok |
| vds | extra | TaylorHyperNN Multiplicative exp (d=10) | 0 | 98.7 → 91.6 | 1.36e+09 → 1.8e+09 | 3.33 → 2.17 | 424 → 1.03e+03 | ok |
| vds | test | TaylorHyperNN Multiplicative exp (d=10) | 0 | 40.1 → 90.5 | 1.15e+09 → 2.69e+16 | 3.16 → 2.18 | 14.3 → 3.84e+08 | ok |
| vds | extra | TaylorHyperNN Multiplicative exp (d=18) | 0 | 1e+03 → 99.8 | 2.29e+11 → 1.55e+06 | 4.05 → 2.78 | 1.09e+05 → 1.33e+03 | ok |
| vds | test | TaylorHyperNN Multiplicative exp (d=18) | 0 | 40.7 → 92.4 | 7.21e+08 → 1.92e+15 | 3.03 → 2.19 | 11.5 → 2.75e+07 | ok |
| vds | extra | TaylorHyperNN Multiplicative exp (d=2) | 0 | 36.8 → 99.1 | 1.28e+09 → 5.06e+06 | 3.28 → 1.99 | 41.5 → 1.05e+03 | ok |
| vds | test | TaylorHyperNN Multiplicative exp (d=2) | 0 | 51.2 → 82.1 | 9.95e+08 → 2.95e+06 | 3.07 → 1.95 | 17.2 → 455 | ok |
| vds | extra | TaylorHyperNN Original (d=10) | 0 | 90.8 → 90.8 | 8.77e+08 → 5.79e+10 | 3.24 → 2.13 | 2.12e+03 → 1.53e+03 | ok |
| vds | test | TaylorHyperNN Original (d=10) | 0 | 31 → 88.5 | 8.12e+08 → 1.04e+10 | 3.08 → 1.99 | 11.2 → 900 | ok |
| vds | extra | TaylorHyperNN Original (d=2) | 0 | 90.5 → 96 | 9.62e+09 → 5.68e+06 | 3.69 → 2.05 | 123 → 670 | ok |
| vds | test | TaylorHyperNN Original (d=2) | 0 | 72.1 → 87.4 | 1.84e+09 → 2.63e+06 | 3.26 → 1.99 | 25.8 → 496 | ok |
| vgs | extra | TaylorHyperNN Additive exp (d=10) | 0 | 115 → N/A | 1.56e+05 → N/A | 1.03 → N/A | 1.31e+03 → N/A | nonfinite_prediction |
| vgs | test | TaylorHyperNN Additive exp (d=10) | 0 | 230 → 99.2 | 7e+08 → 5.86e+09 | 3.58 → 2.24 | 10.5 → 2.07e+03 | ok |
| vgs | extra | TaylorHyperNN Additive exp (d=18) | 0 | 1.92e+03 → N/A | 6.51e+05 → N/A | 1.59 → N/A | 3.57e+03 → N/A | nonfinite_prediction |
| vgs | test | TaylorHyperNN Additive exp (d=18) | 0 | 280 → 97.2 | 5.85e+08 → 3.25e+06 | 3.57 → 2.34 | 9.19 → 377 | ok |
| vgs | extra | TaylorHyperNN Additive exp (d=2) | 0 | 37.2 → 2.3e+03 | 4.94e+03 → 6.65e+05 | 0.495 → 1.65 | 355 → 2.73e+04 | ok |
| vgs | test | TaylorHyperNN Additive exp (d=2) | 0 | 267 → 96.7 | 6.85e+08 → 2.7e+06 | 3.67 → 2.28 | 13.1 → 311 | ok |
| vgs | extra | TaylorHyperNN Multiplicative exp (d=10) | 0 | 798 → N/A | 4.85e+05 → N/A | 1.39 → N/A | 2.39e+03 → N/A | nonfinite_prediction |
| vgs | test | TaylorHyperNN Multiplicative exp (d=10) | 0 | 732 → 97.7 | 1.27e+09 → 2.64e+09 | 3.82 → 2.26 | 29.4 → 316 | ok |
| vgs | extra | TaylorHyperNN Multiplicative exp (d=2) | 0 | 48.7 → 726 | 1.06e+04 → 3.5e+06 | 0.527 → 1.48 | 384 → 5.03e+04 | ok |
| vgs | test | TaylorHyperNN Multiplicative exp (d=2) | 0 | 391 → 94.1 | 1.32e+09 → 2.23e+06 | 3.78 → 2.14 | 12.9 → 277 | ok |
| vgs | extra | TaylorHyperNN Original (d=10) | 0 | 211 → N/A | 3.39e+05 → N/A | 1.25 → N/A | 2.93e+03 → N/A | nonfinite_prediction |
| vgs | test | TaylorHyperNN Original (d=10) | 0 | 228 → 97.5 | 5.15e+08 → 5.88e+08 | 3.57 → 2.3 | 9.27 → 353 | ok |
| vgs | extra | TaylorHyperNN Original (d=2) | 0 | 39 → 1.33e+03 | 1.15e+04 → 2.83e+05 | 0.554 → 1.41 | 393 → 6.53e+03 | ok |
| vgs | test | TaylorHyperNN Original (d=2) | 0 | 468 → 97.2 | 1.56e+09 → 2.1e+06 | 3.82 → 2.2 | 28.6 → 312 | ok |

[Adapted from Wang et al., Appendix A](https://arxiv.org/pdf/2611.21594#page=9) · [Full metrics](metrics.csv) · [Run statuses](runs.csv)
