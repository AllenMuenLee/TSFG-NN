# Phase 1 benchmark

The benchmark compares the existing `ClassicalNN` and `TaylorHyperNN` at polynomial degrees 3, 7, 11, and 15 with the numerical B-spline KAN and the linear-first B-spline MLP from KANbeFair. The four Taylor configurations share the existing degree-3 hypernetwork depth and use no exponential correction. The mathematical benchmark uses 2,500 trainable parameters ±1%. The classifier planner finds the smallest common integer budget starting at 2,500 using the same tolerance and the implemented architecture width rules. The model factory verifies the parameter count against the instantiated model, with disabled symbolic KAN parameters frozen. The frozen plan records the exact widths and counts.

## Run and resume

From the repository root in an environment with `phase1_benchmark/requirements.txt` installed, run these commands in order. A platform-specific PyTorch build may be needed for CUDA.

```powershell
python -m phase1_benchmark.sources
python -m phase1_benchmark.audit
python -m phase1_benchmark.select --workers 7
python -m phase1_benchmark.run prepare
python -m phase1_benchmark.run smoke --device cuda
python -m phase1_benchmark.run run --workers 8 --classification-device cuda
```

The smoke tests use seed 0, one epoch, and up to 256 rows per split. They are stored separately. The final runner enforces stage order and continues from committed run records and periodic checkpoints when the same command is repeated. Keep the device for an active run consistent across restarts. `run report` renders the available final-run data and records pending runs explicitly. Pass `--out` to any `run` subcommand to choose a separate output directory.

Results are written under `phase1_benchmark/results/final/`. Start with `SUMMARY.md`, `experiment_plan.json`, and `dataset_manifest.csv`. The directory also contains per-seed domain availability, seed-level and aggregated CSV/JSON tables, six figures in PNG and SVG, source fingerprints, and failure logs. Individual runs include settings, epoch histories, checkpoints, and compressed raw predictions and targets in `predictions.npz`. Split records store the original row indices for fixed datasets and hashes for auditing reproducible synthetic partitions. Inspect `results/development/selection.json` for the validation-only ranking.

The four Taylor degrees are specified in the benchmark plan. The development experiment compares the three MLP activations. Each candidate receives 50 epochs on the same three tasks and fresh training and validation draws from seed 10671. Selection prioritizes fewer validation failures and then lower mean stabilized relative validation loss. The chosen activation applies to every final dataset.

## Eight-dataset mathematical subset

Use `--scope math-eight` to run one dataset from each of eight function families. The frozen subset records the selected datasets and uses all seven models and 25 seeds, for 1,400 runs. Its output directory is `phase1_benchmark/results/math-eight/`.

```powershell
python -m phase1_benchmark.run prepare --scope math-eight
python -m phase1_benchmark.run smoke --scope math-eight --device cuda
python -m phase1_benchmark.run run --scope math-eight --workers 8
```

For the 600-parameter CUDA run, use the capped plan below. It accepts models with 594–600 trainable parameters and saves results in `phase1_benchmark/results/math-eight-600/`. The six-input ReLU MLP uses the existing bias-free output option to fit the ceiling.

```powershell
python -m phase1_benchmark.run prepare --scope math-eight --parameter-cap 600
python -m phase1_benchmark.run smoke --scope math-eight --parameter-cap 600 --device cuda
python -m phase1_benchmark.run run --scope math-eight --parameter-cap 600 --device cuda --workers 2
```

### 80/20 train/test on CUDA

Add `--train-test` to run with 80% training and 20% in-domain testing. Synthetic datasets draw 6,400 training and 1,600 test samples independently. The fixed ODE dataset uses a seeded 80/20 row split. Each run trains for 500 epochs, saves `final.pt`, and evaluates that checkpoint. Extreme extrapolation remains a separate evaluation. This plan retains the ReLU baseline and the four Taylor degrees.

```powershell
python -m phase1_benchmark.run prepare --scope math-eight --parameter-cap 600 --train-test
python -m phase1_benchmark.run smoke --scope math-eight --parameter-cap 600 --train-test --device cuda
python -m phase1_benchmark.run run --scope math-eight --parameter-cap 600 --train-test --device cuda --workers 2
```

Results for this split are saved in `phase1_benchmark/results/math-eight-600-80-20/`.

## Round 1 KANbeFair capability check

Round 1 uses the eight original KANbeFair mathematical datasets, Taylor degrees 3, 9 and 15, ReLU MLP, B-spline KAN, B-spline MLP, and the Activation Network reproduction described below. With the Activation Network, all seven models require 168 training runs. It uses 2,500 trainable parameters with a ±1% tolerance, seeds 0–2, and 1,000 training, 200 validation and 500 in-domain test samples per dataset and seed. Each run trains for 100 epochs in batches of 128. The checkpoint with the lowest validation loss supplies the in-domain and extreme-extrapolation results. If one model is omitted when preparing the plan, the remaining six require 144.

```powershell
python -m phase1_benchmark.run prepare --scope round-one
python -m phase1_benchmark.run smoke --scope round-one --device cuda
python -m phase1_benchmark.run run --scope round-one --device cuda --workers 2
```

Results are written to `phase1_benchmark/results/round-one/`.

### Round 1 with progressive-order TaylorHyperNN

`--scope round-one-progressive` reruns Round 1 with the same datasets, seeds, sampling, protocol and non-Taylor models. It replaces the three fixed-degree Taylor configurations with one progressive-order model, `taylor_progressive`. This gives 5 models × 8 datasets × 3 seeds = 120 runs. The original `round-one` plan and results are unchanged.

```powershell
python -m phase1_benchmark.run prepare --scope round-one-progressive
python -m phase1_benchmark.run smoke --scope round-one-progressive --device cuda --workers 2
python -m phase1_benchmark.run run --scope round-one-progressive --device cuda --workers 2
```

Results are written to `phase1_benchmark/results/round-one-progressive/`.

Training has four settings, defined in `PROGRESSIVE_TAYLOR` in `model_factory.py`:

- `starting_order` (3): the polynomial order the model starts at.
- `delta` (1): the number of orders each growth step adds.
- `max_order` (10): the maximum order the polynomials can reach.
- `patience` (5): at epoch `e`, the trainer compares the epoch train loss with the train loss at epoch `e − patience`. If the loss has not decreased, it adds `delta` orders, capped at `max_order`. The comparison window starts after the most recent growth, so each order trains for at least `patience` epochs.

A growth step changes only the hypernetwork's output layer. It adds one coefficient per new order for every input and output polynomial. Hidden layers never change. New weights and biases start at zero, so growing leaves the model's predictions unchanged. Their Adam moments start at zero, and existing Adam state is kept. The hidden widths are sized so the model has 2,500 ± 1% parameters at `max_order`. Round 1 uses widths (499, 10, 10), with 2,268 parameters at order 3 and 2,499 at order 10. Evaluation uses the lowest-validation-loss checkpoint at the order it was trained with. `history.json` records the order used in each epoch. `result.json` records the growth epochs, final order and checkpoint order.

### Activation Network (independent reproduction)

Round 1 also includes `activation_network`. This is an independent reproduction of the dense-layer Activation Network from Section II-A of Jang et al. (2018), [Neural Networks with Activation Networks](https://arxiv.org/abs/1811.08618). It is not the authors' official implementation, and no official code was used. The model is in `activation_network.py`.

Each hidden layer computes `u = W x` with no bias (eq. 1). An auxiliary activation network computes the coefficients `a_ki = Σ_j V_kij u_j + b_ki` for `k = 0..K` (eq. 2). The layer output is `x_i = Σ_k a_ki u_i^k` (eq. 3). The coefficients are recomputed for every sample from the layer's pre-activations. They are not static trainable parameters. The parameter budget counts `W`, `V`, `b` and the output layer.

Implementation decisions and deviations from the paper:

- **Node-specific activation weights.** Eq. (2) is printed as `V_kj`, which would give every node the same weighted term. Eq. (8) and the text index the weights per node, so `V` has shape `((K+1)·n, n)` for each layer of width `n`.
- **Affine activation network.** Eqs. (2) and (5) define it as one affine map. The paper describes no hidden layers, nonlinearity, coefficient squashing or normalization, so none are added. Polynomial outputs are unbounded, as in the paper.
- **Order K = 5.** This is the order the paper chose experimentally for LeNet. It is used for every layer.
- **Output layer.** As in the paper's LeNet experiments, the output layer has no activation network. For regression it is a plain affine layer with a bias.
- **Gradients.** Coefficient gradients flow through `u` into `W` (standard autodiff). Eqs. (7)–(9) do not say otherwise.
- **Initialization.** The paper used Keras and gives no initialization. All linear maps use Keras Dense defaults: Glorot-uniform weights and zero biases. The other benchmark models keep PyTorch defaults.
- **Width and depth.** The paper gives no dense width for a parameter budget, and one hidden layer costs `6H² + (d+7)H + 1` parameters. For two inputs that is 2,338 or 2,581, outside 2,500 ± 1%. The factory tries one to three hidden layers and uses the shallowest depth that fits. Within that depth it applies the Taylor tie-break: counts within 0.5% of the target, then the most balanced widths, then the closest count. Round 1 uses two hidden layers of widths 16 and 10, with 2,495 parameters.
- **Training.** The paper does not report an optimizer, learning rate, batch size or epochs. The model uses the unchanged Round 1 datasets, relative loss, Adam settings, epochs, checkpoint selection and evaluation.

The model was added to an existing, completed Round 1 plan. `prepare --scope round-one` extends a frozen plan only with new model IDs. It first checks that every previously frozen model configuration, seed, protocol and sampling setting is unchanged. The previous plan is kept in `results/round-one/superseded/`. Completed runs are not retrained. `run` trains only the 24 new runs, then regenerates the report with all seven models. The model is not part of the other scopes, whose frozen plans are unchanged.

## Mathematical sources and domains

- KANbeFair Figure 8 identifies the eight tasks. The released code uses independent uniform samples on `[0, 1)` and uses the **derivatives** of the Bessel functions for `Special_iv` and `Special_jv`. The derivative values are the scalar targets for those two tasks. The zonal harmonic targets use their real periodic formulas, including outside the original angle interval. [KANbeFair paper](https://arxiv.org/pdf/2407.16674) · [Pinned dataset code](https://github.com/yu-rp/KANbeFair/blob/70b255e4c0d9ba1504c273c8f7982d1cc7ef9a88/src/data/special.py)
- The SRBench v2.0 inventory has 119 Feynman and 14 ODE-Strogatz candidates. Its result curation excludes three named Feynman problems, yielding 116 Feynman and 14 ODE-Strogatz tasks. The manifest identifies additional duplicate equations using equal sampling designs and algebraic equality up to renaming or permuting inputs. The Feynman distributions use the pinned PMLB metadata ranges and the equations are checked against the first 128 released reference rows. The distinct ODE outputs use the released state rows with equation-generated targets and seeded 70/15/15 partitions. Their training interval in each coordinate is the minimum and maximum of that seed's training rows. [SRBench v2.0 inventory](https://github.com/cavalab/srbench/blob/v2.0/docs/csv/datasets_info.csv) · [Curation script](https://github.com/cavalab/srbench/blob/v2.0/postprocessing/collate_groundtruth_results.py) · [Pinned PMLB](https://github.com/EpistasisLab/pmlb/tree/7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68/datasets) · [ODE-Strogatz](https://github.com/lacava/ode-strogatz)
- The validation-based plan draws 5,000 training, 1,000 validation, and 2,000 in-domain test rows for synthetic tasks. Each extreme box uses the specified two-to-three-width intervals. Real, finite equation outputs are accepted by rejection sampling in the proposed box. Directions that exhaust the deterministic proposal allowance are recorded as unavailable with counts. Simultaneous proposals are all-lower, all-upper, two selections that favor available single-coordinate directions, and two alternating directions for more than two variables. Identical direction vectors are evaluated once. The manifest records each attempted box for every seed.
- The float64 regression objective divides each error by `max(abs(target), epsilon)`, squares the quotient, and takes the mean. The epsilon is 1% of the training RMS separately per output. A zero training output uses a unit reference scale, so its epsilon is 0.01. A nonzero subnormal epsilon uses the smallest positive representable float64 when needed. Absolute metrics stay in target units. The official KAN initializes in float32 because its constructor requires it, then casts to float64 before any regression forward or optimizer step. Both spline baselines use fixed cubic splines with three grid intervals and the upstream default grid range `[-1, 1]`. [Pinned KANbeFair model code](https://github.com/yu-rp/KANbeFair/tree/70b255e4c0d9ba1504c273c8f7982d1cc7ef9a88/src/models)

## Classification representations

Dry Bean uses the 16 numerical features as distributed by UCI. MNIST uses flattened pixels in their original 0–255 units. AG News uses the first 512 UTF-8 bytes of title, space, and description, right-padded by zeros. Speech Commands v0.02 uses the first 16,000 original signed PCM samples and right-pads shorter recordings with zeros. The 35 command labels and official Speech Commands split lists are preserved. AG News and MNIST preserve their official test splits with 15% stratified validation holdouts from training. Dry Bean uses stratified 70/15/15 splits. These choices differ from KANbeFair's normalization and image transforms, its tokenization and embedding bag for text, and its 1 kHz audio resampling. [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) · [MNIST](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/mnist/load_data) · [AG News partitions](https://github.com/mhjabreel/CharCnn_Keras/tree/555590db4219b1243abb1918effd6a7425a2d75f/data/ag_news_csv) · [Speech Commands](https://arxiv.org/abs/1804.03209) · [Pinned paper data loaders](https://github.com/yu-rp/KANbeFair/tree/70b255e4c0d9ba1504c273c8f7982d1cc7ef9a88/src/data)

The objective is mean `1 - p(true class)` after softmax. Final training and test error rates use the same validation-selected checkpoint as the surrogate. A classification gap is test minus training error in percentage points.

Dry Bean and Speech Commands use float64 for every model because the raw input magnitudes can exceed float32's range inside high-degree Taylor polynomials. Speech Commands accumulates gradients over 16-example chunks to fit the spline models in memory. Each Adam update still uses the same 128-example batch, with sample-weighted gradients for the final partial batch.
