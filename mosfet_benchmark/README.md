# IHP SG13G2 NMOS-HV compact-model benchmark

The experiment uses the repository's ClassicalNN and TaylorHyperNN classes.
The ReLU baseline changes the existing MLP's activation. The DNN + GAN
baseline pairs a three-hidden-layer ReLU predictor with a conditional training-only GAN.
The main study schedules 19 neural configurations × 25 seeds × 4 sets, for
1,900 neural fits, plus 200 physics-baseline evaluations.

## Reproduce

Run these from the repository root. The default output is inside this directory
under artifacts. Pass --root before the subcommand to choose another location.

    python -m pip install -r mosfet_benchmark/requirements.txt
    python -m mosfet_benchmark prepare

The raw manifest pins the IHP revision and validates each download against its
Git blob hash. The processed CSV uses volts, metres and amperes. Each split has
an NPZ with zero-based row indices and a JSON with train-only normalization,
threshold and extrapolation bounds. It covers all four sets and all 25 seeds.

Install ngspice with OSDI support and a compatible OpenVAF release. The verified
combination in this workspace is ngspice 46 and OpenVAF-Reloaded v24.0.2mob
(OSDI 0.4). Ubuntu's ngspice 42 expects OSDI 0.3. The optional build script takes the
ngspice 46 source archive and an installation prefix. It requires a C compiler,
make, autoconf, automake, libtool, bison, flex and readline headers.

Run the pinned IHP compiler script from
artifacts/raw/ihp-sg13g2/libs.tech/verilog-a with OpenVAF available. The
compile_osdi.sh wrapper adds an explicitly supplied compiler directory to the
PATH and runs the IHP script with generic CPU code generation.

    bash mosfet_benchmark/compile_osdi.sh mosfet_benchmark/artifacts/raw/ihp-sg13g2/libs.tech/verilog-a /path/to/openvaf/bin
    python -m mosfet_benchmark psp --ngspice /path/to/ngspice --workers 4

With Windows Python and Linux ngspice from WSL, add --wsl Ubuntu. The simulator
first compares seven measured points with nominal PSP, then simulates the entire
operating-point set. The code retains each batch's netlist, currents and log.
The relevant sources are the [IHP installation documentation](https://ihp-open-pdk-docs.readthedocs.io/en/latest/install/installation.html),
[ngspice OSDI documentation](https://ngspice.sourceforge.io/osdi.html),
[ngspice source release mirror](https://github.com/danchitnis/ngspice-sf-mirror/tree/ngspice-46)
and [OpenVAF release](https://github.com/OpenVAF/OpenVAF-Reloaded/releases/tag/v24.0.2mob).

    python -m mosfet_benchmark smoke --workers 6
    python -m mosfet_benchmark report --stage smoke
    python -m mosfet_benchmark run --workers 8
    python -m mosfet_benchmark report

CPU trials use one Torch thread per worker. Match worker counts to memory and
available cores. The Windows supervisor, run_full.ps1, can run the full stage
and generate the report on completion. It retries up to two interrupted orchestration
attempts, keeping terminal results and resuming unfinished neural fits from the
latest optimizer/scheduler/shuffle checkpoint. Individual numerical failures
remain terminal and retain their original seed and traceback.

## Results layout

- [Processed data and conditions](artifacts/processed/metadata.json)

The PSP verification command generates `artifacts/physical/verification.csv`.
The report command writes `artifacts/smoke/REPORT.md` or
`artifacts/full/REPORT.md` after the corresponding benchmark runs.

Each stage saves configuration hashes, parameter counts and individual run
folders. Each completed neural run has a best-validation checkpoint, measured
row predictions and metrics. Predictions are stored losslessly in NPZ, indexed
by row_id from measurements.csv. A DNN + GAN folder also contains the GAN
checkpoint, generated normalized labels, source training-row offsets and its
training history. The report command writes CSV and JSON summaries and a
table-based Markdown report for the current stage.
The full report includes prediction-error percentages by matched model, test
partition and measured-current range in current_error_percentages.csv.

## Signed-log pilot

    python -m mosfet_benchmark.analysis.signed_log_pilot --epochs 200 --workers 8

This pilot uses seed 0 in each of the four saved splits and tests the original,
additive and multiplicative TaylorHyperNN variants at degrees 2, 10 and 18.
It adds signed-log MSE and linear Huber terms with training-only scaling.
The pilot uses its own checkpoints and compares its predictions with any saved
linear-MSE runs on the same rows. The pilot cap is 200 epochs, compared with
500 in the reference runs. The report is written to
`artifacts/signed_log_pilot/REPORT.md`.

## Large parameter sweep

On Windows, run the GPU preflight and then start the checkpointed sweep.

    python -m mosfet_benchmark.analysis.large_parameter_sweep --preflight
    python -m mosfet_benchmark.analysis.large_parameter_sweep --run --seeds 25

The sweep fits Taylor degrees 6, 12, and 18, KAN, and the Tanh MLP at
600,000 and 6 million trainable parameters. It adds the 60 million tier
if every configuration's mean test RMSPE across seeds is at least 5%.
The small and large parameter sweeps predict the natural log of current
in amperes. The default MAPE objective exponentiates the prediction and
divides each absolute current error by the magnitude of the measured
current. Training, validation, and testing use the saved measurement floor.
The large sweep saves per-seed results, summaries, and hourly progress in
`artifacts/large_parameter_sweep_mape`. Use `--objective composite` for
the earlier log-current and derivative-loss sweep. Add
`--hibernate` to request hibernation after the completed report is saved.

Run a single-seed comparison of the MLP and Taylor degree 18 at
600 and 6,000 parameters.

    python -m mosfet_benchmark.analysis.parameter_sweep --budgets 600 6000 --learning-rate 0.0001 --retry-nonfinite
