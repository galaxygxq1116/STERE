# STERE

**State-Conditioned Exogenous Response and Trajectory Evolution**

STERE forecasts a target time series using its history and covariates known for the forecast horizon. For each dataset, one model produces both short- and long-horizon forecasts.

[Datasets](https://drive.google.com/file/d/1K2AvogpOpSz1PiQ53dPchzGv_PqlCWAK/view?usp=sharing) | [Pretrained models](https://github.com/galaxygxq1116/STERE/releases/tag/v1.0.0) | [Experiment guide](docs/experiments.md) | [License](LICENSE)

## How STERE works

A large change in a covariate can signal a lasting shift, a brief fluctuation, or little change in the target. STERE separates three questions when forming a forecast.

| Question | Module | Mechanism |
| --- | --- | --- |
| How might the target respond? | [A. State-conditioned response](ts_benchmark/baselines/trajectory/turn_motion.py) | Estimate the direction and magnitude of a candidate response from the target's level, rate of change, and recent trend. |
| How much should the model rely on the change? | [B. Utility assessment](ts_benchmark/baselines/trajectory/conditional_utility.py) | Compare errors with the change retained and attenuated during training. Accumulate evidence for each channel to adjust the response at inference. |
| How should the response evolve? | [C. Level-shape decoder](ts_benchmark/baselines/trajectory/separated_motion.py) | Update persistent shifts in the forecast level and transient changes in local shape separately. |

## Results

The table shows standardized errors averaged equally across 12 datasets. Lower values are better. We evaluated both methods on the same rolling test windows.

| Method | Short MAE | Short MSE | Long MAE | Long MSE |
| --- | ---: | ---: | ---: | ---: |
| [Reference model](#acknowledgments) | 0.2786 | 0.2631 | 0.4044 | 0.4082 |
| STERE | **0.2711** | **0.2472** | **0.3335** | **0.3164** |

The reference run uses seed 2021. STERE results average the metrics of three independent runs with seeds 2021, 2022, and 2023. We consulted test errors during model development. The [evaluation protocol](docs/experiments.md#evaluation-protocol) describes the data splits, calibration, and aggregation.

## Quick start

Use Linux or WSL. The training scripts use `fcntl` for file locking. The example below uses the CPU.

```bash
git clone https://github.com/galaxygxq1116/STERE.git
cd STERE
conda create -n stere python=3.8.20 -y
conda activate stere
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For CUDA 11.8, use `https://download.pytorch.org/whl/cu118` as the PyTorch index URL.

### Prepare the data

Save the [original dataset archive](https://drive.google.com/file/d/1K2AvogpOpSz1PiQ53dPchzGv_PqlCWAK/view?usp=sharing) in the repository root with its original filename. The preparation step extracts the 12 datasets and their metadata, then verifies them against [the checksums](checksums.sha256).

```bash
python run.py prepare
python run.py check
```

If the archive is elsewhere, use `python run.py prepare --archive /path/to/archive.zip`.

### Evaluate the pretrained models

Download the checkpoint ZIP and `SHA256SUMS.txt` from [release v1.0.0](https://github.com/galaxygxq1116/STERE/releases/tag/v1.0.0) into the repository root. Keep their original filenames. Load only trusted checkpoints and verify the checksum before extraction.

```bash
sha256sum -c SHA256SUMS.txt && python -m zipfile -e *-weights-v1.0.0.zip .
python run.py evaluate --weights ./weights --datasets Rapel --device cpu
```

The Rapel example should give STERE a short-horizon MAE of approximately `0.2025` and a long-horizon MAE of `0.2901` across the three seeds. Omit `--datasets Rapel` to evaluate all datasets.

### Train and analyze

```bash
# Train one dataset with one seed
python run.py main --datasets Rapel --seeds 2021 --device cpu

# Train on all datasets and run the module ablations
python run.py main
python run.py ablation

# Plot short- and long-horizon forecasts from the released checkpoints
python run.py cases --weights ./weights
```

See the [experiment guide](docs/experiments.md) for decoder comparisons, diagnostics, checkpoint layouts, and per-dataset metrics. Run `python run.py --help` for command-line options.

## License

The project retains the upstream [MIT license](LICENSE). See [third-party notices](NOTICE.md) for additional licenses and attribution.

## Acknowledgments

We thank the authors of [DAG](https://arxiv.org/abs/2509.14933) for releasing their [implementation](https://github.com/decisionintelligence/DAG) and curated datasets. We used their forecasting protocol and reproduced their model for the reference results above.
