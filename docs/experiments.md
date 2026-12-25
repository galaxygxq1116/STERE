# STERE experiments

Follow the [setup and data preparation instructions](../README.md#quick-start) first. Run the commands below from the repository root. Training starts from the prepared data. You can also [evaluate the released models](../README.md#evaluate-the-pretrained-models) directly.

## Evaluation protocol

The final numeric channel is the target. All other numeric channels are covariates. The model receives their history and known future values. Each dataset is split chronologically into approximately 70% training, 10% validation, and 20% testing. The scaler uses training statistics.

| Datasets | Short lookback | Short horizon | Long lookback | Long horizon |
| --- | ---: | ---: | ---: | ---: |
| NP, PJM, BE, FR, DE, Energy, Sdwpfm1, Sdwpfm2, Sdwpfh1, Sdwpfh2 | 168 | 24 | 720 | 360 |
| Colbun, Rapel | 60 | 10 | 180 | 30 |

With a stride of one, evaluation covers 73,623 short-horizon windows and 70,223 long-horizon windows. The two methods share the same forecast origins. STERE uses the original validation split to fit and calibrate its upstream modules. The decoder uses windows that fall entirely within the final third of the validation split.

We consulted test errors when comparing candidate designs during development. The main experiment compares the complete forecasting procedures. The module ablations follow a common training procedure to isolate the contribution of each component.

The reference implementation and paper are credited in the [acknowledgments](../README.md#acknowledgments). STERE learns its own forecasting parameters. The evaluation scripts use the reference split and scaling settings to align the test windows.

## Commands

| Task | What it does |
| --- | --- |
| `python run.py dag` | Reproduce the reference model with seed 2021. There are two models per dataset, one for each horizon. |
| `python run.py main` | Complete missing reference runs and train STERE for seeds 2021, 2022, and 2023. Each of the 36 STERE models handles both horizons. |
| `python run.py evaluate` | Rerun inference on local checkpoints. For a subset, pass the datasets and seeds used in training. |
| `python run.py ablation` | Train each of the eight module configurations across all 12 datasets and three seeds. |
| `python run.py decoder` | Hold the upstream states fixed and compare four decoding rules. The default seeds are 2021 and 2022. |
| `python run.py diagnostics` | Match windows with large changes, fit ridge regression controls, classify trajectories, and measure the effect of halving exogenous increments on the reference forecasts. |
| `python run.py cases` | Plot examples for NP, Energy, Sdwpfm2, and Rapel at seed 2021. |

The first five tasks accept subsets such as `--datasets NP Energy Rapel`. All except the reference-only task also accept `--seeds 2021 2022`. The diagnostics and plot commands use fixed datasets and seeds on the CPU.

### Runtime and resumption

The experiments used Python 3.8.20, PyTorch 2.4.1, and CUDA 11.8. By default the program selects the first visible CUDA device and falls back to the CPU. Use `--threads` to change the default of two CPU threads.

```bash
CUDA_VISIBLE_DEVICES=0 python run.py main --device cuda
```

Each completed training stage saves its status. Rerun the same command to resume an interrupted run. Avoid running the same task concurrently in a single checkout. Use a fresh checkout for an independent run on another device.

### Module and decoder comparisons

The ablation study uses the [three modules](../README.md#how-stere-works) in all possible combinations. Each configuration starts from its own initialization. Completed stages can be reused for the same configuration, dataset, and seed. Across all datasets and seeds this gives 288 runs.

| Configuration | A. Response | B. Utility | C. Decoder |
| --- | :---: | :---: | :---: |
| `base` | - | - | - |
| `A` | Yes | - | - |
| `B` | - | Yes | - |
| `C` | - | - | Yes |
| `AB` | Yes | Yes | - |
| `AC` | Yes | - | Yes |
| `BC` | - | Yes | Yes |
| `ABC` | Yes | Yes | Yes |

The decoder experiment compares pointwise corrections (`point`), recurrent corrections with compensation (`total`), component supervision (`split`), and the directional constraint (`toward`). The final two rules share the same fitted component weights.

### Diagnostics and case studies

Run diagnostics after training the reference model and plot cases after the main experiment. To use the released checkpoints for both tasks, run the following commands.

```bash
python run.py diagnostics --weights ./weights
python run.py cases --weights ./weights
```

The diagnostics write to `artifacts/motivation/`. The file `patterns.csv` counts trajectories that revert, remain shifted, or follow other patterns. To reproduce the analysis of 7,460 large changes, filter `dag_jump.csv` to `span=short`, `split=test`, `scope=whole`, and `tol=0.001`.

For each dataset and horizon, the case study evaluates 128 evenly spaced candidates. It selects the window that minimizes the sum of squared distances from the two models' median MAE ranks. Both plots therefore cover the same time interval. The selected windows and errors appear in `artifacts/stere_cases/cases.csv`, alongside `case_short.pdf` and `case_long.pdf`.

## Reading the results

The CLI prints the output path when evaluation finishes. A full run writes to `artifacts/course/main/all12_2021-2022-2023/`. Checkpoint evaluation uses `artifacts/course/evaluate/all12_2021-2022-2023/`. Subsets use the dataset names and selected seeds in the directory name.

| File | Contents |
| --- | --- |
| `runs.csv` | Window counts and metrics by dataset, horizon, configuration, and seed. |
| `datasets.csv` | Per-dataset means and sample standard deviations across seeds. The standard deviation is blank for one seed. |
| `per_seed_macro.csv` | Equally weighted averages across datasets for each seed and horizon. |
| `macro.csv` | Macro-averages by configuration and standard deviations across seeds. |
| `comparison.csv` | Error reductions relative to the reference run for each dataset and for the macro-average. |
| `paired.csv` | The 12 single-module additions and the full model versus the shared base. The full ablation uses 20,000 paired bootstrap samples across datasets to estimate 95% intervals. |

We first average metrics across independent seeds within each dataset, then give each dataset equal weight. The `both` scope averages the two horizons equally. Hardware, numerical libraries, and random initialization can introduce small differences between runs.

- `mae_norm` and `mse_norm` measure error on the standardized scale. Percentage reduction is `100 * (reference error - model error) / reference error`. Positive values indicate lower errors.
- `level_mse` measures the squared difference between window means. `shape_mse` measures error after removing those means. The two add up to the total MSE.
- `within_2_turn_f1` is the turning-point F1 score with a tolerance of two time steps. Multiply by 100 to express it as a percentage.

## Checkpoints

The [released archive](https://github.com/galaxygxq1116/STERE/releases/tag/v1.0.0) contains all 36 STERE models and the 24 matching reference models. Extract it in the repository root. Pass the parent directory of both model folders to `--weights`. The original data are required to construct test windows. The reference checkpoints include serialized NumPy metadata, so load only trusted files.

Local reference runs write `train.log` and `model/model.pt` under `artifacts/official_w_future/<dataset>/<lookback>_<horizon>_seed2021/attempt_*/`. The loader selects the most recent successful run.

The released STERE files live under `weights/STERE/<stage>/seed_<seed>/<dataset>/`. Local training uses `artifacts/stere_retrain/ABC/<stage>/seed_<seed>/<dataset>/`. Restoring one complete model requires all eight files below.

| Stage | File | Purpose |
| --- | --- | --- |
| `selective` | `state.pt` | Shared base predictor |
| `timed/policy` | `release.pt` | Policy for retaining exogenous changes |
| `clock/policy` | `clock.pt` | Evidence accumulation by channel |
| `local/policy` | `evolution.pt` | Local response |
| `local/controls` | `complete.json` | Local response calibration |
| `generation/policy` | `generator.pt` | Trajectory correction |
| `generation/tune` | `complete.json` | Correction policy calibration |
| `v3/policy` | `evolution.pt` | Level-shape decoder |

## Source guide

| Component | Source files |
| --- | --- |
| Shared predictor | [continuous_memory.py](../ts_benchmark/baselines/trajectory/continuous_memory.py), [selective_level.py](../ts_benchmark/baselines/trajectory/selective_level.py) |
| State-conditioned response | [duration_motion.py](../ts_benchmark/baselines/trajectory/duration_motion.py), [turn_motion.py](../ts_benchmark/baselines/trajectory/turn_motion.py) |
| Utility supervision and evidence accumulation | [conditional_utility.py](../ts_benchmark/baselines/trajectory/conditional_utility.py), [release_value.py](../ts_benchmark/baselines/trajectory/release_value.py), [evidence_clock.py](../ts_benchmark/baselines/trajectory/evidence_clock.py) |
| Level-shape decoder | [separated_motion.py](../ts_benchmark/baselines/trajectory/separated_motion.py), [train_separated_motion.py](../scripts/repro/train_separated_motion.py) |
| Training and evaluation | [retrain_stere.py](../scripts/repro/retrain_stere.py), [retrain_stere_heads.py](../scripts/repro/retrain_stere_heads.py), [v3_seed_decoder.py](../scripts/repro/v3_seed_decoder.py), [course_eval.py](../scripts/repro/course_eval.py) |
| Reference jobs and rolling evaluation | [Task settings](../scripts/w_future/DAG.sh), [rolling forecast configuration](../config/rolling_forecast_config.json), [reference model](../ts_benchmark/baselines/dag/), [task runner](../scripts/repro/run_official_suite.py) |
