# Third-party notices

The forecasting benchmark, reference model, and task settings come from the [upstream implementation](README.md#acknowledgments). The project retains its [MIT license](LICENSE). This repository adds the STERE forecasting modules, training stages, evaluation commands, ablations, and trajectory analysis.

| Upstream project | Components used here | License and attribution |
| --- | --- | --- |
| [Time Series Forecasting Benchmark](https://github.com/decisionintelligence/TFB) | Benchmark infrastructure under `ts_benchmark/` | [MIT](LICENSES/TFB-MIT.txt) |
| [Time-Series-Library](https://github.com/thuml/Time-Series-Library) | Attention layers and masking utilities | [MIT](LICENSES/Time-Series-Library-MIT.txt) |
| [GluonTS](https://github.com/awslabs/gluonts) | The [time feature utilities](ts_benchmark/baselines/time_series_library/utils/timefeatures.py) adapt the calendar features for the forecasting benchmark. | [Apache License 2.0](LICENSES/Apache-2.0.txt) and [upstream notice](LICENSES/GluonTS-NOTICE.txt) |

The datasets are distributed separately by their providers. The repository contains the input checksums and preparation scripts.
