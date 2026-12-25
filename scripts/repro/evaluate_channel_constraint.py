from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from evaluate_contextual_fusion import ROOT, normalized_data
from run_official_suite import status
from ts_benchmark.baselines.dag.models.dag_model import DAGModel
from ts_benchmark.data.utils import read_data
from ts_benchmark.evaluation.strategy.rolling_forecast import RollingForecast
from ts_benchmark.utils.data_processing import split_channel


@dataclass
class Reproduction:
    dag: DAGModel
    config: SimpleNamespace
    checkpoint: Path
    archived: dict
    strategy: dict
    values: np.ndarray
    train_end: int
    test_start: int
    scale: float
    exog_columns: list

    def origins(self, start, stop):
        return np.asarray(
            RollingForecast._get_index(
                start, stop - start, self.config.pred_len, self.strategy["stride"]
            )[: self.strategy["num_rollings"]]
        )


def load_reproduction(job, fusion="legacy"):
    dataset, history, horizon, options = job
    archived = status(job, fusion)
    if archived["status"] != "complete":
        raise FileNotFoundError(f"Run DAG first for {dataset}, horizon {horizon}.")
    checkpoint = Path(archived["checkpoint"])
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = SimpleNamespace(**artifact["config"], criterion=torch.nn.L1Loss())
    if config.seq_len != history or config.pred_len != horizon or not config.infer_use_future:
        raise ValueError(f"Checkpoint does not match {dataset} {history}->{horizon}")
    dag = DAGModel(config).eval()
    dag.load_state_dict(artifact["model_state"])
    dag.requires_grad_(False)

    evaluation = json.loads((ROOT / "config" / options["--config-path"]).read_text())[
        "evaluation_config"
    ]
    strategy = {**evaluation["strategy_args"], **json.loads(options["--strategy-args"])}
    filename = options["--data-name-list"]
    series = read_data(str(ROOT / "dataset" / "forecasting" / filename))
    target, exog = split_channel(series, strategy["target_channel"])
    if list(target) != artifact["target_columns"] or list(exog) != artifact["exog_columns"]:
        raise ValueError(f"Column mismatch for {dataset}")
    test_start = int(len(series) * strategy["tv_ratio"])
    ratios = strategy["train_ratio_in_tv"]
    train_end = int(test_start * ratios.get(filename, ratios["__default__"]))
    values = normalized_data(target, exog, artifact, train_end)
    scale = float(artifact["target_scaler"]["scale"][0])
    return Reproduction(
        dag,
        config,
        checkpoint,
        archived,
        strategy,
        values,
        train_end,
        test_start,
        scale,
        list(exog),
    )
