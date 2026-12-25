"""Read the original 24 DAG jobs. Use only local runs from this checkout."""
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts" / "official_w_future"
# Set by the inference-only subcommands. Never write into a published checkpoint tree.
WEIGHTS_DIR = None


def official_jobs():
    jobs = []
    for line in (ROOT / "scripts" / "w_future" / "DAG.sh").read_text().splitlines():
        args = shlex.split(line, comments=True)
        if args[:2] != ["python", "./scripts/run_benchmark.py"]:
            continue
        options = dict(zip(args[2::2], args[3::2]))
        dataset = Path(options["--data-name-list"]).stem
        model = json.loads(options["--model-hyper-params"])
        strategy = json.loads(options["--strategy-args"])
        if model["horizon"] != strategy["horizon"]:
            raise ValueError(f"Inconsistent horizons for {dataset}")
        jobs.append((dataset, model["seq_len"], model["horizon"], options))
    return jobs


def metrics(result_dir):
    reports = sorted(result_dir.glob("test_report.*.csv"))
    if len(reports) != 1:
        return None
    with reports[0].open(newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows or len(rows[0]) != 3:
        return None
    data = {row[1]: float(row[2]) for row in rows[1:] if len(row) == 3 and row[2]}
    keys = ("mae_norm", "mse_norm", "rmse_norm")
    if not all(key in data and math.isfinite(data[key]) for key in keys):
        return None
    return {**{key: data[key] for key in keys}, "report": str(reports[0].relative_to(ROOT))}


def job_key(job):
    dataset, history, horizon, _ = job
    return Path(dataset) / f"{history}_{horizon}_seed2021"


def status(job, fusion="legacy"):
    if fusion != "legacy":
        raise ValueError("Only original DAG is used in this reproduction.")
    if WEIGHTS_DIR is not None:
        path = WEIGHTS_DIR / "DAG" / job_key(job) / "model.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        return {"status": "complete", "checkpoint": str(path)}
    target = OUTPUT / job_key(job)
    for run in sorted(target.glob("attempt_*"), reverse=True):
        if not (run / "status.json").is_file():
            continue
        info = json.loads((run / "status.json").read_text())
        if info["status"] == "complete" and (run / "model" / "model.pt").is_file():
            return dict(info, checkpoint=str(run / "model" / "model.pt"))
    return {"status": "pending"}


def run_job(job, gpu, threads):
    dataset, history, horizon, official = job
    target = OUTPUT / job_key(job)
    target.mkdir(parents=True, exist_ok=True)
    label = f"{dataset} {history}->{horizon}"
    with (target / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if status(job)["status"] == "complete":
            print("DAG already trained:", label, flush=True)
            return
        index = max([int(p.name.split("_")[-1]) for p in target.glob("attempt_*")] + [0]) + 1
        run = target / f"attempt_{index:02d}"
        run.mkdir()
        options = dict(official)
        model = json.loads(options["--model-hyper-params"])
        model.update(artifact_dir=str(run / "model"), train_drop_last=False)
        options["--model-hyper-params"] = json.dumps(model, separators=(",", ":"))
        options["--save-path"] = str(run / "results")
        options["--num-cpus"] = str(threads)
        options["--seed"] = "2021"
        options["--deterministic"] = "efficient"
        if gpu is None:
            options.pop("--gpus")
        else:
            options["--gpus"] = str(gpu)
        command = [sys.executable, "./scripts/run_benchmark.py"]
        for key, value in options.items():
            command.extend((key, value))
        (run / "command.txt").write_text(" ".join(map(shlex.quote, command)) + "\n")
        env = os.environ.copy()
        env.update(
            OMP_NUM_THREADS=str(threads),
            MKL_NUM_THREADS=str(threads),
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUNBUFFERED="1",
            CUDA_VISIBLE_DEVICES=""
            if gpu is None
            else os.environ.get("CUDA_VISIBLE_DEVICES", str(gpu)),
        )
        print(f"Starting {label} ({'CPU' if gpu is None else f'GPU {gpu}'})", flush=True)
        with (run / "train.log").open("wb") as log:
            completed = subprocess.run(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        results = metrics(run / "results") if completed.returncode == 0 else None
        if results and (run / "model" / "model.pt").is_file():
            state = {"status": "complete", "gpu": gpu, **results}
        else:
            state = {"status": "failed", "gpu": gpu, "returncode": completed.returncode}
        temporary = run / "status.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(run / "status.json")
        print(f"{label}: {state['status']}", flush=True)
        if state["status"] == "failed":
            raise RuntimeError(f"DAG failed: {label}. Check {run / 'train.log'}")
