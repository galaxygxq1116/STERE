"""Train and evaluate STERE on time series with known future covariates."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts" / "repro"))
from run_official_suite import official_jobs

DATA = ROOT / "dataset" / "forecasting"
NAMES = list(dict.fromkeys(j[0] for j in official_jobs()))
SEEDS = [2021, 2022, 2023]


def check_data(names, archive=None):
    hashes = {
        name: value
        for value, name in (
            line.split() for line in (ROOT / "checksums.sha256").read_text().splitlines()
        )
    }
    selected = [name + ".csv" for name in list(names) + ["FORECAST_META"]]
    if archive:
        if not archive.is_file() or not zipfile.is_zipfile(archive):
            raise SystemExit(f"Expected the original DAG_dataset.zip at {archive}. See README.md.")
        with zipfile.ZipFile(archive) as z:
            DATA.mkdir(parents=True, exist_ok=True)
            for name in selected:
                path = DATA / name
                if path.exists():
                    continue  # An existing file must pass verification below.
                # Resolve one of the fixed member names. Do not extract arbitrary paths.
                data = z.read("dataset/forecasting/" + name)
                if hashlib.sha256(data).hexdigest() != hashes[name]:
                    raise SystemExit(f"Unexpected content for {name}. Check the official archive.")
                with path.open("xb") as f:
                    f.write(data)
    for name in selected:
        path = DATA / name
        if not path.is_file():
            raise SystemExit(
                f"Missing {path}. Run: python run.py prepare --archive /path/to/DAG_dataset.zip"
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise SystemExit(
                f"Checksum mismatch: {path}. Keep a backup and restore the official file."
            )
    print(f"Data verified: {len(names)} datasets and FORECAST_META.csv", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "task",
        choices=[
            "prepare",
            "check",
            "dag",
            "main",
            "ablation",
            "decoder",
            "evaluate",
            "cases",
            "diagnostics",
        ],
    )
    ap.add_argument("--archive", type=Path, help="Path to the original dataset archive for prepare")
    ap.add_argument("--datasets", nargs="+", choices=NAMES)
    ap.add_argument("--seeds", type=int, choices=SEEDS, nargs="+")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument(
        "--weights", type=Path, help="Root directory of the extracted checkpoints for inference"
    )
    args = ap.parse_args()
    if args.threads < 1:
        ap.error("--threads must be positive")
    if args.archive and args.task != "prepare":
        ap.error("--archive is used with prepare")
    if args.weights and args.task not in ("evaluate", "cases", "diagnostics"):
        ap.error("--weights is used with evaluate, cases or diagnostics")
    if args.task == "diagnostics" and (args.datasets or args.seeds or args.device == "cuda"):
        ap.error("diagnostics uses all 12 datasets, DAG seed 2021 and CPU")
    if args.task == "cases" and (args.datasets or args.seeds or args.device == "cuda"):
        ap.error("cases uses NP, Energy, Sdwpfm2, and Rapel with seed 2021 on CPU")
    if args.seeds and args.task in ("prepare", "check", "dag"):
        ap.error("This task does not take --seeds. The reference model uses seed 2021.")
    for items in (args.datasets, args.seeds):
        if items and len(set(items)) != len(items):
            ap.error("Remove duplicate datasets or seeds")
    names = args.datasets or NAMES
    if args.task == "cases":
        names = ["NP", "Energy", "Sdwpfm2", "Rapel"]
    if args.archive:
        args.archive = args.archive.resolve()
    if args.weights:
        args.weights = args.weights.resolve()
        folders = ["DAG"] if args.task == "diagnostics" else ["DAG", "STERE"]
        if not all((args.weights / name).is_dir() for name in folders):
            ap.error("Expected " + ", ".join(folders) + " under --weights. See README.md.")
    os.chdir(ROOT)
    if args.task == "prepare":
        check_data(names, args.archive or ROOT / "DAG_dataset.zip")
        return
    check_data(names)
    if args.device == "cpu" or args.task in ("cases", "diagnostics"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS=str(args.threads),
        OMP_NUM_THREADS=str(args.threads),
    )
    import torch
    import retrain_stere_heads as h
    from course_eval import run

    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA is unavailable. Choose --device cpu or check your PyTorch installation.")
    device = torch.device("cuda:0" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    print("Python", sys.version.split()[0], "PyTorch", torch.__version__, "device", device)
    pairs = h.r.base.official_pairs(names, False)
    if len(pairs) != len(names):
        raise ValueError("Incomplete job list")
    if args.task == "check":
        for short, long in pairs:
            print(f"{short[0]}: {short[1]}->{short[2]}, {long[1]}->{long[2]}")
        return
    if args.task in ("cases", "diagnostics"):
        import runpy
        import run_official_suite as dag

        dag.WEIGHTS_DIR = args.weights
        if args.task == "diagnostics":
            for job in dag.official_jobs():
                if dag.status(job)["status"] != "complete":
                    ap.error("Run python run.py dag before diagnostics or provide --weights.")
        os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "artifacts" / "matplotlib"))
        scripts = (
            ["stere_case_study.py", "plot_stere_cases.py"]
            if args.task == "cases"
            else ["audit_intro_motives.py", "audit_intro_dag.py"]
        )
        for script in scripts:
            runpy.run_path(str(ROOT / "scripts" / "repro" / script), run_name="__main__")
        return
    seeds = args.seeds or (SEEDS[:2] if args.task == "decoder" else SEEDS)
    run(args, pairs, seeds, device)


if __name__ == "__main__":
    main()
