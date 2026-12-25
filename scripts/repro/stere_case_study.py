"""Generate the eight examples for the report with python run.py cases."""
import run_official_suite as dag_jobs
import numpy as np, torch, pandas as pd
from pathlib import Path
from retrain_stere_heads import v, r, ROOT, configure
from ts_benchmark.baselines.trajectory.separated_motion import LevelShapeDecoder

out = Path("artifacts/stere_cases")
out.mkdir(parents=True, exist_ok=True)
names = ["NP", "Energy", "Sdwpfm2", "Rapel"]


@torch.inference_mode()
def run():
    seed = 2021
    device = torch.device("cpu")
    weights = dag_jobs.WEIGHTS_DIR
    configure(weights / "STERE" if weights else ROOT / "ABC", "ABC")
    rows = []
    for pair in r.base.official_pairs(None, False):
        if pair[0][0] not in names:
            continue
        old, models = v.ev.restore(pair, seed, device)
        core, clk, head, tilt, _, nets, _, _, bias = old
        decoder = LevelShapeDecoder(
            clk,
            head,
            tilt,
            nets["generate"],
            nets["dual"],
            bias["local_dual"],
            models["split"],
            update="toward",
        ).eval()
        for job, scope in zip(pair, ("short", "long")):
            name, h, n = job[:3]
            src = v.ev.load_reproduction(job)
            ids = src.origins(src.test_start, len(src.values))
            ix = np.linspace(0, len(ids) - 1, 128, dtype=int)
            assert len(np.unique(ix)) == 128
            x, z, y = v.ev.data_batches(src.values, h, n, device).tensors(ids[ix])
            dag = src.dag(x, z)[0][:, :, 0].numpy()
            st = decoder(v.cache.states(core, x, z), x, z, core[1]).numpy()
            y = y.numpy()
            assert y.shape == dag.shape == st.shape == (128, n)
            err = np.stack([dag - y, st - y], 1).astype(float)
            mae = np.abs(err).mean(-1)
            rank = pd.DataFrame(mae).rank().values
            dist = ((rank - 64.5) ** 2).sum(1)
            i = dist.argmin()
            raw = torch.load(src.checkpoint, map_location="cpu", weights_only=False)[
                "target_scaler"
            ]
            mean = float(raw["mean"][0])

            def restore(t):
                return t[i].astype(float) * src.scale + mean

            assert np.allclose(y[i], src.values[ids[ix[i]] : ids[ix[i]] + n, 0])
            np.savez(
                out / f"{name}_{scope}.npz",
                hist=restore(x[:, :, 0].numpy()),
                truth=restore(y),
                dag=restore(dag),
                st=restore(st),
                scale=src.scale,
                mean=mean,
            )
            row = dict(
                dataset=name,
                scope=scope,
                history=h,
                horizon=n,
                window=ix[i] + 1,
                origin=ids[ix[i]],
                candidate=i + 1,
            )
            for j, k in enumerate(["dag", "st"]):
                e = err[i, j]
                row.update(
                    {
                        k + "_mae": mae[i, j],
                        k + "_rank": rank[i, j],
                        k + "_bias": e.mean(),
                        k + "_shape": e.std(),
                        k + "_mse": (e**2).mean(),
                    }
                )
            rows.append(row)
            print(name, scope, row["window"], mae[i], rank[i], flush=True)
    assert len(rows) == 8
    pd.DataFrame(rows).to_csv(out / "cases.csv", index=False)


if __name__ == "__main__":
    run()
