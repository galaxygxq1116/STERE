"""Train just the V3 path and score each complete test window, without a test cache."""
import numpy as np
import torch
import eval_timed_release as timed
import probe_turn_information as probe
import cache_turn_information as cache
import train_evidence_clock as clock
import train_release_value as value
import train_local_evolution as local
import eval_local_controls as controls
import train_response_retirement as retire
import train_turn_generation as generation
import eval_turn_generation as generator
import settle_turn_generation as settle
import train_separated_motion as train
import eval_separated_motion as ev
from ts_benchmark.baselines.trajectory.separated_motion import LevelShapeDecoder


def configure(root):
    timed.OUT = root / "timed"
    cache.OUT = probe.OUT = root / "cache"
    clock.ROOT = value.CLOCK = root / "clock"
    local.ROOT = retire.PRIOR = root / "local"
    generation.ROOT = generator.ROOT = settle.ROOT = root / "generation"
    train.ROOT = ev.ROOT = root / "v3"
    # Skip independent ablations. The training routines seed each mode separately.
    local.MODES = ("both_local",)
    generation.MODES = ("generate",)
    settle.SETTINGS = {k: settle.SETTINGS[k] for k in ("calibrated", "local_dual")}
    train.MODES = ("split",)


@torch.inference_mode()
def calibrate(pair, seed, device, out):
    name = pair[0][0]
    path = local.ROOT / "policy" / f"seed_{seed}" / name / "evolution.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    head = local.LocalResponse(ckpt["channels"], "both_local")
    head.load_state_dict(ckpt["weights"]["both_local"])
    bundle = (
        local.load(pair, seed, device),
        local.clock_for(name, seed, device),
        {"both_local": head.eval().to(device)},
        None,
        None,
    )
    params = controls.estimate(bundle, pair, seed, device)
    train.save_report(out, dict(constants=params, device=str(device)))


@torch.inference_mode()
def score(pair, seed, device, out):
    old, models = ev.restore(pair, seed, device)
    core, clk, head, tilt, _, nets, _, _, bias = old
    decoder = (
        LevelShapeDecoder(
            clk,
            head,
            tilt,
            nets["generate"],
            nets["dual"],
            bias["local_dual"],
            models["split"],
            update="toward",
        )
        .eval()
        .to(device)
    )
    rows = []
    for j, s in zip(pair, ("short", "long")):
        name, h, n = j[:3]
        src = ev.load_reproduction(j)
        batch = ev.data_batches(src.values, h, n, device)
        origins = src.origins(src.test_start, len(src.values))
        assert origins[0] >= src.test_start and origins[-1] + n <= len(src.values)
        cutoff, turn = ev.target_turns(src.values, src.train_end)
        assert abs(float(nets["generate"].cut) - cutoff) < 1e-6
        truth = turn[origins[:, None] + np.arange(n)]
        truth[:, -1] = 0
        parts = []
        for i in range(0, len(origins), 128):
            x, z, y = batch.tensors(origins[i : i + 128])
            state = cache.states(core, x, z)
            p = decoder(state, x, z, core[1])
            if i == 0:
                lead = n // 2
                alt = z.clone()
                alt[:, lead:] += 3
                diffs = []
                for t in (alt, z[:, :lead]):
                    q = decoder(cache.states(core, x, t), x, t, core[1])
                    diffs.append(float((p[:, :lead] - q[:, :lead]).abs().max()))
            parts.append((p.cpu().numpy(), y.cpu().numpy(), state["tail"].cpu().numpy()))
        p, y, tail = (np.concatenate(v) for v in zip(*parts))
        assert p.shape == y.shape == (len(origins), n) and np.isfinite(p).all()
        data = dict(turn=truth, y=y, tail=tail)
        row = ev.metrics(p, data, cutoff, dict(dataset=name, scope=s, seed=seed, arm="toward"))
        row.update(history=h, horizon=n, device=str(device), perturb=diffs[0], crop=diffs[1])
        assert abs(row["mse_norm"] - row["shape_mse"] - row["level_mse"]) < 1e-10
        print(name, seed, s, row["mae_norm"], row["mse_norm"], "prefix", diffs, flush=True)
        rows.append(row)
    train.save_report(out, dict(clean=rows))
