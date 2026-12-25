"""Independent per-cell fit of all enabled downstream stages on that cell's own backbone."""
import time, torch, numpy as np
from pathlib import Path
from retrain_stere import ROOT, ARMS, r, setup
import v3_seed_decoder as v
from ts_benchmark.baselines.trajectory.evidence_clock import EvidenceClock
from ts_benchmark.baselines.trajectory.duration_motion import DurationMotion
from ts_benchmark.baselines.trajectory.turn_generation import features

original = EvidenceClock.details
load_fit = v.timed.load
calib = v.controls.estimate


class Keep:
    def choose(self, feat, margin):
        return torch.zeros_like(feat[-1], dtype=torch.long)


def unfiltered(pair, seed, device):
    core, _, d = r.utility.load_base(pair, seed, device)
    gen = r.release.Memory(d.values[: d.train_end, 1:], r.release.step_period(pair[0][0])).to(
        device
    )
    return core, gen, {"flat": Keep()}, {"flat": 0.0}


def configure(root, arm):
    setup(root)
    v.configure(root)
    v.local.load = v.cache.load = v.retire.load = v.clock.load = (
        load_fit if "B" in arm else unfiltered
    )

    def details(net, base, feat, unit, ext, target, support, *rest):
        pred, _, _, issued, p = DurationMotion.parts(net, base, feat, unit, ext, target, None)
        mass = torch.zeros_like(support)
        if "A" in arm:
            mass[..., 0] = 1.0
        else:
            p = torch.zeros_like(p)
        return pred, issued, p, None, mass

    EvidenceClock.details = original if "A" in arm and "B" in arm else details
    v.controls.estimate = calib if "A" in arm else lambda *a: dict(tilt=0.0, gain=0.0)


@torch.inference_mode()
def score(pair, seed, device, dest, arm):
    ev = v.ev
    if "C" in arm:
        return v.score(pair, seed, device, dest)
    if "A" in arm:
        core, clock, head, tilt = v.retire.upstream(pair, seed, device)
    else:
        core = v.cache.load(pair, seed, device)
    rows = []
    for job, scope in zip(pair, ["short", "long"]):
        name, h, n = job[:3]
        src = ev.load_reproduction(job)
        batch = ev.data_batches(src.values, h, n, device)
        ids = src.origins(src.test_start, len(src.values))
        cut, turn = ev.target_turns(src.values, src.train_end)
        truth = turn[ids[:, None] + np.arange(n)]
        truth[:, -1] = 0
        parts = []
        for i in range(0, len(ids), 128):
            x, z, y = batch.tensors(ids[i : i + 128])
            d = v.cache.states(core, x, z)
            p = d["flat"]
            if "B" not in arm:
                assert torch.equal(p, d["raw"])
            if "A" in arm:
                p = features(clock, head, tilt, d, x, z, core[1], cut)[0]
            parts.append([t.cpu().numpy() for t in (y, d["tail"], p)])
        y, tail, p = [np.concatenate(t) for t in zip(*parts)]
        assert p.shape == y.shape == (len(ids), n) and np.isfinite(p).all()
        row = ev.metrics(
            p,
            dict(turn=truth, y=y, tail=tail),
            cut,
            dict(dataset=name, scope=scope, seed=seed, arm=arm),
        )
        row.update(device=str(device), windows=len(ids))
        rows.append(row)
    v.train.save_report(dest, dict(clean=rows))


def work(pair, seed, device, arm, root, suffix):
    configure(root, arm)

    def run(stage, fn, *args):
        folder = root / stage / suffix
        folder.mkdir(parents=True, exist_ok=True)
        done = folder / "complete.json"
        if done.exists():
            return
        print(time.ctime(), device, arm, suffix, stage, flush=True)
        fn(pair, seed, device, folder, *args)
        assert done.exists()

    if "B" in arm:
        run("conditional/teacher", r.teacher.train)
        run("conditional/utility", r.utility.run)
        run("timed/policy", r.release.train)
    if "A" in arm or "C" in arm:
        run("cache/policy", v.cache.run, "val")
        run("clock/policy", v.clock.train, ("exo_clock",))
        run("local/policy", v.local.train)
        run("local/controls", v.calibrate)
    if "C" in arm:
        run("generation/policy", v.generation.train)
        run("generation/tune", v.settle.tune)
        run("v3/policy", v.train.train)
    run("test", score, arm)
