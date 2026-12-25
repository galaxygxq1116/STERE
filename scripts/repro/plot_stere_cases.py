from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as tk
import numpy as np
import pandas as pd

mpl.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "font.size": 9,
        "pdf.fonttype": 42,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.52,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    }
)
root = Path("artifacts/stere_cases")
data = pd.read_csv(root / "cases.csv").set_index(["dataset", "scope"])
for scope in ["short", "long"]:
    fig, axs = plt.subplots(4, 2, figsize=(7.05, 6.95))
    fig.subplots_adjust(left=0.081, right=0.98, top=0.946, bottom=0.062, wspace=0.20, hspace=0.55)
    for i, name in enumerate(["NP", "Energy", "Sdwpfm2", "Rapel"]):
        d = np.load(root / f"{name}_{scope}.npz")
        y = d["truth"]
        n = len(y)
        k = n if scope == "short" else n // 3
        past = d["hist"][-k:]
        print(
            scope,
            name,
            "range",
            np.round([y.min(), y.max()], 3),
            "peaks/troughs",
            [(a.argmax() + 1, a.argmin() + 1) for a in [y, d["dag"], d["st"]]],
        )
        vals = np.r_[past, y, d["dag"], d["st"]]
        for j, (key, label) in enumerate([("dag", "DAG"), ("st", "STERE")]):
            ax = axs[i, j]
            (l1,) = ax.plot(
                np.arange(1 - k, n + 1),
                np.r_[past, y],
                lw=0.81 if n < 100 else 0.61,
                color="#1437dc",
                label="Ground Truth",
            )
            (l2,) = ax.plot(
                np.arange(n + 1),
                np.r_[past[-1], d[key]],
                lw=1 if n < 100 else 0.79,
                ls=(0, (2.2, 1.25)),
                color="#e53525",
                label="Prediction",
            )
            l3 = ax.axvline(0, color="#555555", ls=(0, (1, 2)), lw=0.72, label="Forecast Origin")
            extent = np.ptp(vals)
            ax.set_ylim(vals.min() - 0.07 * extent, vals.max() + 0.07 * extent)
            ax.set_xlim(1 - k, n)
            ax.set_xticks(
                (
                    [-k // 2, 0, n // 2, n]
                    if scope == "short"
                    else [-k // 2, 0, n // 3, 2 * n // 3, n]
                )
            )
            ax.yaxis.set_major_locator(tk.MaxNLocator(nbins=4, min_n_ticks=3))
            ax.yaxis.set_major_formatter(tk.ScalarFormatter(useOffset=False))
            ax.tick_params(pad=2, labelsize=8)
            mae = data.loc[(name, scope), key + "_mae"]
            ax.set_xlabel(
                f"({chr(97+2*i+j)})  {name}  /  {label}     MAE = {mae:.4f}",
                labelpad=2,
                fontsize=9.4,
            )
    fig.legend(
        handles=[l1, l2, l3],
        loc="upper center",
        bbox_to_anchor=(0.52, 1.004),
        ncol=3,
        frameon=False,
        handlelength=2.8,
        fontsize=10,
    )
    fig.savefig("artifacts/stere_cases/case_" + scope + ".pdf")
    fig.savefig("artifacts/stere_cases/case_" + scope + ".png", dpi=106)
