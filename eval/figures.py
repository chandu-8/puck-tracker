"""Report figures. Run after sweeps.py and run_eval.py.

  python -m eval.figures --pred vit_predictions --labels data/labels --results results

Figures (results/figs/):
  fig_trajectory.png      top-down ice view of one test episode: truth vs methods
  fig_error_time.png      error over time for that episode, hits and occlusions shaded
  fig_error_vs_hit.png    mean error aligned on hit time (-10..+30 steps)
  fig_error_vs_occl.png   mean error vs steps since the puck was last seen
  fig_nees.png            NEES histogram vs chi-square(2) (filter calibration)
  fig_sweep_ours.png      heat map of val RMSE over (q_scale, r_scale) for Ours
  fig_methods_bar.png     RMSE all / near hit / occluded per method
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.data import list_episodes, load_episode
from eval.filters import METHODS, DEFAULT_HP
from eval import metrics as M

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def aligned_curve(errs, events, lo=-10, hi=30):
    lags = np.arange(lo, hi + 1)
    rows = []
    for t in np.flatnonzero(events):
        if t + lo >= 0 and t + hi < len(errs):
            rows.append(errs[t + lo:t + hi + 1])
    return lags, (np.nanmean(rows, 0) if rows else np.full(len(lags), np.nan))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--episode", help="test episode to plot (default: first)")
    a = ap.parse_args()
    res = Path(a.results); figs = res / "figs"; figs.mkdir(parents=True, exist_ok=True)
    hp = {}
    if (res / "best_hp.json").exists():
        hp = json.loads((res / "best_hp.json").read_text())

    test = list_episodes(a.pred, "test")
    ep = load_episode(a.pred, a.labels, a.episode or test[0])
    show = [m for m in METHODS if "Oracle" not in m and "switch" not in m]
    est = {m: METHODS[m](ep, hp.get(m, DEFAULT_HP)) for m in show}

    # 1. trajectory
    fig, ax = plt.subplots(figsize=(4, 5))
    ax.plot(ep.gt_xz[:, 0], ep.gt_xz[:, 1], "k-", lw=2, label="ground truth")
    for m in show:
        ax.plot(est[m][0][:, 0], est[m][0][:, 1], lw=0.8, label=m)
    h = np.flatnonzero(ep.hit)
    ax.scatter(ep.gt_xz[h, 0], ep.gt_xz[h, 1], marker="x", c="r", s=20, zorder=5, label="hit")
    ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)"); ax.set_aspect("equal"); ax.legend(fontsize=6)
    ax.set_title(ep.name); fig.tight_layout(); fig.savefig(figs / "fig_trajectory.png"); plt.close(fig)

    # 2. error over time
    fig, ax = plt.subplots(figsize=(7, 2.5))
    t = np.arange(ep.T)
    for m in show:
        ax.plot(t, M.step_errors(est[m][0], ep.gt_xz), lw=0.8, label=m)
    occ = ~ep.any_visible
    ax.fill_between(t, 0, 1, where=occ, transform=ax.get_xaxis_transform(), color="grey", alpha=0.2, label="occluded")
    for th in h:
        ax.axvline(th, color="r", lw=0.4, alpha=0.5)
    ax.set_xlabel("step"); ax.set_ylabel("error (m)"); ax.legend(fontsize=6, ncol=3)
    fig.tight_layout(); fig.savefig(figs / "fig_error_time.png"); plt.close(fig)

    # 3-5 use per-step dumps from run_eval over the whole test split
    dumps = {p.stem.replace("_", " "): np.load(p) for p in sorted((res / "per_step").glob("*.npz"))}
    if dumps:
        fig, ax = plt.subplots(figsize=(4.5, 3))
        for m, d in dumps.items():
            # hit events: first step of each near_hit window minus the 'before' margin
            starts = np.flatnonzero(np.diff(d["near_hit"].astype(int), prepend=0) == 1) + 5
            ev = np.zeros(len(d["errs"]), bool); ev[starts[starts < len(ev)]] = True
            lags, c = aligned_curve(d["errs"], ev)
            ax.plot(lags, c, label=m)
        ax.axvline(0, color="k", lw=0.5); ax.set_xlabel("steps relative to hit"); ax.set_ylabel("mean error (m)")
        ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(figs / "fig_error_vs_hit.png"); plt.close(fig)

        fig, ax = plt.subplots(figsize=(4.5, 3))
        for m, d in dumps.items():
            s = d["since_vis"]; ok = d["valid"] & (s > 0)
            bins = np.arange(1, min(s.max(), 60) + 1)
            mean = [np.nanmean(d["errs"][ok & (s == b)]) if np.any(ok & (s == b)) else np.nan for b in bins]
            ax.plot(bins, mean, label=m)
        ax.set_xlabel("steps since puck last visible"); ax.set_ylabel("mean error (m)")
        ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(figs / "fig_error_vs_occl.png"); plt.close(fig)

        fig, ax = plt.subplots(figsize=(4.5, 3))
        x = np.linspace(0, 15, 200)
        ax.plot(x, 0.5 * np.exp(-x / 2), "k--", label="chi-square(2)")
        for m, d in dumps.items():
            n = d["nees"][d["valid"]]; n = n[~np.isnan(n)]
            if len(n):
                ax.hist(n.clip(0, 15), bins=60, density=True, histtype="step", label=m)
        ax.set_xlabel("NEES"); ax.set_ylabel("density"); ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(figs / "fig_nees.png"); plt.close(fig)

    # 6. sweep heat map
    sw = res / "sweep_ours.csv"
    if sw.exists():
        d = np.genfromtxt(sw, delimiter=",", names=True)
        qs, rs = np.unique(d["q_scale"]), np.unique(d["r_scale"])
        Z = np.full((len(qs), len(rs)), np.nan)
        for row in d:
            Z[np.searchsorted(qs, row["q_scale"]), np.searchsorted(rs, row["r_scale"])] = row["rmse"]
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        im = ax.imshow(Z, origin="lower", cmap="viridis")
        ax.set_xticks(range(len(rs)), [f"{r:.0e}" for r in rs], rotation=60, fontsize=6)
        ax.set_yticks(range(len(qs)), [f"{q:.0e}" for q in qs], fontsize=6)
        ax.set_xlabel("r_scale (m²/px²)"); ax.set_ylabel("q_scale"); fig.colorbar(im, label="val RMSE (m)")
        fig.tight_layout(); fig.savefig(figs / "fig_sweep_ours.png"); plt.close(fig)

    # 7. method bar chart from the main table
    if dumps:
        names = list(dumps)
        cats = [("all", lambda d: d["valid"]), ("near hit", lambda d: d["valid"] & d["near_hit"]),
                ("occluded", lambda d: d["valid"] & ~d["visible"])]
        fig, ax = plt.subplots(figsize=(6, 3))
        w = 0.8 / len(cats)
        for i, (c, f) in enumerate(cats):
            ax.bar(np.arange(len(names)) + i * w, [M.rmse(dumps[n]["errs"][f(dumps[n])]) for n in names], w, label=c)
        ax.set_xticks(np.arange(len(names)) + w, names, rotation=20, ha="right", fontsize=6)
        ax.set_ylabel("RMSE (m)"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(figs / "fig_methods_bar.png"); plt.close(fig)
    print("figures in", figs)


if __name__ == "__main__":
    main()
