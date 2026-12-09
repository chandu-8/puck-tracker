"""Score every method on the TEST split and write the main results table.

  python -m eval.run_eval --pred vit_predictions --labels data/labels \
      --hp results/best_hp.json --external "KalmanNet=results/kalmannet" \
      --external "GRU=results/gru" --out results

Writes:
  results/main_table.csv / .md      one row per method
  results/per_step/<method>.npz     errors + masks, used by figures.py
"""
import argparse, json
from pathlib import Path
import numpy as np

from eval.data import list_episodes, load_episode, load_external_estimates
from eval.filters import METHODS, DEFAULT_HP
from eval import metrics as M


def masks_for(ep):
    return {
        "valid": ep.valid,
        "visible": ep.any_visible,
        "near_hit": M.near_hit_mask(ep.hit),
        "since_vis": M.steps_since_visible(ep.any_visible),
    }


def evaluate(pred_dir, label_dir, split, hp, externals=None, methods=None):
    methods = methods or METHODS
    episodes = [load_episode(pred_dir, label_dir, n) for n in list_episodes(pred_dir, split)]
    if not episodes:
        raise SystemExit(f"no {split} episodes found in {pred_dir}")
    results = {}
    names = list(methods) + list((externals or {}).keys())
    for name in names:
        errs, nees_l, per_ep = [], [], []
        mk = {k: [] for k in ("valid", "visible", "near_hit", "since_vis")}
        rec_hit, rec_occ, rej_rates = [], [], []
        for ep in episodes:
            if name in methods:
                x_hat, P, rej = methods[name](ep, hp.get(name, hp.get("_default", DEFAULT_HP)))
            else:
                x_hat, P = load_external_estimates(Path(externals[name]) / f"{ep.name}.npz", ep.T)
                rej = None
            e = M.step_errors(x_hat, ep.gt_xz)
            errs.append(e)
            nees_l.append(M.nees(x_hat, P, ep.gt_xz) if P is not None else np.full(ep.T, np.nan))
            m = masks_for(ep)
            for k in mk:
                mk[k].append(m[k])
            ok = ep.valid & ~np.isnan(e)
            per_ep.append(e[ok] ** 2)
            rec_hit.append(M.recovery_steps(e, ep.hit & ep.valid, thresh=1.0))
            rec_occ.append(M.recovery_steps(e, M.occlusion_end_events(ep.any_visible) & ep.valid, thresh=1.0))
            if rej is not None:
                rej_rates.append(M.hit_rejection_rate(rej & ep.valid, ep.hit & ep.valid))
        errs = np.concatenate(errs)
        nees_all = np.concatenate(nees_l)
        mk = {k: np.concatenate(v) for k, v in mk.items()}
        row = M.summarize(errs, mk, nees_all if not np.isnan(nees_all).all() else None)
        lo, hi = M.bootstrap_ci(per_ep)
        row["RMSE 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
        rh, ro = np.concatenate(rec_hit), np.concatenate(rec_occ)
        row["recover after hit (steps, median)"] = float(np.median(rh)) if len(rh) else np.nan
        row["recover after occlusion (steps, median)"] = float(np.median(ro)) if len(ro) else np.nan
        if rej_rates:
            row["% hits gate-rejected"] = float(np.nanmean(rej_rates))
        results[name] = dict(row=row, errs=errs, nees=nees_all, masks=mk)
    return results, episodes


def write_table(results, out):
    out.mkdir(parents=True, exist_ok=True)
    cols = list(next(iter(results.values()))["row"].keys())
    cols_all = sorted({c for r in results.values() for c in r["row"]}, key=lambda c: (c not in cols, cols.index(c) if c in cols else 0))
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| method | " + " | ".join(cols_all) + " |", "|" + "---|" * (len(cols_all) + 1)]
    csv = ["method," + ",".join(cols_all)]
    for name, r in results.items():
        vals = [fmt(r["row"].get(c, "")) for c in cols_all]
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
        csv.append(f'"{name}",' + ",".join(f'"{v}"' for v in vals))
    (out / "main_table.md").write_text("\n".join(lines) + "\n")
    (out / "main_table.csv").write_text("\n".join(csv) + "\n")
    (out / "per_step").mkdir(exist_ok=True)
    for name, r in results.items():
        np.savez(out / "per_step" / f"{name.replace(' ', '_').replace('/', '-')}.npz",
                 errs=r["errs"], nees=r["nees"], **r["masks"])
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--hp", help="json from sweeps.py")
    ap.add_argument("--external", action="append", default=[], help="Name=dir of <episode>.npz")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    hp = {"_default": dict(DEFAULT_HP)}
    if a.hp:  # {method name: {param: value}} from sweeps.py
        hp.update(json.loads(Path(a.hp).read_text()))
    externals = dict(e.split("=", 1) for e in a.external)
    results, _ = evaluate(a.pred, a.labels, a.split, hp, externals)
    write_table(results, Path(a.out))


if __name__ == "__main__":
    main()
