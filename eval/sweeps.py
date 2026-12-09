"""Hyper-parameter sweeps on the VAL split (episodes ending in 8).

  python -m eval.sweeps --pred vit_predictions --labels data/labels --out results

Every filter configuration gets its OWN best settings (a fair comparison:
the classic KF is tuned as hard as ours). Writes:
  sweep_<method>.csv   val RMSE for every grid point (for the appendix / heat maps)
  sweep_gate.csv       gate threshold sensitivity for "Ours"
  sweep_vis.csv        visibility threshold sensitivity for "Ours"
  best_hp.json         {method: params} consumed by run_eval.py
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np

from eval.data import list_episodes, load_episode
from eval.filters import run_kf, DEFAULT_HP
from eval import metrics as M


def score(episodes, **kw):
    sq = []
    for ep in episodes:
        x, _ = run_kf(ep, **kw)
        e = M.step_errors(x, ep.gt_xz)
        ok = ep.valid & ~np.isnan(e)
        sq.append(e[ok] ** 2)
    return float(np.sqrt(np.mean(np.concatenate(sq))))


def grid(episodes, out, tag, base, axes):
    """axes: {param: values}. Returns best param dict."""
    keys = list(axes)
    rows = []
    for vals in itertools.product(*axes.values()):
        hp = dict(base, **dict(zip(keys, vals)))
        rows.append((*vals, score(episodes, **hp)))
    (out / f"sweep_{tag}.csv").write_text(
        ",".join(keys + ["rmse"]) + "\n" + "\n".join(",".join(f"{v:g}" for v in r) for r in rows) + "\n")
    best = min(rows, key=lambda r: r[-1])
    print(f"{tag:10s} best {dict(zip(keys, best[:-1]))} val RMSE {best[-1]:.4f}")
    return dict(base, **dict(zip(keys, best[:-1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=7, help="grid points per axis")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    eps = [load_episode(a.pred, a.labels, n) for n in list_episodes(a.pred, "val")]
    print(f"{len(eps)} val episodes")
    n = a.n
    Qf, Rf = np.logspace(-4, 2, n), np.logspace(-4, 2, n)
    Rs, Qs = np.logspace(-5, 1, n), np.logspace(0, 4, n)

    hp = {}
    hp["Classic KF (R fixed, Q fixed)"] = grid(eps, out, "classic", dict(DEFAULT_HP, r_mode="fixed", q_mode="fixed"),
                                               {"q_fixed": Qf, "r_fixed": Rf})
    hp["Backprop-KF style (R ViT, Q fixed)"] = grid(eps, out, "backprop", dict(DEFAULT_HP, r_mode="vit", q_mode="fixed"),
                                                    {"q_fixed": Qf, "r_scale": Rs})
    hp["Ablation (R fixed, Q ViT)"] = grid(eps, out, "ablation", dict(DEFAULT_HP, r_mode="fixed", q_mode="vit"),
                                           {"q_scale": Qs, "r_fixed": Rf})
    hp["Ours (R ViT, Q ViT)"] = grid(eps, out, "ours", dict(DEFAULT_HP, r_mode="vit", q_mode="vit"),
                                     {"q_scale": Qs, "r_scale": Rs})
    b = hp["Backprop-KF style (R ViT, Q fixed)"]
    hp["Ours, switch Q (R ViT, Q switch)"] = grid(eps, out, "switch", dict(b, q_mode="switch"),
                                                  {"q_hit": b["q_fixed"] * np.logspace(0, 5, n),
                                                   "hit_thresh": [0.1, 0.2, 0.3, 0.5, 0.7]})
    hp["Oracle Q (R ViT, Q true hits)"] = grid(eps, out, "oracle", dict(b, q_mode="oracle"),
                                               {"q_hit": b["q_fixed"] * np.logspace(0, 5, n)})

    ours = hp["Ours (R ViT, Q ViT)"]
    grid(eps, out, "gate", ours, {"gate": [4.0, 6.0, 9.0, 16.0, 25.0, 1e9]})
    grid(eps, out, "vis", ours, {"vis_thresh": [0.1, 0.3, 0.5, 0.7, 0.9]})

    # strip the mode keys; run_eval's METHODS sets them
    clean = {k: {p: v for p, v in d.items() if p not in ("r_mode", "q_mode")} for k, d in hp.items()}
    (out / "best_hp.json").write_text(json.dumps(clean, indent=2, default=float))
    print("wrote", out / "best_hp.json")


if __name__ == "__main__":
    main()
