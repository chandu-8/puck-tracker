"""Synthetic episodes in the assumed format, so the whole eval pipeline can be
tested before the real data arrives.  python -m eval.make_fake_data --out fake"""
import argparse
from pathlib import Path
import numpy as np


def episode(rng, T=600, C=4):
    pos, vel = np.zeros(2), rng.normal(0, 0.2, 2)
    gt, hit = np.zeros((T, 2)), np.zeros(T, bool)
    for t in range(T):
        if rng.random() < 0.02:            # a kart hits the puck
            vel = rng.normal(0, 0.4, 2); hit[t] = True
        vel *= 0.995
        pos = pos + vel
        for k, lim in ((0, 20), (1, 30)):  # bounce off walls
            if abs(pos[k]) > lim:
                vel[k] *= -1; pos[k] = np.clip(pos[k], -lim, lim); hit[t] = True
        gt[t] = pos
    shape = (T, C)
    xz = np.full((T, C, 2), np.nan)
    out = {k: np.full(shape, np.nan) for k in
           ("u", "v", "dist", "var_u", "var_v", "var_logdist", "p_visible", "p_hit", "var_glide", "var_hit")}
    soon = np.roll(np.convolve(hit, np.ones(3), "same") > 0, -1)
    for c in range(C):
        vis = rng.random(T) > 0.3
        vis &= np.convolve(rng.random(T) > 0.97, np.ones(25), "same") == 0  # occlusion runs
        dist = rng.uniform(3, 25, T)
        var = rng.uniform(0.2, 2, T)
        noise = rng.normal(0, 1, (T, 2)) * (dist * np.sqrt(var) / 300)[:, None]
        xz[:, c] = np.where(vis[:, None], gt + noise, np.nan)
        out["dist"][:, c] = dist; out["var_u"][:, c] = var; out["var_v"][:, c] = var
        out["var_logdist"][:, c] = 2e-4
        out["p_visible"][:, c] = np.where(vis, rng.uniform(0.7, 1, T), rng.uniform(0, 0.3, T))
        out["p_hit"][:, c] = np.clip(0.7 * soon + rng.uniform(0, 0.3, T), 0, 1)
        out["var_glide"][:, c] = 2e-4; out["var_hit"][:, c] = 0.3
    out["xz"] = xz
    out["q"] = np.where(np.nanmax(out["p_hit"], 1) > 0.5, 0.3, 2e-4)
    valid = np.ones(T, bool); valid[:20] = False
    return out, dict(puck_xz=gt, hit=hit, valid=valid)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="fake"); ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    pd, ld = Path(a.out) / "vit_predictions", Path(a.out) / "labels"
    pd.mkdir(parents=True, exist_ok=True); ld.mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        pred, lab = episode(rng)
        name = f"ep_{i:03d}"
        np.savez(pd / f"{name}.npz", **pred)
        (ld / name).mkdir(exist_ok=True)
        T = len(lab["puck_xz"])
        puck3 = np.stack([lab["puck_xz"][:, 0], np.full(T, 0.37), lab["puck_xz"][:, 1]], 1)
        np.savez(ld / name / "state.npz", puck=puck3, score=np.zeros((T, 2), int))
        np.savez(ld / name / "derived.npz", collision=lab["hit"], e_valid=lab["valid"])
    print("wrote", a.n, "episodes to", a.out)


if __name__ == "__main__":
    main()
