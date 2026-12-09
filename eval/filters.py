"""Kalman-filter baselines run on the frozen ViT outputs.

State s = [x, z, vx, vz] on the ice, constant-velocity motion, dt = 1 step.
Each visible camera gives a 2D position measurement; cameras are fused by
sequential updates.

These exist so evaluation does not have to wait on anyone, and so every
method is scored by the same code. If Hemachandra's gated KF is ready, save
its estimates and score them via data.load_external_estimates instead.
"""
import warnings
import numpy as np
warnings.filterwarnings("ignore", "All-NaN slice")

F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
# white-noise-acceleration process noise for dt = 1
G = np.array([[0.5, 0], [0, 0.5], [1, 0], [0, 1]], float)
Q_UNIT = G @ G.T
GATE = 9.0  # proposal: reject if squared Mahalanobis distance > 9 (3 sigma)
RINK_X, RINK_Z = 46.0, 66.0  # clamp estimates to the rink (|x| <= 46, |z| <= 66 m)


def run_kf(ep, r_mode="vit", q_mode="vit", r_fixed=1e-2, r_scale=1e-4, r_floor=1e-3,
           q_fixed=1e-3, q_scale=4.0, q_hit=1e-1, hit_thresh=0.5,
           vis_thresh=0.5, gate=GATE, reinit_after=10, coast_max=10, return_rejects=False):
    """One gated constant-velocity Kalman filter with two switches (proposal Sec. 7).

    r_mode  'fixed' -> R = r_fixed * I
            'vit'   -> R = (r_scale * var_img + var_depth + r_floor) * I  (ViT measurement noise)
    q_mode  'fixed'  -> Q = q_fixed * Q_UNIT
            'vit'    -> Q = q_scale * q_t * Q_UNIT   (ViT q, m^2; Q_UNIT's position
                        block is 0.25, so q_scale ~4 makes position variance = q)
            'switch' -> q_hit if ViT p_hit (max over seeing cameras) > hit_thresh else q_fixed
            'oracle' -> q_hit within 1 step of a TRUE hit, else q_fixed (upper bound)
    gate    Mahalanobis threshold (proposal: 9, i.e. 3 sigma); None = no gate
    reinit_after  restart the track at the measurement after this many
            consecutive steps where every visible reading was gated out
            (track lost, e.g. puck reset to centre after a goal). None = never.
    Returns x_hat (T,2), P_xz (T,2,2) [, rejected (T,) bool]
    """
    T, C = ep.p_vis.shape
    x_hat = np.full((T, 2), np.nan)
    P_out = np.full((T, 2, 2), np.nan)
    rejected = np.zeros(T, bool)
    s, P = None, None
    lost_run = 0
    blind_run = 0

    seen = ep.p_vis > vis_thresh
    q_vit = np.nan_to_num(ep.q, nan=0.0)
    p_hit = np.where(seen, ep.p_hit, 0.0).max(axis=1)
    true_hit = np.convolve(ep.hit.astype(float), np.ones(3), "same") > 0

    for t in range(T):
        if getattr(ep, "reset", None) is not None and ep.reset[t]:
            s, P = None, None  # goal: puck goes back to centre, restart the track
        if s is not None:  # predict
            if q_mode == "fixed":
                q = q_fixed
            elif q_mode == "vit":
                q = max(q_scale * q_vit[t], 1e-8)
            elif q_mode == "switch":
                q = q_hit if p_hit[t] > hit_thresh else q_fixed
            elif q_mode == "oracle":
                q = q_hit if true_hit[t] else q_fixed
            else:
                raise ValueError(q_mode)
            s = F @ s
            P = F @ P @ F.T + q * Q_UNIT
        n_used = n_seen = 0
        last_z = None
        for c in range(C):  # sequential update, one camera at a time
            if not seen[t, c] or np.any(np.isnan(ep.meas_xz[t, c])):
                continue
            z = ep.meas_xz[t, c]
            n_seen += 1
            last_z = z
            r = r_fixed if r_mode == "fixed" else r_scale * ep.var_img[t, c] + ep.var_depth[t, c] + r_floor
            R = r * np.eye(2)
            if s is None:
                s = np.array([z[0], z[1], 0, 0], float)
                P = np.diag([r, r, 1.0, 1.0])
                continue
            y = z - H @ s
            S = H @ P @ H.T + R
            if gate is not None and y @ np.linalg.solve(S, y) > gate:
                rejected[t] = True
                continue
            K = P @ H.T @ np.linalg.inv(S)
            s = s + K @ y
            P = (np.eye(4) - K @ H) @ P
            n_used += 1
        if n_seen and not n_used and s is not None:
            lost_run += 1
            if reinit_after is not None and lost_run >= reinit_after:
                s = np.array([last_z[0], last_z[1], 0, 0], float)
                P = np.diag([r, r, 1.0, 1.0])
                lost_run = 0
        elif n_used:
            lost_run = 0
        blind_run = 0 if n_seen else blind_run + 1
        if s is not None and coast_max is not None and blind_run >= coast_max:
            s[2:] = 0.0  # stop coasting on a stale velocity
        if s is not None:
            s[0] = np.clip(s[0], -RINK_X, RINK_X)
            s[1] = np.clip(s[1], -RINK_Z, RINK_Z)
            x_hat[t] = s[:2]
            P_out[t] = P[:2, :2]
    return (x_hat, P_out, rejected) if return_rejects else (x_hat, P_out)


def vit_only(ep, vis_thresh=0.5):
    """No filter: inverse-variance average of visible cameras, hold last value."""
    T = ep.T
    out = np.full((T, 2), np.nan)
    last = None
    for t in range(T):
        if getattr(ep, "reset", None) is not None and ep.reset[t]:
            last = None
        m = (ep.p_vis[t] > vis_thresh) & ~np.isnan(ep.meas_xz[t, :, 0])
        if m.any():
            w = 1.0 / np.maximum(ep.var_img[t, m], 1e-9)
            last = (ep.meas_xz[t, m] * w[:, None]).sum(0) / w.sum()
        if last is not None:
            out[t] = last
    return out, None, None


# Proposal Sec. 7: one filter, two switches, plus references.
# Hyper-parameters come from sweeps.py on the VAL split, never on test.
def _kf(r_mode, q_mode):
    return lambda ep, hp: run_kf(ep, r_mode=r_mode, q_mode=q_mode, return_rejects=True, **hp)

METHODS = {
    "ViT only (no filter)": lambda ep, hp: vit_only(ep),
    "Classic KF (R fixed, Q fixed)": _kf("fixed", "fixed"),
    "Backprop-KF style (R ViT, Q fixed)": _kf("vit", "fixed"),
    "Ablation (R fixed, Q ViT)": _kf("fixed", "vit"),
    "Ours (R ViT, Q ViT)": _kf("vit", "vit"),
    "Ours, switch Q (R ViT, Q switch)": _kf("vit", "switch"),
    "Oracle Q (R ViT, Q true hits)": _kf("vit", "oracle"),
}

DEFAULT_HP = dict(r_fixed=1e-2, r_scale=1e-4, r_floor=1e-3, q_fixed=1e-3,
                  q_scale=4.0, q_hit=1e-1, hit_thresh=0.5)
