"""Tracking metrics. All errors are Euclidean distance on the ice (x, z), metres."""
import numpy as np

CHI2_2D_95 = 5.991


def step_errors(x_hat, gt):
    return np.linalg.norm(x_hat - gt, axis=1)


def near_hit_mask(hit, before=5, after=15):
    """Steps within [-before, +after] of any hit / collision."""
    m = np.zeros_like(hit, dtype=bool)
    for t in np.flatnonzero(hit):
        m[max(t - before, 0):t + after + 1] = True
    return m


def steps_since_visible(any_visible):
    """0 when some camera sees the puck, then 1, 2, ... while it is occluded."""
    out = np.zeros(len(any_visible), int)
    run = 0
    for t, v in enumerate(any_visible):
        run = 0 if v else run + 1
        out[t] = run
    return out


def nees(x_hat, P, gt):
    """Normalised estimation error squared. For a consistent 2D filter mean = 2."""
    e = x_hat - gt
    out = np.full(len(e), np.nan)
    ok = ~np.isnan(e).any(1) & ~np.isnan(P).any((1, 2))
    out[ok] = np.einsum("ti,tij,tj->t", e[ok], np.linalg.inv(P[ok]), e[ok])
    return out


def rmse(err):
    err = err[~np.isnan(err)]
    return float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan


def summarize(errs, masks, nees_vals=None, lost_m=2.0):
    """errs/masks are concatenated over all test episodes."""
    ev = masks["valid"]
    row = {
        "RMSE all": rmse(errs[ev]),
        "RMSE visible": rmse(errs[ev & masks["visible"]]),
        "RMSE occluded": rmse(errs[ev & ~masks["visible"]]),
        "RMSE near hit": rmse(errs[ev & masks["near_hit"]]),
        "RMSE far from hit": rmse(errs[ev & ~masks["near_hit"]]),
        "median": float(np.nanmedian(errs[ev])),
        "p95": float(np.nanpercentile(errs[ev], 95)),
        f"lost % (> {lost_m} m)": float(100 * np.nanmean(errs[ev] > lost_m)),
    }
    if nees_vals is not None:
        n = nees_vals[ev]
        n = n[~np.isnan(n)]
        row["mean NEES (ideal 2)"] = float(np.mean(n))
        row["95% coverage (ideal 95)"] = float(100 * np.mean(n < CHI2_2D_95))
    return row


def bootstrap_ci(per_episode_sq_err, n_boot=1000, seed=0):
    """95% CI of RMSE by resampling whole episodes.
    per_episode_sq_err: list of arrays of squared errors (valid steps only)."""
    rng = np.random.default_rng(seed)
    k = len(per_episode_sq_err)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, k, k)
        stats.append(np.sqrt(np.mean(np.concatenate([per_episode_sq_err[i] for i in idx]))))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def recovery_steps(err, events, thresh=0.5, horizon=60):
    """For each event (hit, end of occlusion, ...): steps until the error is
    back under `thresh` metres. Censored at `horizon` if it never recovers."""
    out = []
    for t in np.flatnonzero(events):
        seg = err[t:t + horizon]
        if len(seg) < horizon or np.isnan(seg).all():
            continue
        below = np.flatnonzero(seg < thresh)
        out.append(int(below[0]) if len(below) else horizon)
    return np.array(out)


def occlusion_end_events(any_visible):
    """Step where the puck becomes visible again after being hidden."""
    v = np.asarray(any_visible, bool)
    ev = np.zeros(len(v), bool)
    ev[1:] = v[1:] & ~v[:-1]
    return ev


def hit_rejection_rate(rejected, hit, after=5):
    """% of true hits where the filter's gate rejected a reading in the next
    `after` steps: the direct test of hypotheses 1 and 2."""
    hits = np.flatnonzero(hit)
    if not len(hits):
        return np.nan
    return float(100 * np.mean([rejected[t:t + after + 1].any() for t in hits]))
