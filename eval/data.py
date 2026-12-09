"""Load one episode's ground truth + ViT predictions into a common format.

Everything downstream (filters, metrics, figures) only sees the Episode
object below, so when the real file formats are known, this is the ONLY
file that needs to change.

PREDICTIONS (confirmed, Jake's vit_predictions.zip, predictions/ep_XXX.npz):
  arrays (T, 4) per camera, NaN where the camera has no image:
    u, v, dist, var_u, var_v (px^2), var_logdist, p_visible,
    p_hit, var_glide, var_hit (m^2)
  xz (T, 4, 2)  puck position on the ice, metres
  q  (T,)       process noise per step (m^2): var_hit if a hit is likely, else var_glide

LABELS (confirmed, from the SharePoint data zip; only the small files are needed):
  <labels>/ep_XXX/state.npz    puck (T, 3) true x, y, z -> ice position = puck[:, [0, 2]]
  <labels>/ep_XXX/derived.npz  collision (T,) bool  hit / collision flag
                               e_valid   (T,) bool  step is usable (motion-model error defined)
  dt = 0.1 s per step, T = 750.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Episode:
    name: str
    gt_xz: np.ndarray      # (T, 2) true position
    hit: np.ndarray        # (T,) bool, collision / hit at step t
    valid: np.ndarray      # (T,) bool, step counts for evaluation
    reset: np.ndarray      # (T,) bool, score changed at step t
    meas_xz: np.ndarray    # (T, C, 2) per-camera ViT position (NaN if none)
    p_vis: np.ndarray      # (T, C) per-camera visibility prob (0 where no image)
    var_img: np.ndarray    # (T, C) dist^2 * mean(var_u, var_v): image-plane noise, scaled
                           #        to metres by r_scale (which absorbs 1/focal^2)
    var_depth: np.ndarray  # (T, C) dist^2 * var_logdist: depth noise in m^2
    p_hit: np.ndarray      # (T, C) per-camera probability of a hit next step
    q: np.ndarray          # (T,)   ViT process noise per step, m^2

    @property
    def T(self):
        return len(self.gt_xz)

    @property
    def any_visible(self):
        return np.nanmax(self.p_vis, axis=1) > 0.5


def episode_split(name: str) -> str:
    """Same split as perception: last digit 0-7 train, 8 val, 9 test."""
    digits = "".join(ch for ch in name if ch.isdigit())
    d = int(digits[-1])
    return "train" if d <= 7 else ("val" if d == 8 else "test")


def _load_predictions(path: Path):
    d = np.load(path, allow_pickle=False)
    dist2 = d["dist"] ** 2
    return dict(
        meas_xz=d["xz"].astype(float),
        p_vis=np.nan_to_num(d["p_visible"], nan=0.0),
        var_img=dist2 * (d["var_u"] + d["var_v"]) / 2,
        var_depth=dist2 * d["var_logdist"],
        p_hit=np.nan_to_num(d["p_hit"], nan=0.0),
        q=d["q"].astype(float),
    )


def _load_labels(ep_dir: Path):
    st = np.load(ep_dir / "state.npz", allow_pickle=False)
    de = np.load(ep_dir / "derived.npz", allow_pickle=False)
    gt = st["puck"][:, [0, 2]].astype(float)
    score = st["score"]
    reset = np.zeros(len(gt), bool)
    reset[1:] = np.any(score[1:] != score[:-1], axis=1)
    return gt, de["collision"].astype(bool), de["e_valid"].astype(bool), reset


def _mask_resets(valid, reset, any_visible):
    """After a goal (score change) the puck is reset to centre and is usually
    unseen for a while; drop those steps from scoring until a camera sees it."""
    valid = valid.copy()
    blind = False
    for t in range(len(valid)):
        if reset[t]:
            blind = True
        if blind and any_visible[t] and not reset[t]:
            blind = False
        if blind:
            valid[t] = False
    return valid


def load_episode(pred_dir, label_dir, name) -> Episode:
    pred_dir, label_dir = Path(pred_dir), Path(label_dir)
    pr = _load_predictions(pred_dir / f"{name}.npz")
    gt, hit, valid, reset = _load_labels(label_dir / name)
    T = min(len(gt), len(pr["q"]))
    pr = {k: v[:T] for k, v in pr.items()}
    valid = _mask_resets(valid[:T], reset[:T], pr["p_vis"].max(axis=1) > 0.5)
    return Episode(name, gt[:T], hit[:T], valid, reset[:T], **pr)


def list_episodes(pred_dir, split=None):
    names = sorted(p.stem for p in Path(pred_dir).glob("*.npz"))
    return [n for n in names if split is None or episode_split(n) == split]


def load_external_estimates(path: Path, T: int):
    """Estimates from another model (KalmanNet, GRU) saved as
    <dir>/<episode>.npz with x_hat (T,2) and optional P (T,2,2)."""
    d = np.load(path)
    x = d["x_hat"][:T].astype(float)
    P = d["P"][:T].astype(float) if "P" in d else None
    return x, P
