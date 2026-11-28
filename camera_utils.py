import numpy as np

def linear_dist(d, P):
    """Depth-buffer value (0..1) -> distance along the viewing direction, metres.
    Works for left- and right-handed projections (sign taken from P[3,2])."""
    z_ndc = 2.0 * d - 1.0
    z_view = P[2, 3] / (z_ndc * P[3, 2] - P[2, 2])
    return z_view * P[3, 2]


def cam_matrices(camera):
    P = np.array(camera.projection, dtype=np.float32).reshape(4, 4).T
    V = np.array(camera.view, dtype=np.float32).reshape(4, 4).T
    return P, V


def project(p_world, P, V, W, H):
    """Project a 3D world point into one camera's image.

    Returns (u, v, dist, in_frame, in_front):
      u, v      pixel coordinates (NaN if the point is behind the camera)
      dist      distance along the viewing direction in metres (negative = behind)
      in_frame  True if the point is in front of the camera and inside the image
      in_front  True if the point is in front of the camera
    """
    cam_coords = V @ np.append(p_world, 1.0)
    dist = float(cam_coords[2] * P[3, 2])          # forward distance, sign-corrected
    in_front = dist > 0

    if not in_front:
        return np.nan, np.nan, dist, False, False

    clip_coords = P @ cam_coords
    ndc = clip_coords[:2] / clip_coords[3]          # new array; clip_coords unchanged
    u = (ndc[0] + 1) / 2 * W
    v = (1 - ndc[1]) / 2 * H
    in_frame = bool(0 <= u < W and 0 <= v < H)

    return float(u), float(v), dist, in_frame, in_front


def puck_visibility(depth, u, v, dist, P, W, front=0.85, margin=0.3):
    """Is the puck at pixel (u, v), `dist` metres away, visible or hidden behind something?

    Returns (frac_vis, visible, r_px):
      frac_vis  fraction of sampled pixels whose surface is not in front of the puck
      visible   True if most of the puck's centre region is unobstructed and it's >= 2 px
      r_px      puck radius on screen in pixels
    """
    f_px = P[0, 0] * W / 2                  # focal length in pixels
    r_px = f_px * front / dist              # on-screen radius
    h = int(np.clip(0.5 * r_px, 1, 6))      # sample the central region only
    ui, vi = int(u), int(v)
    patch = depth[max(vi - h, 0):vi + h + 1, max(ui - h, 0):ui + h + 1]
    dist_buf = linear_dist(patch, P)
    frac_vis = float(np.mean(dist_buf >= dist - front - margin))
    visible = bool(frac_vis > 0.3 and r_px >= 2)
    return frac_vis, visible, float(r_px)
