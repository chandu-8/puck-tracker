import pystk2 as pystk, numpy as np
from PIL import Image, ImageDraw
from camera_utils import *

gfx = pystk.GraphicsConfig.sd()
gfx.screen_width, gfx.screen_height = 1280, 720        # -> 640x480 frames on Retina
pystk.init(gfx)

pc = pystk.PlayerConfig
cfg = pystk.RaceConfig(track="icy_soccer_field",
                       mode=pystk.RaceConfig.RaceMode.SOCCER, num_kart=4)
cfg.players.pop()
for team in (0, 0, 1, 1):
    p = pc(controller=pc.Controller.AI_CONTROL, team=team)
    p.camera_mode = pc.CameraMode.ON
    cfg.players.append(p)
cfg.overlay = False

SAVE_STEPS = (80, 240, 280)
MARGIN = 0.3                                           # metres of slack, tune by eye


race = pystk.Race(cfg)
race.start()
state = pystk.WorldState()
for step in range(15000):
    race.step()
    state.update()
    if step < 80 or step % 40:
        continue

    puck = np.array(state.soccer.ball.location, dtype=np.float32)
    r = 0.5 * float(np.max(np.array(state.soccer.ball.size, dtype=np.float32)))
    print(f"--- step {step}")

    for i, p in enumerate(state.players):
        if p.camera is None or p.render_index < 0:
            continue
        rd = race.render_data[p.render_index]
        img = np.array(rd.image)
        H, W = img.shape[:2]
        P, V = cam_matrices(p.camera)
        if step == 80 and i == 0:
            print("  P[2,2], P[2,3], P[3,2] =", P[2, 2], P[2, 3], P[3, 2])

        u, v, dist_puck, in_frame, in_front = project(puck, P, V, W, H)

        if not in_front:
            print(f"  player {i}: behind camera")
            continue
        if not in_frame:
            print(f"  player {i}: out of frame")
            continue

        depth = np.array(rd.depth)
        frac_vis, visible, r_px = puck_visibility(depth, u, v, dist_puck, P, W)

        print(f"  player {i}: puck {dist_puck:6.2f} m | radius {r_px:5.1f} px | "
              f"visible frac {frac_vis:.2f} -> {'VISIBLE' if visible else 'OCCLUDED'}")

        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        col = (0, 255, 0) if visible else (255, 0, 0)
        d.ellipse([u - 10, v - 10, u + 10, v + 10], outline=col, width=3)
        im.save(f"images/vis_s{step}_p{i}.png")
race.stop()
del race
pystk.clean()