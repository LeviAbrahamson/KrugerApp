"""Render the four sky panoramas with Blender's physical sky (Cycles).

Run:  python blender/sky.py assets/sky
Each sky is rendered with the sun in the middle column (u = 0.5); the page turns the
panorama so the sun sits at the mood's compass bearing. Pixels hold linear
radiance / 4 (sRGB encoded), so the page multiplies by 4 and tone maps like the scene. Writes <mood>.jpg (1024 x 512)
and sky.json with the brightness scale of each one.
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_exr, reset, to_srgb  # noqa: E402
from PIL import Image  # noqa: E402
import bpy  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else 'assets/sky'
os.makedirs(OUT, exist_ok=True)
# sun elevation (degrees) and haze for each lighting mood; matches MOODS in rooms3d.html
MOODS = {'morning': (14, 1.6), 'midday': (68, 1.3), 'sunset': (2, 3.0), 'night': (-9, 1.0)}
meta = {}
for mood, (el, haze) in MOODS.items():
    reset()
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 4
    sc.render.resolution_x, sc.render.resolution_y = 1024, 512
    sc.render.image_settings.media_type = 'MULTI_LAYER_IMAGE'
    sc.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    w = bpy.data.worlds.new('sky')
    sc.world = w
    nt = w.node_tree
    nt.nodes.clear()
    sky = nt.nodes.new('ShaderNodeTexSky')
    sky.sky_type = 'MULTIPLE_SCATTERING'
    sky.sun_disc = False
    sky.sun_elevation = math.radians(el)
    sky.sun_rotation = 0
    sky.altitude = 300  # Lowveld, about 300 m above sea level
    sky.aerosol_density = haze
    sky.air_density = 1.0
    sky.ozone_density = 1.0
    bg = nt.nodes.new('ShaderNodeBackground')
    out = nt.nodes.new('ShaderNodeOutputWorld')
    nt.links.new(sky.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])
    cam = bpy.data.cameras.new('pano')
    cam.type = 'PANO'
    cam.panorama_type = 'EQUIRECTANGULAR'
    co = bpy.data.objects.new('pano', cam)
    sc.collection.objects.link(co)
    co.rotation_euler = (math.pi / 2, 0, 0)
    sc.camera = co
    tmp = f'/tmp/sky_{mood}.exr'
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    a = read_exr(tmp)['Combined'][..., :3]
    # scale so the sky away from the sun, 30-60 degrees up, sits at a mid-tone;
    # the glow round the sun is allowed to clip
    H, W = a.shape[:2]
    band = a[int(H * (0.5 - 60 / 180)): int(H * (0.5 - 30 / 180))]
    away = np.concatenate([band[:, : W // 4], band[:, 3 * W // 4:]], 1)
    k = float(away.mean() / 0.2)
    a = a / k
    # below the horizon: fade to a warm dusty ground colour so reflections are not black
    h = a.shape[0]
    rows = np.arange(h)[:, None, None]
    below = np.clip((rows - h / 2) / (h * 0.04), 0, 1)
    ground = a[h // 2 - 2: h // 2].mean((0, 1)) * np.array([.55, .48, .38])
    a = a * (1 - below) + ground * below
    fog = a[int(H * (0.5 - 2 / 180))].mean(0)  # sky colour just above the horizon
    # stored as linear / 4 in sRGB, so values up to 4 survive; the page multiplies by 4
    Image.fromarray((to_srgb(a / 4) * 255 + .5).astype(np.uint8)).save(os.path.join(OUT, f'{mood}.jpg'), quality=90)
    meta[mood] = {'scale': k, 'elevation': el, 'fog': [round(float(x), 4) for x in fog]}
    print(mood, 'scale', k, flush=True)
json.dump(meta, open(os.path.join(OUT, 'sky.json'), 'w'), indent=1)
