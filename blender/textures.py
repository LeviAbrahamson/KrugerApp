"""Render the camp's surface textures in Blender (Cycles) as seamless tiles.

Run:  python blender/textures.py assets/tex          (needs `pip install bpy OpenEXR pillow`)
      python blender/textures.py assets/tex thatch   (only some)
Writes assets/tex/1024/<name>_c.webp + _n.webp and the same at 512 for phones.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RNG, Batch, add_mesh, blob_noise, grid, pebble, prism, reset,  # noqa: E402
                    save_tile, setup_tile, tnoise, vcol_mat)
import bpy  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else 'assets/tex'
ONLY = set(sys.argv[2:])
TMP = '/tmp/blender_tile.exr'
RES = 1024


def hexc(h):
    h = h.lstrip('#')
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)  # to linear


def pick(cols, rng=RNG, jitter=0.12):
    c = hexc(cols[rng.integers(len(cols))])
    return np.clip(c * rng.uniform(1 - jitter, 1 + jitter), 0, 1)


def aniso(n, sx, sy, power=2.0, rng=RNG):
    """Periodic noise stretched: features sx cells wide along x and sy along y."""
    f = np.fft.fftfreq(n)
    kx, ky = f[None, :] * sx, f[:, None] * sy
    k = np.maximum(np.sqrt(kx ** 2 + ky ** 2), 1.0 / n * max(sx, sy) / 2)
    amp = k ** -power * np.exp(-(k * 1.0) ** 2 * 0.0)
    amp[0, 0] = 0
    a = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))))
    a -= a.min()
    return a / a.max()


def ramp(t, cols):
    """Colour ramp over 0..1 through hex colours (linear space)."""
    cs = np.array([hexc(c) for c in cols])
    x = np.clip(t, 0, 1) * (len(cs) - 1)
    i = np.minimum(x.astype(int), len(cs) - 2)
    f = (x - i)[..., None]
    return cs[i] * (1 - f) + cs[i + 1] * f


def image_mat(name, col, rough=0.8):
    """Material whose colour is a full-resolution image (col: h x w x 3, linear)."""
    n = col.shape[0]
    img = bpy.data.images.new(name, n, n, float_buffer=True)
    img.colorspace_settings.name = 'Linear Rec.709'
    px = np.ones((n, n, 4), np.float32)
    px[..., :3] = col[::-1]  # Blender images start at the bottom row
    img.pixels.foreach_set(px.ravel())
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    p = nt.nodes['Principled BSDF']
    t = nt.nodes.new('ShaderNodeTexImage')
    t.image = img
    t.interpolation = 'Closest'
    nt.links.new(t.outputs['Color'], p.inputs['Base Color'])
    p.inputs['Roughness'].default_value = rough
    return m


def heightfield(name, S, H, col, ao_k=0.6):
    """Displaced grid (one quad per output pixel) coloured by an image, rendered straight down."""
    reset()
    n = H.shape[0]
    setup_tile(S, n, samples=16)
    V, F, _ = grid(n, S, H[::-1], np.zeros((n, n, 3)))
    ob = add_mesh(name, V, F, None, image_mat(name, col))
    # UVs so pixel (i, j) of the image lands on quad (i, j)
    me = ob.data
    uv = me.uv_layers.new(name='UV')
    xy = V[:, :2] / S
    li = np.zeros(len(me.loops), np.int32)
    me.loops.foreach_get('vertex_index', li)
    uv.data.foreach_set('uv', xy[li].ravel())
    save_tile(TMP, OUT, name, ao_k=ao_k)


def base(S, n, H, col):
    V, F, C = grid(n, S, H[::-1], col[::-1])
    add_mesh('base', V, F, C, vcol_mat('base', .9))


def blade(b, x, y, h, w, lean, ang, col, segs=3):
    """A curved grass blade as a thin strip."""
    V, F = [], []
    dx, dy = np.cos(ang), np.sin(ang)
    px, py = -dy, dx
    for s in range(segs + 1):
        t = s / segs
        off = lean * h * t * t
        cx, cy, cz = x + dx * off, y + dy * off, h * t * (1 - 0.35 * lean * t)
        ww = w * (1 - t * 0.9)
        V += [[cx - px * ww / 2, cy - py * ww / 2, cz], [cx + px * ww / 2, cy + py * ww / 2, cz]]
    for s in range(segs):
        a = s * 2
        F.append([a, a + 1, a + 3, a + 2])
    b.add(np.array(V), np.array(F), col)


def leaf_litter(b, S, count, cols, size=(0.02, 0.05)):
    t = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    for _ in range(count):
        L = RNG.uniform(*size)
        a = RNG.random() * 6.283
        x, y = RNG.random(2) * S
        e = np.stack([np.cos(t) * L / 2, np.sin(t) * L / 5], -1)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        p = e @ R.T + [x, y]
        z = 0.004 + 0.004 * (np.cos(t) ** 2) + RNG.random() * 0.01
        V = np.column_stack([p, z])
        V = np.vstack([V, [x, y, z.mean() - 0.002]])
        F = np.array([[8, i, (i + 1) % 8] for i in range(8)])
        b.add(V, F, pick(cols, jitter=.2))


# ------------------------------------------------------------------ materials
def ground():
    """Dry bushveld floor: sandy granite soil, dry grass tufts, small stones and leaf litter (7 m tile)."""
    reset()
    S, n = 7.0, 256
    setup_tile(S, RES, samples=24)
    h = blob_noise(n, 6) * 0.03 + tnoise(n, 40) * 0.01
    tone = blob_noise(n, 5)
    col = ramp(tone * 0.8 + tnoise(n, 30) * 0.2, ['#8a7356', '#a48a68', '#b39d7c', '#9a8466'])
    base(S, n, h, col)
    b = Batch(S)
    grass = blob_noise(64, 4)
    straw = ['#c2ad74', '#b39b62', '#d1bd88', '#a48f5c', '#8f8452', '#c9b27d', '#7d7a4c']
    tries = 0
    k = 0
    while k < 2600 and tries < 20000:
        tries += 1
        x, y = RNG.random(2) * S
        if grass[int(y / S * 64) % 64, int(x / S * 64) % 64] < RNG.random() * 0.9:
            continue
        k += 1
        c = pick(straw, jitter=.15)
        for _ in range(RNG.integers(10, 22)):
            a = RNG.random() * 6.283
            r = RNG.random() * 0.04
            blade(b, x + np.cos(a) * r, y + np.sin(a) * r, RNG.uniform(.12, .42), .006, RNG.uniform(.4, 1.2), a, c * RNG.uniform(.85, 1.1))
    for _ in range(1800):
        V, F = pebble([*(RNG.random(2) * S), 0.003], RNG.uniform(.006, .03))
        b.add(V, F, pick(['#9d958c', '#b8ab97', '#7e766d', '#c4b8a5', '#8b6f5a']))
    leaf_litter(b, S, 2200, ['#7a5a35', '#9b7a4c', '#5e4a33', '#b09060'])
    b.build('scatter', vcol_mat('sc', .85))
    save_tile(TMP, OUT, 'ground', ao_k=0.8)


def lawn():
    """Short green lawn for the sports fields (3 m tile)."""
    reset()
    S, n = 3.0, 128
    setup_tile(S, RES, samples=20)
    base(S, n, blob_noise(n, 5) * 0.01, ramp(blob_noise(n, 4), ['#4a4a2c', '#5b5732']))
    b = Batch(S)
    greens = ['#5f7a3a', '#6e8a44', '#4f6a30', '#7f8f4c', '#8a8a50', '#65803c']
    patch = blob_noise(32, 3)
    for _ in range(26000):
        x, y = RNG.random(2) * S
        c = pick(greens, jitter=.15)
        if patch[int(y / S * 32) % 32, int(x / S * 32) % 32] < 0.3:
            c = c * 0.6 + hexc('#a89a62') * 0.4
        blade(b, x, y, RNG.uniform(.03, .07), .004, RNG.uniform(.2, .9), RNG.random() * 6.283, c, segs=2)
    b.build('blades', vcol_mat('bl', .8))
    save_tile(TMP, OUT, 'lawn', ao_k=0.7)


def gravel():
    """Gravel track: packed sandy soil with loose granite stones (2 m tile)."""
    reset()
    S, n = 2.0, 128
    setup_tile(S, RES, samples=24)
    base(S, n, blob_noise(n, 6) * 0.01, ramp(blob_noise(n, 6) * .7 + tnoise(n, 20) * .3, ['#9a8468', '#b29d80', '#a38e70']))
    b = Batch(S)
    cols = ['#b5ab9d', '#8f877d', '#cdbfa8', '#a3826a', '#6f6a64', '#d8ccb8', '#9b8b77']
    for _ in range(5200):
        r = RNG.uniform(.004, .022) if RNG.random() < .85 else RNG.uniform(.022, .04)
        V, F = pebble([*(RNG.random(2) * S), RNG.uniform(-.2, .3) * r], r, flat=RNG.uniform(.4, .8))
        b.add(V, F, pick(cols, jitter=.15))
    b.build('stones', vcol_mat('st', .75))
    save_tile(TMP, OUT, 'gravel', ao_k=0.85)


def tar():
    """Weathered tar road with embedded stone chips (3 m tile)."""
    reset()
    S, n = 3.0, 256
    setup_tile(S, RES, samples=20)
    tone = blob_noise(n, 5) * .6 + tnoise(n, 25) * .4
    base(S, n, tnoise(n, 30) * 0.002, ramp(tone, ['#2c2b29', '#3a3835', '#4a4743']))
    b = Batch(S)
    for _ in range(16000):
        r = RNG.uniform(.003, .009)
        V, F = pebble([*(RNG.random(2) * S), RNG.uniform(-.6, -.1) * r], r, flat=.5)
        b.add(V, F, pick(['#5d5a55', '#6f6a62', '#47443f', '#8a8378', '#3a3936'], jitter=.1))
    b.build('chips', vcol_mat('ch', .7))
    save_tile(TMP, OUT, 'tar', ao_k=0.6)


def thatch():
    """Weathered grass thatch: layered stalks running down the roof (0.9 m tile, stalks along v)."""
    reset()
    S, n = 0.9, 64
    setup_tile(S, RES, samples=24)
    base(S, n, np.zeros((n, n)), np.tile(hexc('#3b3024'), (n, n, 1)))
    b = Batch(S)
    cols = ['#8c7a5e', '#a08a64', '#77684f', '#b39c72', '#6a5c46', '#9a9282', '#857a66']
    rows = 9
    for _ in range(7000):
        x, y = RNG.random(2) * S
        L = RNG.uniform(.25, .55)
        # stalks lie in courses: the lower end of each sits proud of the roof
        course = (y / S * rows) % 1
        z0 = 0.004 + course * 0.03 + RNG.random() * 0.012
        p0 = np.array([x, y, z0])
        d = np.array([RNG.normal(0, .06), 1, -0.06 + RNG.normal(0, .01)])
        d /= np.linalg.norm(d)
        r = RNG.uniform(.0014, .0028)
        V, F = prism(p0 - d * L, p0, r * .6, r, 5)
        b.add(V, F, pick(cols, jitter=.18))
    b.build('stalks', vcol_mat('th', .9))
    save_tile(TMP, OUT, 'thatch', ao_k=0.9)


def plaster():
    """Bagged, painted plaster with a little grime (2 m tile)."""
    n = RES
    H = tnoise(n, 60, power=1.6) * 0.003 + blob_noise(n, 10) * 0.003
    t = blob_noise(n, 5) * .6 + tnoise(n, 120) * .4
    col = ramp(t, ['#d9ccb4', '#e6dcc8', '#efe7d6', '#e2d6bf'])
    grime = np.clip(aniso(n, 2, 12) * 1.6 - .9, 0, 1)[..., None]
    col = col * (1 - .12 * grime)
    heightfield('plaster', 2.0, H, col, ao_k=.5)


def wood():
    """Dark stained hardwood with grain along x (1 m tile)."""
    n = RES
    g = aniso(n, 40, 1.2, power=1.8)
    lines = (np.sin(g * 60) * .5 + .5) ** 3
    H = lines * 0.0006 + aniso(n, 80, 3) * 0.0004
    col = ramp(g * .6 + lines * .4, ['#4a2e1a', '#5e3c22', '#6e4a2c', '#553520'])
    heightfield('wood', 1.0, H, col, ao_k=.4)


def deck():
    """Weathered timber deck: 8 boards with gaps, butt joints and screws (1.2 m tile, boards along x)."""
    n = RES
    S = 1.2
    yy, xx = np.mgrid[0:n, 0:n] / n
    board = np.floor(yy * 8).astype(int)
    fy = (yy * 8) % 1
    # butt joints at a random x for each board
    joint = RNG.random(8)
    fx = (xx - joint[board]) % 1
    edge = np.minimum(np.minimum(fy, 1 - fy) / .06, 1)
    edge = np.minimum(edge, np.minimum(np.minimum(fx, 1 - fx) * 8 / .2, 1))
    g = aniso(n, 60, 1.5, power=1.8)
    H = 0.004 * np.sqrt(np.clip(edge, 0, 1)) + 0.0006 * np.sin(g * 50) + aniso(n, 90, 2) * 0.0006
    H[(fy < .03) | (fy > .97)] = -0.01
    tone = np.array([RNG.uniform(.75, 1.15) for _ in range(8)])[board]
    col = ramp(g * .7 + blob_noise(n, 6) * .3, ['#5a4632', '#7a6247', '#8c745a', '#6a5440']) * tone[..., None]
    col[(fy < .03) | (fy > .97)] *= .2
    for i in range(8):  # screws near each joint
        for jx in (joint[i] + .02, joint[i] - .02):
            for jy in (.25, .75):
                cx, cy = (jx % 1) * n, (i + jy) / 8 * n
                m = (xx * n - cx) ** 2 + (yy * n - cy) ** 2 < 16
                col[m] = hexc('#4a4540')
                H[m] -= 0.001
    heightfield('deck', S, H, col, ao_k=.7)


def bark():
    """Rough grey-brown bark with vertical furrows (1 m tile, grain along v)."""
    n = RES
    f = aniso(n, 1.5, 14, power=1.7)
    furrow = np.clip((f - .35) * 2.5, 0, 1)
    H = furrow * 0.012 + aniso(n, 8, 40) * 0.003
    col = ramp(f * .7 + tnoise(n, 50) * .3, ['#2e261f', '#4d4033', '#6b5c4b', '#8a7b68'])
    lichen = np.clip(blob_noise(n, 8) * 2 - 1.5, 0, 1)[..., None] * .5
    col = col * (1 - lichen) + hexc('#9a9a7a') * lichen
    heightfield('bark', 1.0, H, col, ao_k=.8)


def stone():
    """Packed river-stone wall with mortar (1.5 m tile)."""
    n = RES
    S = 1.5
    pts = RNG.random((70, 2))
    yy, xx = np.mgrid[0:n, 0:n] / n
    d1 = np.full((n, n), 9.0)
    d2 = np.full((n, n), 9.0)
    idx = np.zeros((n, n), int)
    for i, (px, py) in enumerate(pts):
        dx = np.abs(xx - px)
        dx = np.minimum(dx, 1 - dx)
        dy = np.abs(yy - py)
        dy = np.minimum(dy, 1 - dy)
        d = np.sqrt(dx ** 2 + dy ** 2)
        m = d < d1
        d2 = np.where(m, d1, np.minimum(d2, d))
        idx = np.where(m, i, idx)
        d1 = np.where(m, d, d1)
    e = d2 - d1
    dome = np.sqrt(np.clip(e / .05, 0, 1))
    H = dome * 0.03 + tnoise(n, 60) * 0.003
    mortar = e < .008
    tones = np.array([pick(['#8a8178', '#a39a8e', '#6e665e', '#b5a48e', '#7d6e5f', '#9b9184'], jitter=.15) for _ in pts])
    col = tones[idx] * (0.85 + 0.3 * tnoise(n, 30))[..., None]
    col[mortar] = hexc('#b8ab96')
    H[mortar] = 0.002
    heightfield('stone', S, H, col, ao_k=.85)


def tile():
    """Terracotta floor tiles, 4 x 4 per tile, with grout (1.6 m tile)."""
    n = RES
    yy, xx = np.mgrid[0:n, 0:n] / n
    fx, fy = (xx * 4) % 1, (yy * 4) % 1
    e = np.minimum(np.minimum(fx, 1 - fx), np.minimum(fy, 1 - fy))
    grout = e < .012
    H = np.sqrt(np.clip((e - .012) / .02, 0, 1)) * 0.003 + tnoise(n, 50) * 0.0006
    ti = (np.floor(yy * 4) * 4 + np.floor(xx * 4)).astype(int)
    tones = np.array([pick(['#9a5a3c', '#a8664a', '#8c4f35', '#b07050'], jitter=.1) for _ in range(16)])
    col = tones[ti] * (0.85 + 0.3 * blob_noise(n, 30))[..., None]
    col[grout] = hexc('#9c8f7e')
    heightfield('tile', 1.6, H, col, ao_k=.6)


def canvas():
    """Tent canvas weave (1 m tile)."""
    n = RES
    yy, xx = np.mgrid[0:n, 0:n] / n
    k = 128
    wx = np.sin(xx * k * 2 * np.pi)
    wy = np.sin(yy * k * 2 * np.pi)
    H = (np.abs(wx) * (wy > 0) + np.abs(wy) * (wy <= 0)) * 0.0004 + blob_noise(n, 8) * 0.002
    col = ramp(blob_noise(n, 6) * .7 + tnoise(n, 100) * .3, ['#a8946c', '#c2ae86', '#b39f78'])
    heightfield('canvas', 1.0, H, col, ao_k=.5)


ALL = [ground, lawn, gravel, tar, thatch, plaster, wood, deck, bark, stone, tile, canvas]
for fn in ALL:
    if ONLY and fn.__name__ not in ONLY:
        continue
    print('== rendering', fn.__name__, flush=True)
    fn()
