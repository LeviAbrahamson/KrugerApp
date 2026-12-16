"""Shared helpers for the Blender asset scripts (run with the `bpy` module, Blender 5.x).

Every texture here is a real Blender (Cycles) render: geometry is built from numpy
arrays, placed on a tile that repeats seamlessly, and rendered straight down with an
orthographic camera. The render passes give the colour (diffuse colour x ambient
occlusion) and the surface normals, which become the normal map.
"""
import math
import os

import bpy
import numpy as np
import OpenEXR
from PIL import Image

RNG = np.random.default_rng(7)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


# ---------- tileable noise (made periodic with an FFT, so it wraps exactly) ----------
def tnoise(n, scale, rng=RNG, power=2.0):
    """Periodic fractal noise on an n x n grid. scale = size of the biggest features (in cells)."""
    f = np.fft.fftfreq(n)
    k = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    k = np.maximum(k, 1 / scale)  # nothing bigger than `scale`
    amp = k ** -power
    amp[0, 0] = 0
    a = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))))
    a -= a.min()
    return a / a.max()


def blob_noise(n, cells, rng=RNG):
    """Smooth periodic noise with features about n/cells wide."""
    f = np.fft.fftfreq(n) * n
    k = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    amp = np.exp(-(k / cells) ** 2)
    amp[0, 0] = 0
    a = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))))
    a -= a.min()
    return a / a.max()


# ---------- meshes from numpy ----------
def add_mesh(name, V, F, col=None, mat=None, smooth=True):
    """V: (n,3) floats, F: (m,k) ints (all faces the same size), col: (n,3) per-vertex colours."""
    me = bpy.data.meshes.new(name)
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int32)
    k = F.shape[1]
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', V.ravel())
    me.loops.add(F.size)
    me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set('loop_start', np.arange(0, F.size, k, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate()
    if smooth:
        me.shade_smooth()
    if col is not None:
        a = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
        c4 = np.ones((len(V), 4), np.float32)
        c4[:, :3] = col
        a.data.foreach_set('color', c4.ravel())
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if mat:
        me.materials.append(mat)
    return ob


def vcol_mat(name='vc', rough=0.8, sss=0.0, alpha_attr=False):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    p = nt.nodes['Principled BSDF']
    at = nt.nodes.new('ShaderNodeAttribute')
    at.attribute_name = 'Col'
    nt.links.new(at.outputs['Color'], p.inputs['Base Color'])
    p.inputs['Roughness'].default_value = rough
    return m


def grid(n, size, h, col):
    """A displaced n x n grid covering [0,size]^2 (n cells; the last row/column repeats the first)."""
    xs = np.linspace(0, size, n + 1)
    X, Y = np.meshgrid(xs, xs)
    H = np.pad(h, ((0, 1), (0, 1)), mode='wrap')
    C = np.pad(col, ((0, 1), (0, 1), (0, 0)), mode='wrap')
    V = np.stack([X, Y, H], -1).reshape(-1, 3)
    i = np.arange(n)
    a = (i[:, None] * (n + 1) + i[None, :]).ravel()
    F = np.stack([a, a + 1, a + n + 2, a + n + 1], -1)
    return V, F, C.reshape(-1, 3)


# ---------- small primitives (returns V, F) ----------
def prism(p0, p1, r0, r1, sides=5):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    d /= L
    a = np.cross(d, [0, 0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(d, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    t = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
    V = np.concatenate([p0 + ring * r0, p1 + ring * r1])
    F = [[i, (i + 1) % sides, sides + (i + 1) % sides, sides + i] for i in range(sides)]
    return V, np.array(F)


_ICO = None


def ico():
    global _ICO
    if _ICO is None:
        import bmesh as B
        bm = B.new()
        B.ops.create_icosphere(bm, subdivisions=2, radius=1)
        V = np.array([v.co[:] for v in bm.verts])
        F = np.array([[v.index for v in f.verts] for f in bm.faces])
        bm.free()
        _ICO = (V, F)
    return _ICO


def pebble(c, r, rng=RNG, flat=0.55):
    V, F = ico()
    V = V.copy()
    # lumpy: random low-frequency squash
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    V = V * (1 + 0.18 * np.sin(V @ ax * 2.3 + rng.random() * 6))[:, None]
    V *= r * np.array([rng.uniform(.8, 1.25), rng.uniform(.7, 1.1), flat * rng.uniform(.7, 1.3)])
    th = rng.random() * 6.283
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    return V @ R.T + c, F


class Batch:
    """Collects many small meshes into one object, with wrap-around copies for tiling."""

    def __init__(self, S):
        self.S, self.V, self.F, self.C, self.n = S, [], [], [], 0

    def add(self, V, F, col, wrap=True):
        V = np.asarray(V, float)
        offs = [(0, 0)]
        if wrap:
            lo, hi = V[:, :2].min(0), V[:, :2].max(0)
            offs = [(dx, dy) for dx in (-self.S, 0, self.S) for dy in (-self.S, 0, self.S)
                    if hi[0] + dx > 0 and lo[0] + dx < self.S and hi[1] + dy > 0 and lo[1] + dy < self.S]
        for dx, dy in offs:
            self.V.append(V + [dx, dy, 0])
            self.F.append(np.asarray(F) + self.n)
            self.C.append(np.broadcast_to(np.asarray(col, float), (len(V), 3)) if np.ndim(col) == 1 else col)
            self.n += len(V)

    def build(self, name, mat):
        if not self.V:
            return
        # faces may differ in size: split by face size
        by = {}
        for F in self.F:
            by.setdefault(F.shape[1], []).append(F)
        V = np.concatenate(self.V)
        C = np.concatenate(self.C)
        for k, Fs in by.items():
            add_mesh(f'{name}{k}', V, np.concatenate(Fs), C, mat)


# ---------- render a tile straight down ----------
def setup_tile(S, res, samples=24, transparent=False, z=5.0):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 2
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.film_transparent = transparent
    sc.render.filter_size = 1.2
    cam = bpy.data.cameras.new('cam')
    cam.type = 'ORTHO'
    cam.ortho_scale = S
    cam.clip_end = 100
    co = bpy.data.objects.new('cam', cam)
    sc.collection.objects.link(co)
    co.location = (S / 2, S / 2, z)
    sc.camera = co
    w = bpy.data.worlds.new('w')
    sc.world = w
    w.node_tree.nodes['Background'].inputs[1].default_value = 1.0
    w.light_settings.distance = S * 0.04
    vl = sc.view_layers[0]
    vl.use_pass_diffuse_color = True
    vl.use_pass_normal = True
    vl.use_pass_ambient_occlusion = True
    sc.render.image_settings.media_type = 'MULTI_LAYER_IMAGE'
    sc.render.image_settings.file_format = 'OPEN_EXR_MULTILAYER'
    sc.render.image_settings.color_depth = '16'
    return sc


def read_exr(path):
    """{pass name: (h, w, c) array} from a multilayer EXR (one part per pass)."""
    out = {}
    with OpenEXR.File(path) as f:
        for p in f.parts:
            chans = [np.asarray(c.pixels, np.float32) for c in p.channels.values()]
            a = chans[0] if len(chans) == 1 else np.stack(chans, -1)
            if a.ndim == 2:
                a = a[..., None]
            out[p.name().split('.', 1)[-1]] = a
    return out


def render_passes(tmp):
    sc = bpy.context.scene
    sc.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    return read_exr(tmp)


def to_srgb(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def save_rgb(a, path, q=86):
    Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(path, quality=q)


def save_tile(tmp, out, name, ao_k=0.75, sizes=(1024, 512), tint=(1, 1, 1), gain=1.0, alpha=False):
    """Render, then write <name>_c.webp (colour) and <name>_n.webp (normal map) at each size."""
    ch = render_passes(tmp)
    dc = ch['Diffuse Color'][..., :3]
    ao = ch['Ambient Occlusion'][..., 0]
    nm = ch['Normal'][..., :3]
    col = dc * (1 - ao_k + ao_k * ao)[..., None] * np.array(tint) * gain
    col = to_srgb(col)
    n = nm / np.maximum(np.linalg.norm(nm, axis=-1, keepdims=True), 1e-6)
    n[..., 2] = np.maximum(n[..., 2], 0.05)
    nimg = n * 0.5 + 0.5
    for s_ in sizes:
        d = os.path.join(out, str(s_))
        os.makedirs(d, exist_ok=True)
        for suf, a in (('c', col), ('n', nimg)):
            im = Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))
            if im.width != s_:
                im = im.resize((s_, s_), Image.LANCZOS)
            im.save(os.path.join(d, f'{name}_{suf}.webp'), quality=82 if suf == 'c' else 88, method=6)
    return ch
