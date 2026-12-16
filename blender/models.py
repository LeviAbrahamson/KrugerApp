"""Model the camp's trees, bush, and the game-drive vehicle in Blender and export glTF (GLB).

Run:  python blender/models.py assets/models assets/tex
Writes:
  models/trees.glb   umbrella thorn and round-crown (marula) trees, each in a near (LOD0)
                     and far (LOD1) version, plus a bush. Trunk base at the origin, 1 unit = 1 m.
  models/car.glb     open-sided game-drive 4x4. Front faces -Z in three.js.
  tex/leaves.webp    leaf atlas (left half thorn tree, right half broad leaves), rendered in Cycles.
Materials are left plain and named; the page puts its own textures on them by name.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RNG, add_mesh, prism, read_exr, reset, setup_tile, to_srgb, vcol_mat  # noqa: E402
from PIL import Image  # noqa: E402
import bpy  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else 'assets/models'
TEX = sys.argv[2] if len(sys.argv) > 2 else 'assets/tex'
os.makedirs(OUT, exist_ok=True)


def hexc(h):
    h = h.lstrip('#')
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ------------------------------------------------------------------ leaf atlas
def leaf_atlas():
    """Two foliage sprays rendered from above on a transparent background."""
    reset()
    S = 2.0  # 2 m x 1 m: left square = thorn tree spray, right square = broad leaves
    sc = setup_tile(S, 1024, samples=24, transparent=True)
    sc.render.resolution_y = 512
    sc.camera.location = (1.0, 0.5, 5)
    V, F, C = [], [], []

    def put(v, f, c):
        f = np.asarray(f)
        if f.shape[1] == 4:
            f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
        F.append(np.asarray(f) + sum(len(x) for x in V))
        V.append(np.asarray(v, float))
        C.append(np.broadcast_to(c, (len(v), 3)))

    def ellipse(cx, cy, cz, L, W, ang, col, n=7):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        e = np.stack([np.cos(t) * L / 2, np.sin(t) * W / 2], -1)
        R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        p = e @ R.T + [cx, cy]
        z = cz + 0.004 * np.cos(t) ** 2
        put(np.vstack([np.column_stack([p, z]), [cx, cy, cz + .002]]), [[n, i, (i + 1) % n] for i in range(n)], col)

    # thorn tree: twigs fanning out from the middle, each with feathery pairs of tiny leaflets
    greens = ['#4f5e2c', '#5d6b33', '#6b7539', '#46532a', '#738040']
    for k in range(46):
        a = RNG.random() * 6.283
        st = RNG.random() * .12
        L = RNG.uniform(.18, .42)
        x0, y0 = .5 + math.cos(a + 1) * st, .5 + math.sin(a + 1) * st
        x1, y1 = x0 + math.cos(a) * L, y0 + math.sin(a) * L
        z = .02 + RNG.random() * .03
        v, f = prism([x0, y0, z], [x1, y1, z + .01], .0035, .0012, 4)
        put(v, f, hexc('#4a3626'))
        for t in np.arange(.12, 1, .045 / L):
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            for side in (-1, 1):
                pa = a + side * (1.1 + RNG.normal(0, .2))
                pl = RNG.uniform(.035, .07)
                col = hexc(greens[RNG.integers(5)]) * RNG.uniform(.8, 1.2)
                for u in np.linspace(.15, 1, 7):
                    qx, qy = px + math.cos(pa) * pl * u, py + math.sin(pa) * pl * u
                    ellipse(qx, qy, z + .012 + RNG.random() * .006, .014, .0065, pa + 1.57 + RNG.normal(0, .3), col, 5)
        for t in np.linspace(.2, .9, 3):  # white thorns
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            v, f = prism([px, py, z], [px + math.cos(a + 2) * .03, py + math.sin(a + 2) * .03, z], .0015, .0003, 3)
            put(v, f, hexc('#e8e2d0'))
    # broad leaves (marula style): compound leaves of oval leaflets
    greens = ['#3f5a26', '#4e6a2e', '#5b7634', '#365022', '#64803a']
    for k in range(30):
        a = k / 30 * 6.283 + RNG.normal(0, .2)
        L = RNG.uniform(.2, .43)
        x0, y0 = 1.5, .5
        x1, y1 = x0 + math.cos(a) * L, y0 + math.sin(a) * L
        v, f = prism([x0, y0, .02], [x1, y1, .03], .005, .002, 4)
        put(v, f, hexc('#5a4632'))
        for t in np.linspace(.3, 1, 5):
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            for side in (-1, 1):
                pa = a + side * (.9 + RNG.normal(0, .2))
                col = hexc(greens[RNG.integers(5)]) * RNG.uniform(.8, 1.2)
                ellipse(px + math.cos(pa) * .045, py + math.sin(pa) * .045, .04 + RNG.random() * .02, .085, .04, pa, col, 9)
        ellipse(x1 + math.cos(a) * .04, y1 + math.sin(a) * .04, .05, .085, .04, a, hexc(greens[0]), 9)
    add_mesh('spray', np.concatenate(V), np.concatenate(F), np.concatenate(C), vcol_mat('leaf', .7))
    sc.render.filepath = '/tmp/leaves.exr'
    bpy.ops.render.render(write_still=True)
    ch = read_exr('/tmp/leaves.exr')
    dc = ch['Diffuse Color'][..., :3]
    ao = ch['Ambient Occlusion'][..., :1]
    al = ch['Combined'][..., 3:4]
    rgb = to_srgb(dc * (.45 + .55 * ao) * 1.05)
    # bleed colour into transparent pixels so mipmaps don't fringe
    from PIL import ImageFilter
    im = Image.fromarray((np.concatenate([rgb, al], -1).clip(0, 1) * 255 + .5).astype(np.uint8), 'RGBA')
    bg = Image.fromarray((rgb * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(6))
    base = Image.composite(im.convert('RGB'), bg, im.split()[3])
    base.putalpha(im.split()[3])
    os.makedirs(TEX, exist_ok=True)
    base.save(os.path.join(TEX, 'leaves.webp'), quality=88)
    base.resize((512, 256), Image.LANCZOS).save(os.path.join(TEX, 'leaves_512.webp'), quality=88)


# ------------------------------------------------------------------ mesh builder with UVs
class Part:
    def __init__(self):
        self.V, self.F, self.U, self.N = [], [], [], 0

    def add(self, V, F, U):
        self.V.append(np.asarray(V, float))
        self.F.append(np.asarray(F) + self.N)
        self.U.append(np.asarray(U, float))
        self.N += len(V)

    def build(self, name, mat, smooth=True, normals_from=None):
        if not self.V:
            return None
        V = np.concatenate(self.V)
        U = np.concatenate(self.U)
        Fs = self.F
        tris = []
        for F in Fs:
            if F.shape[1] == 3:
                tris.append(F)
            else:
                tris.append(np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]))
        F = np.concatenate(tris)
        ob = add_mesh(name, V, F, None, mat, smooth)
        me = ob.data
        uv = me.uv_layers.new(name='UV')
        li = np.zeros(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', li)
        uv.data.foreach_set('uv', U[li].ravel().astype(np.float32))
        return ob


def limb(part, p0, p1, r0, r1, sides=6, v0=0.0):
    """Tapered branch with bark UVs (u around, v along in metres). Returns v at the end."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    d /= L
    a = np.cross(d, [0, 0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.array([1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    t = np.linspace(0, 2 * np.pi, sides + 1)
    ring = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
    V = np.concatenate([p0 + ring * r0, p1 + ring * r1])
    n = sides + 1
    F = [[i, i + 1, n + i + 1, n + i] for i in range(sides)]
    circ = 2 * np.pi * max(r0, .05)
    u = t / (2 * np.pi) * max(1, round(circ / .5))
    U = np.concatenate([np.column_stack([u, np.full(n, v0)]), np.column_stack([u, np.full(n, v0 + L)])])
    part.add(V, F, U)
    return v0 + L


def card(part, c, size, normal, twist, half):
    """A square leaf card centred on c, facing `normal`; half 0 = thorn spray, 1 = broad leaves."""
    nrm = np.asarray(normal, float)
    nrm /= np.linalg.norm(nrm)
    a = np.cross(nrm, [0, 0, 1.0])
    if np.linalg.norm(a) < 1e-3:
        a = np.array([1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(nrm, a)
    ca, sa = math.cos(twist), math.sin(twist)
    a, b = a * ca + b * sa, -a * sa + b * ca
    h = size / 2
    V = [c - a * h - b * h, c + a * h - b * h, c + a * h + b * h, c - a * h + b * h]
    u0 = half * 0.5
    U = [[u0, 0], [u0 + .5, 0], [u0 + .5, 1], [u0, 1]]
    part.add(V, [[0, 1, 2, 3]], U)


def plain(name, color, rough=.8, metal=0.0):
    m = bpy.data.materials.new(name)
    p = m.node_tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (*hexc(color), 1)
    p.inputs['Roughness'].default_value = rough
    p.inputs['Metallic'].default_value = metal
    return m


# ------------------------------------------------------------------ trees
def umbrella(bark, leaf, lod, name):
    """Umbrella thorn: short trunk forking into spreading limbs under a flat, layered crown."""
    tr, lv = Part(), Part()
    rng = np.random.default_rng(3)
    H = 3.0
    fork = np.array([0.05, 0, 1.7])
    v = limb(tr, [0, 0, 0], fork, .2, .14, 7 if lod == 0 else 5)
    limbs = 4 if lod == 0 else 3
    tips = []
    for i in range(limbs):
        a = i / limbs * 6.283 + rng.normal(0, .3)
        mid = fork + [math.cos(a) * .9, math.sin(a) * .9, 1.0]
        end = fork + [math.cos(a) * 2.0, math.sin(a) * 2.0, 1.75]
        limb(tr, fork, mid, .12, .08, 6 if lod == 0 else 4, v)
        if lod == 0:
            limb(tr, mid, end, .08, .03, 5, v + 1)
            for j in range(3):  # twigs into the crown
                b = a + rng.normal(0, .7)
                t0 = mid + (end - mid) * rng.uniform(.2, .8)
                t1 = t0 + [math.cos(b) * .8, math.sin(b) * .8, .45]
                limb(tr, t0, t1, .03, .012, 4, v)
                tips.append(t1)
        tips.append(end)
    tr = tr.build(name + '_bark', bark)
    if lod == 0:
        # layered flat crown: overlapping near-horizontal cards in two tiers
        for tier, (z, R, n) in enumerate([(H + .55, 3.0, 60), (H + .85, 2.4, 44), (H + .3, 2.0, 22)]):
            for k in range(n):
                r = R * math.sqrt(rng.random())
                a = rng.random() * 6.283
                c = np.array([math.cos(a) * r, math.sin(a) * r, z + rng.normal(0, .08) - (r / R) ** 2 * .35])
                tilt = np.array([math.cos(a), math.sin(a), 0]) * (r / R) * .5
                card(lv, c, rng.uniform(1.1, 1.6), [0, 0, 1] + tilt + rng.normal(0, .12, 3), rng.random() * 6.283, 0)
        # a few upright cards round the rim so the crown has an edge from the side
        for k in range(26):
            a = k / 26 * 6.283 + rng.normal(0, .1)
            r = 2.7 + rng.normal(0, .2)
            c = np.array([math.cos(a) * r, math.sin(a) * r, H + .35])
            card(lv, c, 1.1, [math.cos(a), math.sin(a), .6], rng.random() * 6.283, 0)
    else:
        for k in range(7):
            a = k / 7 * 6.283
            r = 0 if k == 0 else 1.8
            c = np.array([math.cos(a) * r, math.sin(a) * r, H + .55 - (r / 3) ** 2 * .3])
            card(lv, c, 3.4 if k == 0 else 2.6, [math.cos(a) * .3 * (k > 0), math.sin(a) * .3 * (k > 0), 1], k, 0)
        for k in range(5):
            a = k / 5 * 6.283
            card(lv, np.array([math.cos(a) * 2.4, math.sin(a) * 2.4, H + .35]), 1.8, [math.cos(a), math.sin(a), .4], k, 0)
    lv = lv.build(name + '_leaves', leaf)
    return tr, lv


def roundtree(bark, leaf, lod, name):
    """Round-crowned tree (marula / jackalberry): straight trunk, dome of broad leaves."""
    tr, lv = Part(), Part()
    rng = np.random.default_rng(5)
    H = 2.4
    top = np.array([0, 0.05, H])
    v = limb(tr, [0, 0, 0], top, .24, .17, 8 if lod == 0 else 5)
    for i in range(5 if lod == 0 else 3):
        a = i / 5 * 6.283 + rng.normal(0, .3)
        end = top + [math.cos(a) * 1.3, math.sin(a) * 1.3, 1.5 + rng.random() * .5]
        limb(tr, top, end, .12, .04, 6 if lod == 0 else 4, v)
        if lod == 0:
            for j in range(2):
                b = a + rng.normal(0, .8)
                t0 = top + (end - top) * rng.uniform(.4, .9)
                limb(tr, t0, t0 + [math.cos(b) * .7, math.sin(b) * .7, .6], .04, .015, 4, v)
    tr = tr.build(name + '_bark', bark)
    C = np.array([0, 0, H + 1.6])
    R = np.array([2.3, 2.3, 1.7])
    n = 150 if lod == 0 else 14
    for k in range(n):
        # points spread over the upper part of an ellipsoid shell, a little inside it
        z = rng.uniform(-.45, 1) if lod == 0 else (k / n) * 1.3 - .3
        a = rng.random() * 6.283 if lod == 0 else k * 2.4
        rr = math.sqrt(max(0, 1 - z * z))
        d = np.array([math.cos(a) * rr, math.sin(a) * rr, z])
        depth = rng.uniform(.65, 1.0) if lod == 0 else .8
        c = C + d * R * depth
        card(lv, c, rng.uniform(1.0, 1.5) if lod == 0 else 2.6, d + rng.normal(0, .3, 3), rng.random() * 6.283, 1)
    lv = lv.build(name + '_leaves', leaf)
    return tr, lv


def bush(leaf, name):
    lv = Part()
    rng = np.random.default_rng(9)
    for k in range(14):
        a = rng.random() * 6.283
        z = rng.uniform(.25, .8)
        r = rng.uniform(0, .5)
        c = np.array([math.cos(a) * r, math.sin(a) * r, z])
        card(lv, c, rng.uniform(.7, 1.0), [math.cos(a), math.sin(a), 1.2] + rng.normal(0, .3, 3), rng.random() * 6.283, k % 2)
    return lv.build(name, leaf)


def export(path, objs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_apply=True,
                              export_materials='EXPORT', export_image_format='NONE', export_yup=True,
                              export_normals=True, export_texcoords=True, export_attributes=False)


def trees():
    reset()
    bark = plain('bark', '#6b5c4b', .95)
    leaf = plain('leaves', '#ffffff', .8)
    objs = []
    for lod in (0, 1):
        for fn, key in ((umbrella, 'thorn'), (roundtree, 'marula')):
            objs += [o for o in fn(bark, leaf, lod, f'{key}{lod}') if o]
    objs.append(bush(leaf, 'bush'))
    for o in objs:
        print(o.name, len(o.data.polygons), 'faces')
    export(os.path.join(OUT, 'trees.glb'), objs)


# ------------------------------------------------------------------ vehicle
def car():
    """Open-sided game-drive 4x4 (generic, unbranded). Blender +Y = front."""
    reset()
    paint = plain('paint', '#c9bfa6', .45, .2)
    dark = plain('trim', '#232323', .6)
    canvasM = plain('canvas', '#b6a37c', .95)
    seatM = plain('seat', '#4a3b2c', .7)
    glass = plain('glass', '#1f2a30', .05, .3)
    chrome = plain('chrome', '#c9ccd0', .2, 1.0)
    tyre = plain('tyre', '#1a1a1a', .9)
    head = plain('headlight', '#fff8e0', .1)
    tail = plain('taillight', '#a01010', .3)
    objs = []

    def boxm(name, size, loc, mat, bevel=.03, segs=2, parent=None):
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        o = bpy.context.active_object
        o.name = name
        o.scale = size
        bpy.ops.object.transform_apply(scale=True)
        if bevel:
            m = o.modifiers.new('b', 'BEVEL')
            m.width = bevel
            m.segments = segs
            m.limit_method = 'ANGLE'
            bpy.ops.object.modifier_apply(modifier='b')
        o.data.materials.append(mat)
        bpy.ops.object.shade_auto_smooth(angle=0.6)
        objs.append(o)
        return o

    def cyl(name, r, depth, loc, rot, mat, verts=20, bevel=0):
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=depth, vertices=verts, location=loc, rotation=rot)
        o = bpy.context.active_object
        o.name = name
        if bevel:
            m = o.modifiers.new('b', 'BEVEL')
            m.width = bevel
            m.segments = 2
            bpy.ops.object.modifier_apply(modifier='b')
        o.data.materials.append(mat)
        bpy.ops.object.shade_auto_smooth(angle=0.6)
        objs.append(o)
        return o

    # chassis and bonnet (low, solid part)
    boxm('body_lower', (1.86, 4.5, .5), (0, 0, .78), paint, .06)
    boxm('bonnet', (1.78, 1.45, .3), (0, 1.45, 1.15), paint, .08)
    boxm('grille', (1.5, .05, .42), (0, 2.27, .95), dark, .01)
    for sx in (-1, 1):
        boxm(f'fender_{sx}', (.22, 1.2, .2), (sx * .93, 1.45, .98), paint, .06)
        boxm(f'fender_r_{sx}', (.22, 1.2, .2), (sx * .93, -1.45, .98), paint, .06)
        boxm(f'step_{sx}', (.18, 1.6, .05), (sx * .98, 0, .5), dark, .01)
    boxm('bumper_f', (1.95, .2, .2), (0, 2.33, .58), dark, .04)
    boxm('bumper_r', (1.95, .2, .2), (0, -2.33, .58), dark, .04)
    # bull bar
    for sx in (-.55, .55):
        cyl('bar', .035, .55, (sx, 2.45, .85), (0, 0, 0), chrome, 8)
    cyl('bar_top', .035, 1.3, (0, 2.45, 1.12), (0, math.pi / 2, 0), chrome, 8)
    # cab: windscreen frame and canvas roof over tiered seats (the cabin parts hide in the driver seat)
    boxm('cabin_dash', (1.7, .4, .25), (0, .68, 1.17), dark, .03)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, .78, 1.58), rotation=(math.radians(-14), 0, 0))
    ws = bpy.context.active_object
    ws.name = 'cabin_windscreen'
    ws.scale = (1.66, .62, 1)
    bpy.ops.object.transform_apply(scale=True)
    ws.data.materials.append(glass)
    objs.append(ws)
    boxm('cabin_ws_frame', (1.74, .06, .06), (0, .86, 1.9), dark, .01)
    for sx in (-1, 1):
        cyl(f'cabin_pillar_{sx}', .03, .75, (sx * .85, .8, 1.55), (math.radians(-14), 0, 0), dark, 8)
    # roll bars and roof
    for y in (.75, -.55, -1.95):
        for sx in (-1, 1):
            cyl('cabin_post', .03, 1.15, (sx * .86, y, 1.6), (0, 0, 0), dark, 8)
    boxm('cabin_roof', (1.86, 2.95, .05), (0, -.6, 2.2), canvasM, .02)
    for y in (.75, -1.95):
        cyl('cabin_bow', .03, 1.72, (0, y, 2.15), (0, math.pi / 2, 0), dark, 8)
    # seats: driver row and two raised rows behind
    for i, (y, z) in enumerate(((.15, 1.05), (-.75, 1.25), (-1.65, 1.45))):
        boxm(f'seat{i}', (1.62, .5, .12), (0, y, z), seatM, .04)
        boxm(f'seatback{i}', (1.62, .1, .5), (0, y - .26, z + .28), seatM, .04)
        boxm(f'tier{i}', (1.7, .6, .06), (0, y, z - .35), dark, .01)
    boxm('wheel', (.38, .05, .38), (-.42, .45, 1.45), dark, .02)  # steering wheel
    # spare wheel and lights
    cyl('spare', .38, .27, (0, -2.5, 1.0), (math.pi / 2, 0, 0), tyre, 22, .05)
    for sx in (-.62, .62):
        cyl('headlamp', .11, .05, (sx, 2.3, 1.05), (math.pi / 2, 0, 0), head, 16)
        boxm('taillamp', (.22, .04, .12), (sx, -2.31, .85), tail, .01)
    # snorkel
    cyl('snorkel', .05, .9, (.9, 1.0, 1.5), (0, 0, 0), dark, 8)
    # wheels: tyre + rim, as separate objects so the page can spin and steer them
    wheels = []
    for nm, (x, y) in (('wheel_FL', (-.9, 1.45)), ('wheel_FR', (.9, 1.45)), ('wheel_RL', (-.9, -1.45)), ('wheel_RR', (.9, -1.45))):
        t = cyl(nm, .4, .3, (0, 0, 0), (0, math.pi / 2, 0), tyre, 24, .06)
        rim = cyl(nm + '_rim', .25, .31, (0, 0, 0), (0, math.pi / 2, 0), chrome, 16)
        for o in (t, rim):
            bpy.ops.object.select_all(action='DESELECT')
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.transform_apply(rotation=True)
        rim.parent = t
        t.location = (x, y, .4)
        wheels.append(t)
    for o in objs:
        o.select_set(True)
    export(os.path.join(OUT, 'car.glb'), objs)


what = set(sys.argv[3:]) or {'leaves', 'trees', 'car'}
if 'leaves' in what:
    leaf_atlas()
if 'trees' in what:
    trees()
if 'car' in what:
    car()
