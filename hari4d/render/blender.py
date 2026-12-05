"""Blender (Cycles) frames of one panel of the result videos, in the look of the paper's figures: the body and the
object on white with a soft floor shadow (a shadow catcher: the shadow is in the alpha channel), lit by a key and a fill
area light that stay in the levelled frame of the input camera. The scene is built once; each frame moves the vertices
and the camera (and, in the close-up, the lights and the floor with the target).
Usage: python -m hari4d.render.blender OUT_DIR {ours,closeup} (writes OUT_DIR/render/frames/<panel>/<frame>.png)"""
import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from hari4d.render.views import CLOSEUP_WIDTH, HEIGHT, load, posed_object

SAMPLES = 96
BODY_COLOR = (0.4494, 0.5564, 0.7383)   # linear RGB: the figures' (0.42, 0.52, 0.69) x 1.07 (Blender 4.5 is darker)
OBJECT_COLOR = (0.92, 0.60, 0.30)    # linear RGB, for an object without vertex colours
FLIP = np.diag([1.0, -1.0, -1.0])    # OpenCV camera axes -> Blender's (y up, looking along -z)

# Principled BSDF inputs: the figure materials of Blender 3.5 as Blender 4 converts them
PRINCIPLED = {'Metallic': 0.0, 'Roughness': 0.4, 'IOR': 1.45, 'Alpha': 1.0, 'Specular IOR Level': 0.3,
              'Specular Tint': (1.0, 1.0, 1.0, 1.0), 'Anisotropic': 0.0, 'Anisotropic Rotation': 0.0,
              'Sheen Weight': 0.0, 'Sheen Roughness': 0.5, 'Sheen Tint': (1.0, 1.0, 1.0, 1.0), 'Coat Weight': 0.0,
              'Coat Roughness': 0.0, 'Coat IOR': 1.5, 'Transmission Weight': 0.0, 'Emission Strength': 0.0}
BODY = dict(PRINCIPLED, **{'Roughness': 0.55, 'Specular IOR Level': 0.35, 'Sheen Weight': 0.02})
OBJECT = dict(PRINCIPLED, **{'Roughness': 0.3, 'Specular IOR Level': 0.5, 'Coat Weight': 0.15, 'Coat Roughness': 0.08})
FLOOR = dict(PRINCIPLED, Roughness=1.0)

# Square area lights aimed at the target: (direction from it, distance m, size m, power W, shadows). The powers are
# the figures' Blender 3.5 values times pi / 4, as Blender 4 converts them.
LIGHTS = {'key': ((-1.2, 3.19, 1.2), 5.75, 0.9, 119.025 * math.pi / 4, True),
          'fill': ((2.5, 1.0, 1.0), 5.0, 5.0, 23.805 * math.pi / 4, False)}
EXPOSURE = -0.1


class World:
    """Input camera frame (OpenCV) -> Blender's world, whose y axis is the ground's up (y = height above the camera)."""

    def __init__(self, up):
        n = FLIP @ (up / np.linalg.norm(up))
        v = np.cross(n, [0.0, 1.0, 0.0])
        s, c = np.linalg.norm(v), n[1]
        L = np.eye(3)
        if s > 1e-9:   # the rotation that takes n to +y
            V = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            L = np.eye(3) + V + V @ V * ((1 - c) / s ** 2)
        self.A = L @ FLIP

    def __call__(self, X):
        return np.asarray(X, np.float64) @ self.A.T


def quaternion(M):
    return np.roll(Rotation.from_matrix(M).as_quat(), 1)   # (w, x, y, z)


# ---------------------------------------------------------------------------------------------------- the scene
def setup(size):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'CUDA'
    prefs.refresh_devices()
    if not any(d.type == 'CUDA' for d in prefs.devices):
        raise SystemExit('Blender found no CUDA device')
    for d in prefs.devices:
        d.use = d.type == 'CUDA'
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    c = sc.cycles
    c.device = 'GPU'
    c.samples = SAMPLES
    c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples = True, 0.01, 0
    c.use_denoising, c.denoiser, c.denoising_use_gpu = True, 'OPENIMAGEDENOISE', True
    c.denoising_input_passes, c.denoising_prefilter = 'RGB_ALBEDO_NORMAL', 'ACCURATE'
    c.pixel_filter_type, c.filter_width = 'BLACKMAN_HARRIS', 1.5
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces = 12, 4, 4, 12
    c.transparent_max_bounces, c.volume_bounces = 8, 0
    c.sample_clamp_direct, c.sample_clamp_indirect, c.seed = 0.0, 10.0, 0
    sc.view_layers[0].cycles.use_denoising = True
    sc.render.use_persistent_data = True
    sc.render.threads_mode, sc.render.threads = 'FIXED', min(8, os.cpu_count() or 1)   # two panels render at once
    sc.render.film_transparent = True
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = size[0], size[1], 100
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = 'PNG', 'RGBA'
    sc.render.image_settings.color_depth = '8'
    sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = 'Standard', 'None', EXPOSURE
    sc.world = bpy.data.worlds.new('world')
    sc.world.use_nodes = True
    nodes = sc.world.node_tree.nodes
    bg = next(n for n in nodes if n.type == 'BACKGROUND')
    bg.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs['Strength'].default_value = 1.0


def material(name, values, color=None):
    """A Principled BSDF material whose base colour is a linear RGB colour, or the mesh's colour attribute (None)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes['Principled BSDF']
    bsdf.distribution = 'GGX'
    for k, v in values.items():
        bsdf.inputs[k].default_value = v
    if color is None:
        node = nt.nodes.new('ShaderNodeVertexColor')
        node.layer_name = ''   # the render colour attribute
    else:
        node = nt.nodes.new('ShaderNodeRGB')
        node.outputs['Color'].default_value = (*color, 1.0)
    nt.links.new(bsdf.inputs['Base Color'], node.outputs['Color'])
    return m


def add_mesh(name, V, F, mat):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set('co', np.asarray(V, np.float32).ravel())
    me.loops.add(F.size)
    me.loops.foreach_set('vertex_index', np.asarray(F, np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    me.materials.append(mat)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def add_body(V, F, subdiv):
    ob = add_mesh('body', V, F, material('body', BODY, BODY_COLOR))
    md = ob.modifiers.new('subdivision', 'SUBSURF')
    md.levels = md.render_levels = subdiv
    return ob


def add_object(V, F, colors):
    """The object with its own vertex colours (sRGB bytes), or in OBJECT_COLOR when it has none."""
    if not len(colors):
        return add_mesh('object', V, F, material('object', OBJECT, OBJECT_COLOR))
    ob = add_mesh('object', V, F, material('object', OBJECT))
    me = ob.data
    attr = me.color_attributes.new(name='color', type='BYTE_COLOR', domain='CORNER')
    loops = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get('vertex_index', loops)
    rgba = np.concatenate([colors / 255.0, np.ones((len(colors), 1))], 1)[loops]
    attr.data.foreach_set('color_srgb', rgba.astype(np.float32).ravel())
    me.color_attributes.active_color = attr
    me.color_attributes.render_color_index = me.color_attributes.active_color_index
    return ob


def set_vertices(ob, V):
    ob.data.vertices.foreach_set('co', np.asarray(V, np.float32).ravel())
    ob.data.update()


def add_floor():
    """A 40 m shadow-catcher plane (its pose is set by place_lights)."""
    bpy.ops.mesh.primitive_plane_add(size=40.0)
    ob = bpy.context.object
    ob.name = 'floor'
    ob.is_shadow_catcher = True
    ob.visible_glossy = ob.visible_diffuse = ob.visible_transmission = ob.visible_volume_scatter = False
    ob.rotation_euler = (-math.pi / 2, 0.0, 0.0)   # its normal along +y, the world's up
    ob.data.materials.append(material('floor', FLOOR, (1.0, 1.0, 1.0)))
    return ob


def add_lights():
    lights = {}
    for name, (direction, dist, size, power, shadow) in LIGHTS.items():
        light = bpy.data.lights.new(name, 'AREA')
        light.shape, light.size, light.energy, light.use_shadow = 'SQUARE', size, power, shadow
        light.color = (1.0, 1.0, 1.0)
        ob = bpy.data.objects.new(name, light)
        bpy.context.collection.objects.link(ob)
        ob.rotation_mode = 'QUATERNION'
        f = -np.asarray(direction, np.float64) / np.linalg.norm(direction)   # aimed at the target
        r = np.cross(f, [0.0, 1.0, 0.0])
        r /= np.linalg.norm(r)
        ob.rotation_quaternion = quaternion(np.stack([r, np.cross(r, f), -f], axis=1)).tolist()
        lights[name] = ob
    return lights


def place_lights(lights, floor, target, floor_height):
    """The lights at their offsets from the target (world frame), the floor (if any) 3 mm below the ground under the
    target."""
    for name, (direction, dist, *_) in LIGHTS.items():
        lights[name].location = (target + np.asarray(direction) / np.linalg.norm(direction) * dist).tolist()
    if floor is not None:
        floor.location = (float(target[0]), float(floor_height) - 0.003, float(target[2]))


def add_camera(K, size):
    """A camera with the intrinsics K of a size = (W, H) image (square pixels)."""
    W, H = size
    if abs(K[0, 0] - K[1, 1]) > 2e-3 * K[1, 1]:
        raise SystemExit(f'non-square pixels: fx {K[0, 0]}, fy {K[1, 1]}')
    cam = bpy.data.cameras.new('camera')
    cam.sensor_fit = 'VERTICAL'
    cam.sensor_width, cam.sensor_height = W, H
    cam.lens = K[1, 1]   # mm on an H mm sensor = fy in pixels
    cam.shift_x, cam.shift_y = -(K[0, 2] - W / 2) / H, (K[1, 2] - H / 2) / H
    cam.clip_start, cam.clip_end = 0.1, 100.0
    ob = bpy.data.objects.new('camera', cam)
    bpy.context.collection.objects.link(ob)
    ob.rotation_mode = 'QUATERNION'
    bpy.context.scene.camera = ob
    return ob


def place_camera(ob, world, R, t):
    """The camera X_cam = R X + t (OpenCV, X in the input camera frame) in Blender's world."""
    Rw = R @ world.A.T
    to_world = Rw.T @ FLIP
    if np.linalg.det(to_world) < 0:
        raise SystemExit('mirrored camera')
    ob.rotation_quaternion = quaternion(to_world).tolist()
    ob.location = (-Rw.T @ t).tolist()


# ---------------------------------------------------------------------------------------------------- the frames
def render(png: Path):
    part = png.with_suffix('.part.png')
    bpy.context.scene.render.filepath = str(part)
    bpy.ops.render.render(write_still=True)
    alpha = np.asarray(Image.open(part))[..., 3]
    if (alpha > 0).mean() < 1e-3:   # e.g. Cycles lost the GPU (out of memory) and renders nothing
        raise SystemExit(f'{part}: empty frame')
    os.replace(part, png)


def main(out: Path, panel: str):
    run = load(out)
    views = dict(np.load(out / 'render' / 'views.npz'))
    frames = views['frames']
    if not np.array_equal(frames, run['frames']):
        raise SystemExit(f'{out / "render" / "views.npz"} is not of these results: run hari4d.render.views again')
    n = len(frames)
    world = World(views['up'])
    if panel == 'ours':
        size, subdiv, K = (int(views['width']), HEIGHT), 1, views['ours_K']
        cams = [(np.eye(3), np.zeros(3))] * n
        targets = np.repeat(views['ours_target'][None], n, 0)
    else:
        size, subdiv, K = (CLOSEUP_WIDTH, HEIGHT), 2, views['closeup_K']
        cams = list(zip(views['closeup_R'], views['closeup_t']))
        targets = views['closeup_target']
    dst = out / 'render' / 'frames' / panel
    dst.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    setup(size)
    body = add_body(world(run['V'][0]), run['F'], subdiv)
    obj = add_object(world(posed_object(run, 0)), run['object_F'], views['colors'])
    floor = add_floor() if np.isfinite(views['floor']) else None   # no floor when the feet are out of view
    lights, camera = add_lights(), add_camera(K, size)
    print(f'[{panel}] Blender {bpy.app.version_string}: scene of {n} frames, {size[0]} x {size[1]} px, '
          f'built in {time.time() - t0:.1f} s', flush=True)
    t0 = time.time()
    for i, f in enumerate(frames):
        set_vertices(body, world(run['V'][i]))
        set_vertices(obj, world(posed_object(run, i)))
        place_camera(camera, world, *cams[i])
        place_lights(lights, floor, world(targets[i]), float(views['floor']))
        render(dst / f'{f:05d}.png')
        if (i + 1) % 20 == 0 or i + 1 == n:
            print(f'[{panel}] {i + 1} / {n} frames, {(time.time() - t0) / (i + 1):.2f} s per frame', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
