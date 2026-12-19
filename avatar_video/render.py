"""Render avatar frames with Blender (bpy). Run once per GPU: render.py job.json START STEP."""
import json
import math
import sys
import wave

import bpy
import mathutils
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 2)[0])
from avatar_video import mouth  # noqa: E402

job = json.load(open(sys.argv[1]))
start, step = int(sys.argv[2]), int(sys.argv[3])
bpy.ops.wm.open_mainfile(filepath=job["blend"], use_scripts=False)
scene = bpy.context.scene
fps = job["fps"]

arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
meshes = [o for o in scene.objects if o.type == "MESH" and not o.hide_render and o.visible_get()]
faces = [o.data.shape_keys for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Head_Base1")]
assert arms and faces, "expected an armature and a Head_Base1 mesh with shape keys"


def use_action(name):
    action = bpy.data.actions[name]
    for target, is_face in [(o, False) for o in arms] + [(k, True) for k in faces]:
        data = target.animation_data_create()
        data.action = action
        data.action_slot = next(s for s in action.slots if (
            s.identifier.startswith("KE") if is_face else s.identifier == "OBDeformationSystem"))
    return action


def sample(name, frame):
    use_action(name)
    scene.frame_set(frame)
    return ([[p.matrix_basis.decompose() for p in o.pose.bones] for o in arms],
            [[k.value for k in sk.key_blocks] for sk in faces])


def blend(a, b, t):
    bones = [[(la.lerp(lb, t), ra.slerp(rb, t), sa.lerp(sb, t)) for (la, ra, sa), (lb, rb, sb) in zip(x, y)]
             for x, y in zip(a[0], b[0])]
    values = [[p * (1 - t) + q * t for p, q in zip(x, y)] for x, y in zip(a[1], b[1])]
    return bones, values


def pingpong(i, first, last):
    length = last - first
    i %= 2 * length
    return first + (i if i <= length else 2 * length - i)


def frame_range(name):
    return tuple(map(int, bpy.data.actions[name].frame_range))


# ---- camera: framed on the idle pose, turned toward the face ----
use_action(job["idle"])
scene.frame_set(frame_range(job["idle"])[0])
graph = bpy.context.evaluated_depsgraph_get()


def bounds(objects):
    points = []
    for o in objects:
        ev = o.evaluated_get(graph)
        mesh = ev.to_mesh()
        points += [ev.matrix_world @ v.co for v in mesh.vertices]
        ev.to_mesh_clear()
    return [mathutils.Vector([f(p[i] for p in points) for i in range(3)]) for f in (min, max)]


low, high = bounds(meshes)
head_low, head_high = bounds([o for o in meshes if o.name.startswith("Head")])
top = high.z + (high.z - low.z) * 0.06
bottom = low.z + (high.z - low.z) * job["crop"]
center = mathutils.Vector(((head_low.x + head_high.x) / 2, (head_low.y + head_high.y) / 2, (top + bottom) / 2))
cam = bpy.data.cameras.new("cam")
cam.lens, cam.sensor_fit, cam.sensor_height = 85, "VERTICAL", 36
cam_obj = bpy.data.objects.new("cam", cam)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj
angle = math.radians(job["angle"])
distance = (top - bottom) * cam.lens / cam.sensor_height + (head_high.y - head_low.y) / 2
cam_obj.location = center + mathutils.Vector((math.sin(angle), -math.cos(angle), 0)) * distance
cam_obj.rotation_euler = (math.pi / 2, 0, angle)

# ---- lights, background, render settings ----
for o in scene.objects:
    if o.type == "LIGHT":
        o.hide_render = True
for rotation, energy in (((60, 0, -30), 2.5), ((70, 0, 45), 1.2), ((-50, 0, 180), 1.5)):
    light = bpy.data.lights.new("sun", "SUN")
    light.energy, light.angle = energy, 0.3
    obj = bpy.data.objects.new("sun", light)
    scene.collection.objects.link(obj)
    obj.rotation_euler = [math.radians(a) for a in rotation]
world = bpy.data.worlds.new("world")
scene.world = world
world.use_nodes = True
background = world.node_tree.nodes["Background"]
background.inputs[0].default_value = (0.55, 0.62, 0.72, 1)
background.inputs[1].default_value = 0.8
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "CUDA"  # OptiX needs a newer driver
prefs.get_devices()
for device in prefs.devices:
    device.use = device.type == "CUDA"
scene.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
scene.cycles.samples = 16
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.render.use_persistent_data = True
scene.render.use_compositing = scene.render.use_sequencer = False
scene.view_settings.view_transform = "Standard"
scene.render.resolution_x, scene.render.resolution_y = job["size"]
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

# ---- poses for every frame ----
count, gesture_at = job["count"], job["gesture_at"]
idle_first, idle_last = frame_range(job["idle"])
poses = []
for i in range(count):
    pose = sample(job["idle"], pingpong(i, idle_first, idle_last))
    if gesture_at is not None:
        first, last = frame_range(job["gesture"])
        k = i - gesture_at
        fade = 14
        weight = min(max(min((k + fade) / fade, (last - first + 1 - k) / fade), 0), 1)
        if gesture_at == 0 and k < fade:
            weight = 1.0
        if weight > 0:
            wai = sample(job["gesture"], min(max(first + k, first), last))
            pose = blend(pose, wai, weight * weight * (3 - 2 * weight))
    poses.append(pose)
for target in arms + faces:
    target.animation_data.action = None

with wave.open(job["wav"]) as w:
    rate = w.getframerate()
    audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768
shapes = mouth.frames(job["syllables"], audio, rate, fps, count)
mouth_blocks = [sk.key_blocks for sk in faces]

for i in range(start, count, step):
    bones, values = poses[i]
    for o, matrices in zip(arms, bones):
        for bone, (loc, rot, scale) in zip(o.pose.bones, matrices):
            bone.matrix_basis = mathutils.Matrix.LocRotScale(loc, rot, scale)
    for sk, vals in zip(faces, values):
        for key, value in zip(sk.key_blocks, vals):
            key.value = value
    for blocks in mouth_blocks:
        for j, name in enumerate(mouth.NAMES):
            blocks[name].value = float(shapes[i, j])
    scene.render.filepath = f"{job['frames']}/f_{i:04d}.png"
    bpy.ops.render.render(write_still=True)
print("done", flush=True)
