# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blender entry point. Only the saved MuJoCo transforms drive the scene."""

import argparse
import json
import sys
from math import cos, pi, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector


def configure_device(device):
    if device != "cpu":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        backends = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")
        for backend in backends:
            try:
                prefs.compute_device_type = backend
                prefs.refresh_devices()
            except (TypeError, RuntimeError):
                continue
            for dev in prefs.devices:
                dev.use = dev.type == backend
            if any(dev.use for dev in prefs.devices):
                scene.cycles.device = "GPU"
                if backend == "OPTIX":
                    scene.cycles.denoiser = "OPTIX"
                    scene.cycles.denoising_use_gpu = True
                return backend
        if device == "gpu":
            raise RuntimeError("No Cycles GPU is available. Use --device cpu or auto.")
    scene.cycles.device = "CPU"
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    return "CPU"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--width", type=int, required=True)
parser.add_argument("--height", type=int, required=True)
parser.add_argument("--samples", type=int, required=True)
parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
parser.add_argument("--frames", type=int, nargs="+")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
h = np.load(args.source, allow_pickle=False)
meta = json.loads(str(h["description"]))
poses = h["poses"]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.render.use_persistent_data = True
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = 96
scene.render.resolution_percentage = 100
scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
scene.render.fps = meta["fps"]
scene.render.use_overwrite = False
scene.render.use_placeholder = False
scene.cycles.samples = args.samples
scene.cycles.max_bounces = 5
scene.cycles.diffuse_bounces = 3
scene.cycles.glossy_bounces = 3
scene.cycles.sample_clamp_indirect = 5
scene.cycles.use_denoising = True
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.035
scene.cycles.adaptive_min_samples = min(6, args.samples)
scene.cycles.use_animated_seed = False
scene.cycles.seed = 67
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.view_settings.exposure = -0.78
device_name = configure_device(args.device)
print("Recova Cycles", bpy.app.version_string, device_name, flush=True)


# All texture coordinates belong to their mesh. Wood grain moves with each part.
def color(code):
    srgb = tuple(int(code[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    return tuple(((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in srgb) + (1.0,)


def surface(name, hex_color, rough=0.38, metal=0.0, coat=0.0, wood=None, scale=(4, 80, 8)):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nt = material.node_tree
    nodes, link = nt.nodes, nt.links.new
    p = nodes["Principled BSDF"]
    material.diffuse_color = color(hex_color)
    p.inputs["Base Color"].default_value = color(hex_color)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Coat Roughness"].default_value = 0.15
    if wood:
        tc = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = scale
        link(tc.outputs["Generated"], mapping.inputs["Vector"])
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 1.9
        noise.inputs["Detail"].default_value = 4.5
        noise.inputs["Roughness"].default_value = 0.59
        noise.inputs["Distortion"].default_value = 0.28
        link(mapping.outputs["Vector"], noise.inputs["Vector"])
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.23
        ramp.color_ramp.elements[0].color = color(wood)
        ramp.color_ramp.elements[1].position = 0.74
        ramp.color_ramp.elements[1].color = color(hex_color)
        link(noise.outputs["Fac"], ramp.inputs[0])
        link(ramp.outputs["Color"], p.inputs["Base Color"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.10
        bump.inputs["Distance"].default_value = 0.00023
        link(noise.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs["Normal"], p.inputs["Normal"])
    return material


mats = {
    "table_wood": surface(
        "White oak · satin", "d6b18b", 0.35, coat=0.12, wood="a47553", scale=(61, 2.7, 4)
    ),
    "rack_birch": surface("Beech", "f0d7ad", 0.43, wood="ceac7d", scale=(3, 38, 6)),
    "dowel": surface("Turned beech", "f3dbb2", 0.42, wood="ceb083", scale=(6, 6, 0.4)),
    "cup_wood": surface("Walnut", "bc916b", 0.36, wood="876346", scale=(10, 10, 1.2)),
    "utensil_wood": surface("Maple", "f2d5aa", 0.36, coat=0.05, wood="dcb27f", scale=(2.1, 10, 4)),
    "plate_teal": surface("Sea glass", "32bfae", 0.21, coat=0.34),
    "plate_blue": surface("Periwinkle", "6d9ae9", 0.22, coat=0.34),
    "mug_pink": surface("Rose", "e3739d", 0.23, coat=0.34),
    "yam_anodized_metal": surface("Graphite anodised", "303945", 0.29, 0.62, 0.07),
    "yam_motor_finish": surface("Motor housing", "1b2029", 0.32, 0.44),
    "recorded_gripper_finish": surface("Gripper", "272e38", 0.35, 0.33),
    "glass": surface("Lens glass", "0d2333", 0.08, 0.6, 0.65),
    "rubber": surface("Elastomer", "20232a", 0.54, 0.04),
    "d405_finish": surface("Camera housing", "cad2df", 0.29, 0.46),
    "base": surface("Powder coated steel", "5e676a", 0.38, 0.47),
    "studio": surface("Backdrop", "37474d", 0.74),
}


def textured_grip():
    """Fine crossed grooves visible on the inside of each real fingertip."""
    pad = surface("Moulded grip", "38383b", 0.62)
    nt = pad.node_tree
    nodes, link = nt.nodes, nt.links.new
    uv = nodes.new("ShaderNodeTexCoord")
    separate = nodes.new("ShaderNodeSeparateXYZ")
    link(uv.outputs["Object"], separate.inputs[0])

    def op(operation, a, b=0.0):
        node = nodes.new("ShaderNodeMath")
        node.operation = operation
        link(a, node.inputs[0])
        if isinstance(b, float):
            node.inputs[1].default_value = b
        else:
            link(b, node.inputs[1])
        return node.outputs[0]

    x, y = separate.outputs[0], separate.outputs[1]
    period = 0.0022
    first, second = (
        op("SINE", op("MULTIPLY", op(mode, x, y), 2 * pi / period)) for mode in ("ADD", "SUBTRACT")
    )
    height = op("MINIMUM", first, second)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.41
    bump.inputs["Distance"].default_value = 0.000125
    link(height, bump.inputs["Height"])
    shader = nodes["Principled BSDF"]
    link(bump.outputs[0], shader.inputs["Normal"])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = color("202123")
    ramp.color_ramp.elements[0].position = 0.08
    ramp.color_ramp.elements[1].color = color("3b3c40")
    ramp.color_ramp.elements[1].position = 0.73
    link(op("ADD", op("MULTIPLY", height, 0.5), 0.5), ramp.inputs[0])
    link(ramp.outputs["Color"], shader.inputs["Base Color"])
    return pad


mats["grip"] = textured_grip()
collection = scene.collection
rig = {}
for name in meta["bodies"]:
    node = bpy.data.objects.new(name, None)
    node.rotation_mode = "QUATERNION"
    node.empty_display_size = 0.003
    collection.objects.link(node)
    rig[name] = node


def mesh(
    name, vertices, faces, material, parent, xyz=(0, 0, 0), quat=(1, 0, 0, 0), bevel=0, angle=0.58
):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    for p in data.polygons:
        p.use_smooth = True
    data.set_sharp_from_angle(angle=angle)
    data.materials.append(mats[material])
    ob = bpy.data.objects.new(name, data)
    collection.objects.link(ob)
    ob.parent = rig[parent]
    ob.rotation_mode = "QUATERNION"
    ob.location = xyz
    ob.rotation_quaternion = quat
    if bevel:
        modifier = ob.modifiers.new("Rolled edges", "BEVEL")
        modifier.width = bevel
        modifier.segments = 4
        modifier.harden_normals = True
        weight = ob.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
        weight.keep_sharp = True
    return ob


def lathe(name, profile, material, parent, pos=(0, 0, 0), quat=(1, 0, 0, 0), n=112):
    # Profile travels from the underside outwards, then up and in.
    v, f = [], []
    for r, z in profile:
        v.extend((r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n))
    for k in range(len(profile) - 1):
        for i in range(n):
            a, b = n * k + i, n * k + (i + 1) % n
            f.append((a, b, b + n, a + n))
    f += [tuple(reversed(range(n))), tuple(range(len(v) - n, len(v)))]
    return mesh(name, v, f, material, parent, pos, quat, angle=1.13)


def box(name, size, pos, quat, mat, parent, bevel):
    x, y, z = size
    verts = [
        (-x, -y, -z),
        (x, -y, -z),
        (x, y, -z),
        (-x, y, -z),
        (-x, -y, z),
        (x, -y, z),
        (x, y, z),
        (-x, y, z),
    ]
    faces = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return mesh(name, verts, faces, mat, parent, pos, quat, bevel=bevel)


def point_cloud(g):
    return (
        np.asarray(h[g["mesh"] + "_v"]) @ np.array(Quaternion(g["quat"]).to_matrix()).T + g["pos"]
    )


def wrist_detail():
    # The STL exports the sensor shell exclusively. Complete the mount in sensor coordinates.
    one = (1, 0, 0, 0)
    for arm in ("left", "right"):
        body = arm + "_wrist_camera_mount"
        if body not in rig:
            continue
        box(
            "Camera support",
            (0.013, 0.0255, 0.006),
            (0.006, -0.0425, -0.011),
            one,
            "yam_anodized_metal",
            body,
            0.002,
        )
        box(
            "Bracket heel",
            (0.0185, 0.007, 0.012),
            (0.009, -0.063, -0.008),
            one,
            "rubber",
            body,
            0.002,
        )
        box("Depth face", (0.019, 0.014, 0.001), (0, 0, 0.0004), one, "rubber", body, 0.0009)
        for side in (-1, 1):
            x = side * 0.009
            lathe(
                "Sensor trim",
                [(0.0002, 0), (0.007, 0), (0.007, 0.002), (0.0056, 0.0025), (0.0002, 0.0025)],
                "base",
                body,
                (x, 0, 0.0001),
                n=40,
            )
            lathe(
                "Optical glass",
                [(0.0002, 0), (0.0054, 0), (0.0053, 0.001), (0.0038, 0.0013), (0.0002, 0.0013)],
                "glass",
                body,
                (x, 0, 0.002),
                n=48,
            )
            lathe(
                "Rear fastener",
                [(0.0002, 0), (0.00145, 0), (0.00145, 0.001), (0.001, 0.0012), (0.0002, 0.0012)],
                "yam_anodized_metal",
                body,
                (x * 1.22, 0.006, -0.0237),
                n=24,
            )
        box(
            "Sensor connector",
            (0.005, 0.0045, 0.0038),
            (0.001, 0.001, -0.025),
            one,
            "rubber",
            body,
            0.001,
        )
        curve = bpy.data.curves.new("Sensor lead", type="CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = 0.0019
        curve.bevel_resolution = 3
        spline = curve.splines.new("BEZIER")
        points = [
            (0.001, 0.001, -0.025),
            (0.001, 0.002, -0.046),
            (0.009, -0.026, -0.056),
            (0.012, -0.074, -0.041),
            (0.013, -0.086, -0.022),
        ]
        spline.bezier_points.add(len(points) - 1)
        for p, v in zip(spline.bezier_points, points, strict=True):
            p.co = v
            p.handle_left_type = "AUTO"
            p.handle_right_type = "AUTO"
        ob = bpy.data.objects.new("Sensor lead", curve)
        collection.objects.link(ob)
        ob.parent = rig[body]
        curve.materials.append(mats["rubber"])


def loop_handle():
    # Match the collision loop's attachment points and clear opening.
    parts = {g["name"]: g for g in meta["geoms"] if g["body"] == "pink_mug" and g["kind"] == "box"}
    top, bottom, outer = (parts["mug_handle_" + k] for k in ("top", "bottom", "outer"))
    x0, x1 = top["pos"][0] - top["size"][0], outer["pos"][0]
    z0, z1 = bottom["pos"][2], top["pos"][2]
    path = [(x0, z0, 0.0)]
    radius = min(0.008, (x1 - x0) * 0.45)
    for angle in np.linspace(0, pi / 2, 11):
        path.append((x1 - radius + radius * sin(angle), z0 + radius - radius * cos(angle), angle))
    for angle in np.linspace(pi / 2, pi, 11):
        path.append((x1 - radius + radius * sin(angle), z1 - radius - radius * cos(angle), angle))
    path.append((x0, z1, pi))
    verts = []
    faces = []
    count = 20
    for i, (x, z, a) in enumerate(path):
        for j in range(count):
            b = j * 2 * pi / count
            rad = outer["size"][0] * 1.05 * cos(b)
            verts.append((x + sin(a) * rad, outer["size"][1] * sin(b), z - cos(a) * rad))
            if i:
                k = i * count + j
                m = i * count + (j + 1) % count
                faces.append((k - count, m - count, m, k))
    mesh("Mug handle", verts, faces, "mug_pink", "pink_mug", angle=1.3)


def spoon_bowl(g):
    """A shallow scoop within the oval collision mesh, in the utensil's local frame."""
    points = point_cloud(g)
    centre = 0.5 * (points.max(axis=0) + points.min(axis=0))
    rx, ry, rz = 0.5 * np.ptp(points, axis=0)
    profile = [
        (0.025, -1.0),
        (0.25, -0.965),
        (0.46, -0.81),
        (0.7, -0.56),
        (0.88, -0.25),
        (0.98, 0.11),
        (1.0, 0.39),
        (0.992, 0.70),
        (0.967, 0.90),
        (0.912, 1.0),
        (0.861, 0.86),
        (0.785, 0.62),
        (0.565, 0.26),
        (0.36, 0.035),
        (0.18, -0.062),
        (0.025, -0.11),
    ]
    n = 80
    vertices, faces = [], []
    for k, (r, level) in enumerate(profile):
        for i in range(n):
            a = i * 2 * pi / n
            vertices.append(centre + np.array((rx * r * cos(a), ry * r * sin(a), rz * level)))
            if k:
                u, v = k * n + i, k * n + (i + 1) % n
                faces.append((u - n, v - n, v, u))
    faces.extend((tuple(reversed(range(n))), tuple(range(len(vertices) - n, len(vertices)))))
    mesh("Spoon bowl", vertices, faces, g["material"], g["body"], angle=1.2)


def material_for(g):
    name = g["material"]
    if name in mats:
        return name
    col = np.clip(np.array(g["rgba"][:3]), 0, 1)
    code = "".join(f"{round(255 * c):02x}" for c in col)
    key = f"{name}_{code}"
    if key not in mats:
        if name.startswith("pencil_"):
            mats[key] = surface(name, code, 0.23, coat=0.22)
        elif "paper" in name or "card" in name:
            mats[key] = surface(name, code, 0.56)
        else:
            mats[key] = surface(name or "Satin", code, 0.34, coat=0.08)
    return key


def rounded_surface(g, mat):
    sx, sy, sz = g["size"]
    kind = g["kind"]
    if kind in ("ellipsoid", "sphere"):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24)
        ob = bpy.context.object
        ob.name = g["name"]
        ob.parent = rig[g["body"]]
        ob.location = g["pos"]
        ob.rotation_mode = "QUATERNION"
        ob.rotation_quaternion = g["quat"]
        ob.scale = (sx, sy, sz) if kind == "ellipsoid" else (sx, sx, sx)
        ob.data.materials.append(mats[mat])
        for poly in ob.data.polygons:
            poly.use_smooth = True
        return
    r, z = sx, sy
    if kind == "cylinder":
        e = min(0.00065, r / 4, z / 3)
        profile = [(r * 0.04, -z), (r - e, -z), (r, -z + e), (r, z - e), (r - e, z), (r * 0.04, z)]
    else:
        profile = [
            (r * cos(a), sign * z + r * sin(a))
            for sign in (-1, 1)
            for a in np.linspace((sign - 1) * pi / 4, (sign + 1) * pi / 4, 14)
        ]
    lathe(g["name"], profile, mat, g["body"], g["pos"], g["quat"], n=48)


def turned_dishes():
    """Smooth only the known segmented, open dish profiles from the kitchen builder."""
    turned = set()
    for name, mat in [
        ("blue_plate", "plate_blue"),
        ("teal_plate", "plate_teal"),
        ("pink_mug", "mug_pink"),
        ("utensil_cup", "cup_wood"),
    ]:
        pieces = [
            g
            for g in meta["geoms"]
            if g["body"] == name and g["kind"] == "mesh" and g["material"] == mat
        ]
        if len(pieces) < 8:
            continue
        points = np.vstack([point_cloud(g) for g in pieces])
        r = np.linalg.norm(points[:, :2], axis=1).max()
        h0 = points[:, 2].max()
        if name.endswith("_plate"):
            if r < 0.05 or h0 < 0.006:
                continue
            profile = [
                (0.002, 0),
                (0.028, 0),
                (0.033, 0),
                (0.035, 0.0004),
                (0.038, 0.001),
                (0.044, 0.002),
                (r - 0.004, h0 - 0.004),
                (r - 0.001, h0 - 0.0026),
                (r - 0.0002, h0 - 0.0019),
                (r, h0 - 0.0012),
                (r - 0.00035, h0 - 0.0004),
                (r - 0.0011, h0),
                (r - 0.002, h0),
                (r - 0.004, h0 - 0.00055),
                (0.046, 0.0055),
                (0.041, 0.004),
                (0.037, 0.0035),
                (0.030, 0.0033),
                (0.002, 0.0033),
            ]
        else:
            t = r - np.linalg.norm(points[:, :2], axis=1).min()
            z = 0.005 if name == "pink_mug" else 0.006
            if r - t <= 0.004 or h0 < z + 0.004:
                continue
            profile = [
                (0.001, 0),
                (r - 0.004, 0),
                (r - 0.002, 0.0005),
                (r - 0.0005, 0.0015),
                (r, 0.003),
                (r, h0 - 0.0018),
                (r - 0.00025, h0 - 0.0007),
                (r - 0.0009, h0),
                (r - t + 0.0009, h0),
                (r - t + 0.00025, h0 - 0.0007),
                (r - t, h0 - 0.0018),
                (r - t, z + 0.003),
                (r - t - 0.001, z + 0.001),
                (r - t - 0.003, z + 0.0003),
                (r - t - 0.005, z),
                (0.001, z),
            ]
        lathe(name + " · turned profile", profile, mat, name)
        turned.update(g["name"] for g in pieces)
    return turned


def make_objects():
    wrist_detail()
    turned = turned_dishes()
    handles = {g["name"] for g in meta["geoms"] if g["body"] == "pink_mug" and g["kind"] == "box"}
    if {"mug_handle_top", "mug_handle_bottom", "mug_handle_outer"} <= handles:
        loop_handle()
        turned.update(handles)
    for g in meta["geoms"]:
        name, body, kind = g["name"], g["body"], g["kind"]
        # The calibration backdrop sits between the workstation and the film camera.
        if name in turned or (name == "backdrop" and body == "world" and "shots" in meta):
            continue
        p, q, size, mat = g["pos"], g["quat"], g["size"], material_for(g)
        if kind == "mesh":
            vertices = h[g["mesh"] + "_v"]
            faces = h[g["mesh"] + "_f"].tolist()
            if "tip_" in name and mat == "recorded_gripper_finish":
                ob = mesh(name, point_cloud(g).tolist(), faces, "rubber", body, angle=0.68)
                ob.data.materials.append(mats["grip"])
                for poly in ob.data.polygons:
                    if poly.center.z < -0.042 and poly.normal.z > 0.72:
                        poly.material_index = 1
            elif name == "paddle_head" and mat == "utensil_wood":
                spoon_bowl(g)
            else:
                mesh(name, vertices.tolist(), faces, mat, body, p, q, angle=0.68)
        elif kind == "plane":
            limit = [max(5.0, s) for s in size[:2]] + [0.01]
            normal = Quaternion(q) @ Vector((0, 0, 0.01))
            box(name, limit, Vector(p) - normal, q, "studio" if name == "floor" else mat, body, 0)
        elif kind == "box":
            if name == "paddle_handle" and mat == "utensil_wood":
                head = next(
                    (
                        g
                        for g in meta["geoms"]
                        if g["name"] == "paddle_head" and g["kind"] == "mesh"
                    ),
                    None,
                )
                if head:
                    neck = point_cloud(head)[:, 0].min() + 0.004
                    start = p[0] - size[0]
                    if neck > start:
                        size = [(neck - start) * 0.5, size[1], size[2]]
                        p = [(neck + start) * 0.5, p[1], p[2]]
            bevel = min(min(size) * 0.38, 0.003 if body == "world" else 0.0013)
            box(name, size, p, q, mat, body, bevel)
        else:
            rounded_surface(g, "dowel" if mat == "rack_birch" else mat)


def aim(ob, position, target):
    ob.location = position
    ob.rotation_euler = (Vector(target) - Vector(position)).to_track_quat("-Z", "Y").to_euler()


def area(name, pos, target, energy, sides, rgb):
    light = bpy.data.lights.new(name, "AREA")
    light.shape = "RECTANGLE"
    light.size, light.size_y = sides
    light.energy = energy
    light.color = rgb
    ob = bpy.data.objects.new(name, light)
    collection.objects.link(ob)
    aim(ob, pos, target)


def light_scene():
    world = bpy.data.worlds.new("Daylight")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.78, 0.86, 1.0, 1.0)
    bg.inputs[1].default_value = 0.38
    if "left_wrist_camera_mount" in rig:
        focus = Vector((0.36, -0.02, 0.80))
    else:
        focus = Vector(meta["shots"][0]["target"]) if "shots" in meta else Vector((0, 0, 0.1))
    area("Window", focus + Vector((0.31, 0.88, 1.03)), focus, 36, (0.72, 0.97), (1.0, 0.94, 0.88))
    area("Fill", focus + Vector((-0.75, -0.58, 0.71)), focus, 15, (0.84, 0.92), (0.78, 0.89, 1.0))
    area("Edge", focus + Vector((0.79, -0.55, 0.68)), focus, 21, (0.22, 1.1), (1.0, 0.96, 0.93))
    area("Strip", focus + Vector((-0.69, 0.62, 0.5)), focus, 8, (0.17, 0.75), (0.83, 0.92, 1.0))


def update(sc, *unused):
    i = sc.frame_current - 1
    for ob, row in zip(rig.values(), poses[i], strict=True):
        ob.location = row[:3]
        ob.rotation_quaternion = row[3:]
    if physical is not None:
        lens.location = physical[i, :3]
        lens.rotation_quaternion = physical[i, 3:]
    else:
        shot = next(s for s in meta["shots"] if s["start"] <= i < s["end"])
        t = (i - shot["start"]) / (shot["end"] - shot["start"])
        u = t * t * (3.0 - 2.0 * t)
        target, origin = Vector(shot["target"]), Vector(shot["origin"])
        direction = (origin - target).normalized()
        side = direction.cross(Vector((0, 0, 1))).normalized()
        here = origin - direction * (u * shot["travel"]) + side * ((u - 0.5) * shot["travel"] * 0.5)
        aim(lens, here, target)
        camera.lens = shot["lens"]
        camera.dof.focus_distance = (here - target).length


make_objects()
light_scene()
camera = bpy.data.cameras.new("Review")
lens = bpy.data.objects.new("Review", camera)
collection.objects.link(lens)
scene.camera = lens
camera.sensor_fit = "HORIZONTAL"
camera.sensor_width = 36.0
camera.clip_start = 0.005
camera.clip_end = 100
physical = h.get("camera_poses")
if physical is not None:
    lens.rotation_mode = "QUATERNION"
    camera.lens = meta["camera"]["focal"] * camera.sensor_width
    camera.shift_x, camera.shift_y = meta["camera"]["shift"]
else:
    camera.dof.use_dof = True
    camera.dof.aperture_fstop = 14
scene.frame_start = 1
scene.frame_end = len(poses)
scene.frame_set(1)
update(scene)
if args.frames:
    for frame in args.frames:
        scene.frame_set(frame)
        update(scene)
        scene.render.filepath = str(args.output / f"frame_{frame:05d}")
        bpy.ops.render.render(write_still=True)
else:
    bpy.app.handlers.frame_change_pre.append(update)
    scene.render.filepath = str(args.output / "frame_#####")
    bpy.ops.render.render(animation=True)
(args.output / "device.json").write_text(
    json.dumps(
        {"blender": bpy.app.version_string, "engine": scene.render.engine, "device": device_name}
    )
)
