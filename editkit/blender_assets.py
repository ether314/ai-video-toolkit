"""Draws the edit kit's 3D assets. This file runs inside Blender, never in the edit kit's own process:

    blender --background --python blender_assets.py -- spec.json      (the Blender app)
    python blender_assets.py -- spec.json                             (the `bpy` module)

`spec.json` is written by editkit/assets.py, which also adds the glow and encodes the video. Only bpy,
mathutils and the standard library are imported here: Blender's bundled Python has nothing else.

Everything is lit by its own emission, so there is almost no noise and a handful of samples is enough.
"""
from __future__ import annotations

import colorsys
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector

FRAME_WIDTH = 10.0                 # the title is laid out so the picture is this many units wide at its depth


# --------------------------------------------------------------------------- colour
def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def srgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def lin(rgb, gain: float = 1.0) -> tuple[float, float, float]:
    """sRGB to the linear values Blender wants."""
    return tuple(_linear(c) * gain for c in rgb)


def shifted(rgb, turn: float, sat: float | None = None, val: float | None = None):
    """The same colour with its hue turned (1.0 is a full circle)."""
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    return colorsys.hsv_to_rgb((h + turn) % 1.0, s if sat is None else sat, v if val is None else val)


def mix(a, b, f: float):
    return tuple(x + (y - x) * f for x, y in zip(a, b))


WHITE = (1.0, 1.0, 1.0)


# --------------------------------------------------------------------------- shader graphs
class Shader:
    """A tiny builder for node graphs: every method returns an output socket."""

    def __init__(self, tree, output: str):
        self.tree = tree
        tree.nodes.clear()
        self.out = tree.nodes.new(output)

    def node(self, kind: str):
        return self.tree.nodes.new(kind)

    def feed(self, value, socket) -> None:
        if isinstance(value, (int, float)):
            socket.default_value = value
        elif isinstance(value, (tuple, list)):
            socket.default_value = (*value, 1.0) if len(socket.default_value) == 4 else value
        else:
            self.tree.links.new(value, socket)

    def math(self, op: str, a, b=None, c=None):
        node = self.node("ShaderNodeMath")
        node.operation = op
        for i, value in enumerate((a, b, c)):
            if value is not None:
                self.feed(value, node.inputs[i])
        return node.outputs[0]

    def add(self, a, b):
        return self.math("ADD", a, b)

    def sub(self, a, b):
        return self.math("SUBTRACT", a, b)

    def mul(self, a, b):
        return self.math("MULTIPLY", a, b)

    def div(self, a, b):
        return self.math("DIVIDE", a, b)

    def clamp(self, a, low=0.0, high=1.0):
        return self.math("MINIMUM", self.math("MAXIMUM", a, low), high)

    def vec(self, op: str, a, b=None):
        node = self.node("ShaderNodeVectorMath")
        node.operation = op
        self.feed(a, node.inputs[0])
        if b is not None:
            self.feed(b, node.inputs["Scale"] if op == "SCALE" else node.inputs[1])
        return node.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH") else node.outputs["Vector"]

    def blend(self, a, b, f):
        """Colour a where f is 0, b where f is 1."""
        return self.vec("ADD", self.vec("SCALE", a, self.sub(1.0, f)), self.vec("SCALE", b, f))

    def split(self, vector):
        node = self.node("ShaderNodeSeparateXYZ")
        self.feed(vector, node.inputs[0])
        return node.outputs["X"], node.outputs["Y"], node.outputs["Z"]

    def ramp(self, value, stops):
        """A colour gradient over 0..1; `stops` are (position, linear rgb)."""
        node = self.node("ShaderNodeValToRGB")
        self.feed(value, node.inputs[0])
        elements = node.color_ramp.elements
        while len(elements) < len(stops):
            elements.new(0.5)
        for element, (position, color) in zip(elements, stops):
            element.position = position
            element.color = (*color, 1.0)
        return node.outputs["Color"]

    def value(self, initial: float = 0.0):
        """A number to change from Python between frames."""
        node = self.node("ShaderNodeValue")
        node.outputs[0].default_value = initial
        return node.outputs[0]

    def emission(self, color, strength=1.0):
        node = self.node("ShaderNodeEmission")
        self.feed(color, node.inputs["Color"])
        self.feed(strength, node.inputs["Strength"])
        return node.outputs[0]

    def cut_out(self, shader, alpha):
        """`shader` where alpha is 1, see-through where it is 0."""
        clear = self.node("ShaderNodeBsdfTransparent")
        node = self.node("ShaderNodeMixShader")
        self.feed(alpha, node.inputs[0])
        self.tree.links.new(clear.outputs[0], node.inputs[1])
        self.tree.links.new(shader, node.inputs[2])
        return node.outputs[0]

    def surface(self, shader) -> None:
        self.tree.links.new(shader, self.out.inputs["Surface"])


def material(name: str) -> tuple[bpy.types.Material, Shader]:
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:       # Blender 4.x; newer versions always have a tree
        mat.use_nodes = True
    return mat, Shader(mat.node_tree, "ShaderNodeOutputMaterial")


def flat(name: str, color, strength: float = 1.0) -> bpy.types.Material:
    mat, sh = material(name)
    sh.surface(sh.emission(color, strength))
    return mat


# --------------------------------------------------------------------------- scene
def new_scene(spec: dict, *, transparent: bool):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x, render.resolution_y = spec["width"], spec["height"]
    render.resolution_percentage = 100
    render.film_transparent = transparent
    render.use_persistent_data = True          # keep the scene between frames; much faster for animation
    render.use_file_extension = True
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    render.image_settings.color_depth = "8"
    render.image_settings.compression = 15
    render.dither_intensity = 1.0              # hides banding in the dark gradients
    cycles = scene.cycles
    cycles.device = "CPU"
    cycles.samples = spec["samples"]
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = 0.02
    cycles.adaptive_min_samples = min(4, spec["samples"])
    cycles.use_denoising = False
    cycles.max_bounces = 1
    cycles.transparent_max_bounces = 16
    cycles.use_animated_seed = False           # the same grain each frame, so loops have no seam
    scene.view_settings.view_transform = "Standard"    # neon stays saturated
    scene.view_settings.look = "None"
    return scene


def add_object(scene, name: str, data, location=(0, 0, 0), rotation=(0, 0, 0), parent=None, mat=None):
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location, obj.rotation_euler = location, rotation
    obj.parent = parent
    if mat is not None:
        data.materials.append(mat)
    return obj


def mesh_from(name: str, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    return mesh


def camera(scene, *, location, angle: float, fit: str, shift_y: float = 0.0):
    data = bpy.data.cameras.new("cam")
    data.sensor_fit = fit
    data.angle = angle
    data.shift_y = shift_y
    data.clip_end = 2000.0
    cam = add_object(scene, "cam", data, location=location, rotation=(math.pi / 2, 0, 0))
    scene.camera = cam
    return cam


def world(scene) -> Shader:
    data = bpy.data.worlds.new("world")
    scene.world = data
    if data.node_tree is None:
        data.use_nodes = True
    return Shader(data.node_tree, "ShaderNodeOutputWorld")


# --------------------------------------------------------------------------- title
def _clamp01(x: float) -> float:
    return min(max(x, 0.0), 1.0)


def _smooth(x: float) -> float:
    x = _clamp01(x)
    return x * x * (3 - 2 * x)


def _load_font(path):
    if path:
        try:
            return bpy.data.fonts.load(path), False
        except RuntimeError as error:
            print(f"EDITKIT note: could not load {path}: {error}", flush=True)
    return None, True       # Blender's built-in font, thickened a little


def _text_curve(body: str, font, size: float):
    curve = bpy.data.curves.new("text", "FONT")
    curve.body = body
    if font is not None:
        curve.font = font
    curve.size = size
    curve.align_x, curve.align_y = "CENTER", "BOTTOM_BASELINE"
    curve.resolution_u = 10
    return curve


def _to_mesh(scene, curve):
    obj = add_object(scene, "tmp", curve)
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(graph))
    bpy.data.objects.remove(obj)
    return mesh


def _bounds(mesh):
    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    if not xs:
        return 0.0, 0.0, 0.0, 0.0
    return min(xs), max(xs), min(ys), max(ys)


def _wrap(scene, text: str, font) -> list[tuple[str, float, float]]:
    """The title as one or two lines, each with its width and cap height at font size 1."""
    def measure(line: str):
        mesh = _to_mesh(scene, _text_curve(line, font, 1.0))
        x0, x1, y0, y1 = _bounds(mesh)
        bpy.data.meshes.remove(mesh)
        return line, x1 - x0, y1 - y0

    if "\n" in text:
        return [measure(part.strip()) for part in text.split("\n") if part.strip()]
    one = measure(text)
    words = text.split()
    if len(words) < 2 or len(text) < 8:
        return [one]
    pairs = [(measure(" ".join(words[:i])), measure(" ".join(words[i:]))) for i in range(1, len(words))]
    two = min(pairs, key=lambda pair: max(pair[0][1], pair[1][1]))
    widest = max(two[0][1], two[1][1])
    return list(two) if one[1] / max(widest, 1e-6) >= 1.35 else [one]      # only if it makes the letters bigger


def _front_material(name: str, half: float, color, second):
    """Retro chrome: a bright sky over a hard horizon over the neon colour, with a glint sweeping across."""
    mat, sh = material(name)
    x, y, _ = sh.split(sh.node("ShaderNodeTexCoord").outputs["Object"])
    height = sh.clamp(sh.add(sh.div(y, 2 * half), 0.5))
    base = sh.ramp(height, [
        (0.00, lin(mix(color, WHITE, 0.80))),
        (0.10, lin(mix(color, WHITE, 0.30))),
        (0.27, lin(color)),
        (0.465, lin(shifted(color, -0.10, val=0.36))),
        (0.485, lin(WHITE)),
        (0.56, lin(mix(second, WHITE, 0.15))),
        (0.73, lin(mix(second, WHITE, 0.72))),
        (1.00, lin(WHITE)),
    ])
    glint_at = sh.value(-100.0)
    slant = sh.add(x, sh.mul(y, -0.55))
    band = sh.clamp(sh.sub(1.0, sh.div(sh.math("ABSOLUTE", sh.sub(slant, glint_at)), half * 0.42)))
    flash = sh.value(0.0)
    amount = sh.clamp(sh.add(sh.mul(sh.mul(band, band), 0.95), flash))
    sh.surface(sh.emission(sh.blend(base, lin(WHITE), amount)))
    return mat, glint_at, flash


def _side_material(name: str, depth: float, color, second):
    """The walls of the extrusion: neon at the face, fading to dark at the back, lit from the upper left."""
    mat, sh = material(name)
    _, _, z = sh.split(sh.node("ShaderNodeTexCoord").outputs["Object"])
    front = sh.clamp(sh.add(sh.div(z, depth), 0.5))
    base = sh.ramp(front, [(0.0, lin(shifted(second, 0.10, val=0.20))), (0.45, lin(shifted(color, -0.12, val=0.38))),
                           (0.9, lin(shifted(color, -0.02, val=0.85))), (1.0, lin(mix(color, WHITE, 0.35)))])
    normal = sh.node("ShaderNodeNewGeometry").outputs["Normal"]
    light = Vector((-0.45, -0.35, 0.82)).normalized()
    facing = sh.clamp(sh.vec("DOT_PRODUCT", normal, tuple(light)))
    sh.surface(sh.emission(sh.vec("SCALE", base, sh.add(0.5, sh.mul(facing, 0.9)))))
    return mat


def _build_line(scene, text: str, font, fallback: bool, size: float, rig, index: int, color, second):
    """One line of lettering: chrome faces, a bright bevel, shaded walls and a neon outline behind."""
    depth, bevel = min(0.30 * size, 0.50), 0.022 * size
    curve = _text_curve(text, font, size)
    curve.extrude = depth / 2
    curve.bevel_depth, curve.bevel_resolution = bevel, 0
    curve.offset = 0.008 * size if fallback else -bevel * 0.6
    mesh = _to_mesh(scene, curve)
    x0, x1, y0, y1 = _bounds(mesh)
    centre = Vector(((x0 + x1) / 2, (y0 + y1) / 2, 0.0))
    for vertex in mesh.vertices:
        vertex.co -= centre
    half = max((y1 - y0) / 2, 1e-3)
    front, glint, flash = _front_material(f"front{index}", half, color, second)
    mesh.materials.clear()
    mesh.materials.append(front)
    mesh.materials.append(flat(f"bevel{index}", lin(mix(color, WHITE, 0.78))))
    mesh.materials.append(_side_material(f"side{index}", depth + 2 * bevel, color, second))
    mesh.update()
    for polygon in mesh.polygons:
        nz = polygon.normal.z
        polygon.material_index = 0 if nz > 0.99 else 1 if nz > 0.15 else 2
    holder = add_object(scene, f"line{index}", None, parent=rig)
    add_object(scene, f"solid{index}", mesh, parent=holder)

    # the outline is the same lettering as a bare tube, set behind the block like a neon sign's backing
    tube = _text_curve(text, font, size)
    tube.fill_mode = "NONE"
    tube.offset = 0.038 * size
    tube.bevel_depth, tube.bevel_resolution = 0.0105 * size, 2
    add_object(scene, f"neon{index}", tube, location=(-centre.x, -centre.y, -depth / 2), parent=holder,
               mat=flat(f"neonmat{index}", lin(second)))
    return {"holder": holder, "glint": glint, "flash": flash, "width": x1 - x0, "height": y1 - y0,
            "parts": [o for o in scene.collection.objects if o.parent == holder]}


def build_title(spec: dict):
    scene = new_scene(spec, transparent=True)
    color = srgb(spec["color"])
    second = shifted(color, -0.40, sat=max(0.75, colorsys.rgb_to_hsv(*color)[1]), val=1.0)
    tall = FRAME_WIDTH * spec["height"] / spec["width"]
    distance = 24.0
    camera(scene, location=(0, -distance, 0), angle=2 * math.atan(FRAME_WIDTH / 2 / distance), fit="HORIZONTAL")

    font, fallback = _load_font(spec.get("font"))
    lines = _wrap(scene, spec["text"], font)
    lines = [line for line in lines if line[1] > 0]
    if not lines:
        raise RuntimeError(f"the font has no letters for this title: {spec['text']!r}")
    # 68% of the frame at rest leaves room for the overshoot, the drift and the outline inside 76%
    widest = max(width for _, width, _ in lines)
    cap = max(height for _, _, height in lines)
    pitch = cap * 1.30
    size = min(FRAME_WIDTH * 0.68 / widest, tall * 0.25 / (cap + pitch * (len(lines) - 1)), 3.6 / cap)

    rig = add_object(scene, "rig", None, location=(0, 0, tall * 0.08))
    built = []
    for i, (text, _, _) in enumerate(lines):
        line = _build_line(scene, text, font, fallback, size, rig, i, color, second)
        line["z"] = ((len(lines) - 1) / 2 - i) * pitch * size
        built.append(line)

    fps, count = spec["fps"], spec["frames"]
    length = count / fps
    widest_built = max(line["width"] for line in built)
    start_scale = max(1.0, min(1.45, FRAME_WIDTH * 0.90 / max(widest_built, 1e-6)))
    stagger = min(0.13, length / (3 * len(built)))
    slam = min(0.17, length * 0.3)

    def pose(i: int) -> dict:
        now = (i + 1) / fps
        impact, zoom = 0.0, 0.0
        for n, line in enumerate(built):
            since = now - n * stagger
            holder = line["holder"]
            shown = since > 0
            for part in (holder, *line["parts"]):
                part.hide_render = not shown
            if not shown:
                continue
            after = since - slam
            if after < 0:                       # falling in: accelerate, then hit
                p = since / slam
                eased = p ** 2.2
                scale = start_scale + (0.90 - start_scale) * eased
                tip = math.radians(38) * (1 - eased) - math.radians(7) * eased
                roll = math.radians(-9 if n % 2 == 0 else 9) * (1 - eased)
                zoom = max(zoom, 0.16 * (1 - p) + 0.02)
            else:                               # damped spring back to rest
                ring = math.exp(-after * 13) * math.cos(after * 34)
                scale = 1.0 - 0.10 * ring
                tip = -math.radians(7) * ring
                roll = math.radians(2.0 if n % 2 == 0 else -2.0) * math.exp(-after * 9) * math.sin(after * 30)
                hit = math.exp(-after * 11)
                impact = max(impact, hit)
                zoom = max(zoom, 0.05 * math.exp(-after * 30))
            jolt = math.exp(-after * 14) if after >= 0 else 0.0
            holder.location = (0.10 * jolt * math.sin(after * 71), 0, line["z"] + 0.08 * jolt * math.cos(after * 57))
            holder.rotation_euler = (math.pi / 2 + tip, roll, 0)
            holder.scale = (scale, scale, scale)
            line["flash"].default_value = 0.85 * math.exp(-after * 22) if after >= 0 else 0.25 * since / slam
            # one glint crosses each line after it lands
            sweep = (after - 0.22) / max(min(0.55, length - slam - 0.25), 0.2)
            reach = line["width"] / 2 + line["height"]
            line["glint"].default_value = -reach + 2 * reach * sweep if 0 <= sweep <= 1 else -1000.0
        drift = _smooth(now / length)
        rig.scale = (1 + 0.035 * drift,) * 3
        rig.rotation_euler = (math.radians(2.5 - 3.5 * drift), 0, math.radians(-13 + 19 * drift))
        return {"impact": round(impact, 4), "zoom": round(zoom, 4)}

    return scene, pose


# --------------------------------------------------------------------------- synthwave grid
def _floor_material(color, second, pixel: float, eye: float, cell: float):
    """Neon grid drawn in the shader, filtered by hand so distant lines do not shimmer."""
    mat, sh = material("floor")
    x, y, _ = sh.split(sh.node("ShaderNodeNewGeometry").outputs["Position"])
    depth = sh.math("MAXIMUM", y, 1.0)
    travel = sh.value(0.0)
    width = 0.045

    def lines(coordinate, footprint):
        away = sh.mul(sh.math("ABSOLUTE", sh.sub(sh.math("FRACT", sh.add(sh.div(coordinate, cell), 0.5)), 0.5)), cell)
        covered = sh.sub(sh.mul(sh.add(width, footprint), 0.5), away)
        covered = sh.math("MINIMUM", sh.math("MAXIMUM", covered, 0.0), sh.math("MINIMUM", footprint, width))
        covered = sh.div(covered, footprint)
        crowd = sh.clamp(sh.sub(sh.mul(sh.div(footprint, cell), 1.6), 0.5))      # several lines in one pixel
        sharp = sh.add(sh.mul(covered, sh.sub(1.0, crowd)), sh.mul(width / cell, crowd))
        halo = sh.mul(sh.math("EXPONENT", sh.mul(away, -1.0 / (width * 3.2))), sh.sub(1.0, crowd))
        return sharp, halo

    across_sharp, across_halo = lines(sh.add(x, cell / 2), sh.mul(depth, pixel * 1.1))     # drive down a lane
    toward_sharp, toward_halo = lines(sh.add(y, travel), sh.mul(sh.mul(depth, depth), pixel * 1.1 / eye))
    line = sh.math("MAXIMUM", across_sharp, toward_sharp)
    halo = sh.math("MAXIMUM", across_halo, toward_halo)
    fog = sh.math("EXPONENT", sh.mul(depth, -1.0 / 75.0))
    neon = sh.vec("SCALE", lin(color), sh.mul(sh.add(sh.mul(line, 1.25), sh.mul(halo, 0.16)), fog))
    core = sh.vec("SCALE", lin(WHITE), sh.mul(sh.mul(sh.math("POWER", line, 3.0), 0.22), fog))
    ground = sh.ramp(sh.clamp(sh.div(depth, 60.0)), [(0.0, lin((0.030, 0.008, 0.075))), (1.0, lin((0.085, 0.012, 0.150)))])
    haze = sh.math("POWER", sh.clamp(sh.div(sh.sub(depth, 25.0), 300.0)), 0.8)
    shine = sh.math("EXPONENT", sh.mul(sh.math("POWER", sh.div(x, sh.add(sh.mul(depth, 0.13), 0.6)), 2.0), -1.0))
    ripple = sh.math("SINE", sh.mul(sh.add(y, travel), math.tau / cell))     # soft bands of reflected sun
    shine = sh.mul(sh.mul(shine, sh.add(0.6, sh.mul(ripple, 0.4))), sh.mul(sh.clamp(sh.div(depth, 45.0)), 0.17))
    total = sh.vec("ADD", ground, sh.vec("ADD", neon, core))
    total = sh.vec("ADD", total, sh.vec("SCALE", lin(shifted(color, 0.11, val=1.0)), shine))
    total = sh.vec("ADD", total, sh.vec("SCALE", lin(color), sh.mul(haze, 0.9)))
    sh.surface(sh.emission(total))
    return mat, travel


def _sun_material(radius: float, color):
    mat, sh = material("sun")
    _, up, _ = sh.split(sh.node("ShaderNodeTexCoord").outputs["Object"])       # the disc lies in its own XY plane
    height = sh.clamp(sh.add(sh.div(up, 2 * radius), 0.5))
    colour = sh.ramp(height, [(0.10, lin(shifted(color, -0.06, val=1.0))), (0.36, lin(color)),
                              (0.66, lin(shifted(color, 0.14, sat=0.82, val=1.0))),
                              (0.95, lin(shifted(color, 0.23, sat=0.72, val=1.0)))])
    phase = sh.value(0.0)
    stripe = sh.math("FRACT", sh.add(sh.mul(height, 13.0), phase))
    gap = sh.clamp(sh.mul(sh.sub(0.62, height), 1.45), 0.0, 0.66)      # wider toward the bottom
    solid = sh.math("GREATER_THAN", stripe, gap)
    sh.surface(sh.cut_out(sh.emission(colour, 1.05), solid))
    return mat, phase


def _sky(scene, color, sun_dir):
    sh = world(scene)
    direction = sh.node("ShaderNodeTexCoord").outputs["Generated"]
    _, _, z = sh.split(direction)
    sky = sh.ramp(sh.clamp(z), [
        (0.000, lin(mix(color, shifted(color, 0.14, val=1.0), 0.35))),
        (0.030, lin(shifted(color, -0.02, val=0.66))),
        (0.090, lin(shifted(color, -0.11, val=0.42))),
        (0.200, lin((0.11, 0.035, 0.24))),
        (0.420, lin((0.040, 0.022, 0.13))),
        (0.800, lin((0.012, 0.008, 0.055))),
    ])
    near = sh.clamp(sh.vec("DOT_PRODUCT", direction, tuple(sun_dir)))
    glow = sh.add(sh.mul(sh.math("POWER", near, 70.0), 0.34), sh.mul(sh.math("POWER", near, 14.0), 0.12))
    sky = sh.vec("ADD", sky, sh.vec("SCALE", lin(color), glow))
    node = sh.node("ShaderNodeBackground")
    sh.feed(sky, node.inputs["Color"])
    sh.tree.links.new(node.outputs[0], sh.out.inputs["Surface"])


def _octahedron(radius: float):
    r = radius
    verts = [(r, 0, 0), (-r, 0, 0), (0, r, 0), (0, -r, 0), (0, 0, r), (0, 0, -r)]
    faces = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    return mesh_from("star", verts, faces)


def _mountains(scene, second, rng):
    """Low-poly ranges either side of the sun: dark faces with glowing edges."""
    columns, rows = 15, 4
    dark = flat("rock", lin((0.045, 0.012, 0.105)))
    edge = flat("ridge", lin(mix(second, (0.3, 0.1, 0.8), 0.12)), 0.95)
    for side in (-1, 1):
        verts = []
        for r in range(rows):
            y = 128 + r * 11
            for c in range(columns):
                out = c / (columns - 1)
                x = side * (15 + out * 105 + (rng.uniform(-3, 3) if 0 < c < columns - 1 else 0))
                crest = (0.0, 0.55, 1.0, 0.62)[r]
                tall = crest * (2 + 23 * _smooth(out * 2.6) * rng.uniform(0.35, 1.0)) * (0.0 if c == 0 else 1.0)
                verts.append((x, y, max(tall, 0.0) - 0.05))
        faces = []
        for r in range(rows - 1):
            for c in range(columns - 1):
                a = r * columns + c
                quad = (a, a + 1, a + columns + 1, a + columns)
                quad = quad if side > 0 else quad[::-1]
                faces += [(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])]
        add_object(scene, "range", mesh_from("range", verts, faces), mat=dark)
        wire = add_object(scene, "wire", mesh_from("wire", [(x, y - 0.25, z) for x, y, z in verts], faces), mat=edge)
        modifier = wire.modifiers.new("edges", "WIREFRAME")
        modifier.thickness = 0.22
        modifier.use_even_offset = False


def build_grid(spec: dict):
    scene = new_scene(spec, transparent=False)
    color = srgb(spec["color"])
    second = shifted(color, -0.40, sat=0.85, val=1.0)
    rng = random.Random(7)
    eye, vertical = 1.7, math.radians(80)
    horizon = 0.555                                  # how far down the frame the horizon sits
    camera(scene, location=(0, 0, eye), angle=vertical, fit="VERTICAL", shift_y=horizon - 0.5)
    half_wide = math.tan(vertical / 2) * spec["width"] / spec["height"]
    pixel = 2 * half_wide / spec["width"]
    cell = 2.0

    floor_mat, travel = _floor_material(color, second, pixel, eye, cell)
    add_object(scene, "floor", mesh_from("floor", [(-400, 0, 0), (400, 0, 0), (400, 520, 0), (-400, 520, 0)],
                                         [(0, 1, 2, 3)]), mat=floor_mat)

    far = 200.0
    radius = half_wide * far * 0.66
    sun_z = eye + radius * 0.80
    sun_mat, phase = _sun_material(radius, color)
    ring = [(radius * math.cos(a), radius * math.sin(a), 0) for a in (math.tau * i / 160 for i in range(160))]
    add_object(scene, "sun", mesh_from("sun", ring, [tuple(range(160))]), location=(0, far, sun_z),
               rotation=(math.pi / 2, 0, 0), mat=sun_mat)
    _sky(scene, color, Vector((0, far, sun_z - eye)).normalized())
    _mountains(scene, second, rng)

    twinkle, star_mats = [], []
    for group in range(4):
        mat, sh = material(f"stars{group}")
        strength = sh.value(1.0)
        sh.surface(sh.emission(lin(mix(WHITE, second if group % 2 else color, 0.25)), strength))
        twinkle.append(strength)
        star_mats.append(mat)
    depth = 300.0
    per_pixel = pixel * depth
    shapes = []
    for group in range(4):
        for big in (0.75, 1.15, 1.7):
            mesh = _octahedron(per_pixel * big)
            mesh.materials.append(star_mats[group])
            shapes.append(mesh)
    weights = [6, 3, 1] * 4                              # mostly small ones
    placed = 0
    while placed < 130:                                 # stars, but none in front of the sun
        x = rng.uniform(-half_wide, half_wide) * depth
        z = eye + rng.uniform(0.07, horizon * 2 * math.tan(vertical / 2)) * depth
        if math.hypot(x / depth, (z - eye) / depth - (sun_z - eye) / far) < radius / far * 1.12:
            continue
        add_object(scene, "star", rng.choices(shapes, weights=weights)[0], location=(x, depth, z))
        placed += 1

    cells = max(1, round(spec["seconds"] * 3))        # whole squares and stripes per loop, so it joins up
    stripes = max(1, round(spec["seconds"] * 0.5))
    count = spec["frames"]

    def pose(i: int) -> dict:
        t = i / count
        travel.default_value = (t * cells * cell) % cell
        phase.default_value = (t * stripes) % 1.0
        for group, strength in enumerate(twinkle):
            strength.default_value = 0.72 + 0.38 * math.sin(math.tau * (t * (1 + group % 3) + group / 4))
        return {}

    return scene, pose


# --------------------------------------------------------------------------- neon tunnel
def _depth_glow(name: str, color, reach: float = 34.0, strength: float = 1.0):
    """Emission that dims with distance from the camera."""
    mat, sh = material(name)
    z = sh.node("ShaderNodeCameraData").outputs["View Z Depth"]
    fade = sh.math("EXPONENT", sh.mul(sh.math("MAXIMUM", sh.sub(z, 6.0), 0.0), -1.0 / reach))
    sh.surface(sh.emission(color, sh.mul(fade, strength)))
    return mat


def _ring_curve(name: str, radius: float, tube: float, arcs: int, gap: float, sides: int):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth, curve.bevel_resolution = tube, 2
    curve.use_fill_caps = True
    if not arcs:                                    # a closed polygon
        spline = curve.splines.new("POLY")
        spline.points.add(sides - 1)
        for i, point in enumerate(spline.points):
            a = math.tau * i / sides + math.pi / 2
            point.co = (radius * math.cos(a), 0, radius * math.sin(a), 1)
        spline.use_cyclic_u = True
        return curve
    span = math.tau / arcs - gap
    for arc in range(arcs):
        spline = curve.splines.new("POLY")
        steps = max(8, sides * 4 // arcs)
        spline.points.add(steps)
        for i, point in enumerate(spline.points):
            a = arc * math.tau / arcs + gap / 2 + span * i / steps
            point.co = (radius * math.cos(a), 0, radius * math.sin(a), 1)
    return curve


def build_tunnel(spec: dict):
    scene = new_scene(spec, transparent=False)
    color = srgb(spec["color"])
    second = shifted(color, -0.40, sat=0.85, val=1.0)
    third = shifted(color, -0.17, sat=0.85, val=1.0)
    rng = random.Random(11)
    cam = camera(scene, location=(0, 0, 0), angle=math.radians(94), fit="VERTICAL")

    sky = world(scene)
    direction = sky.node("ShaderNodeTexCoord").outputs["Generated"]
    _, forward, _ = sky.split(direction)
    ahead = sky.clamp(forward)
    back = sky.vec("ADD", lin((0.022, 0.006, 0.055)),
                   sky.vec("SCALE", lin(color), sky.add(sky.mul(sky.math("POWER", ahead, 600.0), 0.95),
                                                        sky.mul(sky.math("POWER", ahead, 36.0), 0.16))))
    back = sky.vec("ADD", back, sky.vec("SCALE", lin(mix(second, WHITE, 0.6)), sky.math("POWER", ahead, 6000.0)))
    node = sky.node("ShaderNodeBackground")
    sky.feed(back, node.inputs["Color"])
    sky.tree.links.new(node.outputs[0], sky.out.inputs["Surface"])

    spacing, period = 3.2, 4                           # ring colours repeat every `period` rings
    number = 32
    stretch = spacing * period
    loops = max(1, round(spec["seconds"] * 13.0 / stretch))
    travel = loops * stretch                            # distance flown in one loop
    colours = [color, second, color, third]
    ring_mats = [_depth_glow(f"ring{k}", lin(mix(colours[k], WHITE, 0.08)), 27.0, 1.2) for k in range(period)]
    soft_mats = [_depth_glow(f"soft{k}", lin(colours[k]), 18.0, 0.55) for k in range(period)]
    rings = []
    for k in range(number):
        kind = k % period
        if kind == 0:                                   # a solid hexagon marks every fourth ring
            curve = _ring_curve("hex", 3.55, 0.085, 0, 0.0, 6)
        else:
            curve = _ring_curve("arc", 3.3, 0.050, 3, math.radians(34), 24)
        obj = add_object(scene, f"ring{k}", curve, mat=ring_mats[kind])
        thin = _ring_curve("thin", 4.25, 0.018, 0, 0.0, 6)
        add_object(scene, f"inner{k}", thin, location=(0, spacing / 2, 0), parent=obj, mat=soft_mats[kind])
        rings.append(obj)

    # rails along the walls and sparks in the air; both repeat over the distance flown
    def bar(length: float, thick: float):
        t = thick / 2
        verts = [(x, y, z) for y in (-length / 2, length / 2) for x, z in ((-t, -t), (t, -t), (t, t), (-t, t))]
        faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
        return mesh_from("bar", verts, faces)

    long = travel * math.ceil(96.0 / travel)            # how far ahead things are laid out
    streaks = []
    rail_mats = [_depth_glow("rail0", lin(second), 30.0, 0.9), _depth_glow("rail1", lin(color), 30.0, 0.9)]
    step = travel / max(1, round(travel / 8.0))
    for corner in range(6):
        a = math.tau * corner / 6
        shape = bar(3.4, 0.045)
        shape.materials.append(rail_mats[corner % 2])
        for j in range(int(round(long / step))):
            obj = add_object(scene, "rail", shape)
            streaks.append((obj, 4.6 * math.cos(a), 4.6 * math.sin(a), j * step + (corner % 2) * step / 2))
    spark_shapes = []
    for k, tint in enumerate((mix(color, WHITE, 0.5), mix(second, WHITE, 0.5), WHITE)):
        shape = bar(1.1, 0.022)
        shape.materials.append(_depth_glow(f"spark{k}", lin(tint), 30.0, 1.0))
        spark_shapes.append(shape)
    for _ in range(int(travel * 2.2)):
        a, r = rng.uniform(0, math.tau), rng.uniform(1.3, 6.5)
        shape, start = spark_shapes[rng.randrange(3)], rng.uniform(0, travel)
        for again in range(round(long / travel)):     # the same sparks every loop length, so the loop joins
            obj = add_object(scene, "spark", shape)
            streaks.append((obj, r * math.cos(a), r * math.sin(a), start + again * travel))

    count = spec["frames"]

    def bend(y: float):                                 # the tunnel curves a little as it goes away
        return 0.55 * math.sin(math.tau * y / 60.0), 0.40 * (1 - math.cos(math.tau * y / 80.0))

    def pose(i: int) -> dict:
        t = i / count
        flown = t * travel
        roll = math.radians(7) * math.sin(math.tau * t)
        for k, obj in enumerate(rings):
            y = (k * spacing - flown) % (number * spacing) + 0.6
            bend_x, bend_z = bend(y)
            obj.location = (bend_x, y, bend_z)
            obj.rotation_euler = (0, y * 0.075, 0)
        for obj, x, z, start in streaks:
            y = (start - flown) % long + 0.3
            bend_x, bend_z = bend(y)
            obj.location = (x + bend_x, y, z + bend_z)
        cam.rotation_euler = (math.pi / 2, roll, 0)
        return {}

    return scene, pose


# --------------------------------------------------------------------------- entry
BUILDERS = {"title": build_title, "grid": build_grid, "tunnel": build_tunnel}


def render(spec: dict) -> None:
    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    scene, pose = BUILDERS[spec["kind"]](spec)
    meta = []
    count = spec["frames"]
    for i in spec.get("only") or range(count):
        meta.append(pose(i))
        scene.render.filepath = str(out / f"frame_{i + 1:04d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"EDITKIT frame {len(meta)}/{len(spec.get('only') or range(count))}", flush=True)
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if len(args) != 1:
        raise SystemExit("usage: blender_assets.py -- spec.json")
    render(json.loads(Path(args[0]).read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
