"""Blender (bpy) renderer for polyhedral motifs. It runs inside Blender (it imports bpy) and is started by
scenes.py and render_valleys.py; do not import or run it with plain Python. Run as:
    blender -b -P blender_scene.py -- scene.json out.png
scene.json: {"polyhedra": [{"verts": [[x,y,z],...], "color": "#hex", "alpha": 0.45}],
             "atoms": [{"pos": [x,y,z], "r": 0.15, "color": "#hex", "name": "optional"}],
             "bonds": [{"a": [..], "b": [..], "r": 0.03, "color": "#hex"}],
             "view": [vx, vy, vz], "up": [0,0,1], "size_px": [w, h], "ortho_scale": 4.0}
Writes out.png (transparent) and out.json with the image coordinates (0..1, origin bottom-left) of named atoms."""
import json
import sys

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
spec = json.load(open(argv[0]))
out = argv[1]


def rgb(h):
    """Convert a hex color string to linear RGBA floats (sRGB gamma 2.2)."""
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [x ** 2.2 for x in c] + [1.0]          # sRGB -> linear


# empty scene, Cycles renderer, transparent film, output size and PNG format
bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
scn.render.engine = "CYCLES"
scn.cycles.samples = int(spec.get("samples", 96))
scn.cycles.use_denoising = True
scn.render.film_transparent = True
scn.view_settings.view_transform = "Standard"
w, h = spec.get("size_px", [1200, 900])
scn.render.resolution_x, scn.render.resolution_y = w, h
scn.render.image_settings.file_format = "PNG"
scn.render.image_settings.color_mode = "RGBA"

# white world background as ambient light
world = bpy.data.worlds.new("w"); scn.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = float(spec.get("world", 0.6))


def material(name, color, alpha=1.0, rough=0.55, glass=False):
    """Return a Principled BSDF material of the given hex color, alpha and roughness (glass is not used)."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = rgb(color)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = 0.25
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
        try:
            m.surface_render_method = "BLENDED"
        except AttributeError:
            pass
    return m


def add_mesh(name, verts, faces, mat):
    """Create a mesh object from verts and faces, link it to the scene, give it material mat and return it."""
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    ob = bpy.data.objects.new(name, me); scn.collection.objects.link(ob); ob.data.materials.append(mat)
    return ob


# polyhedra: convex hull of the vertices; their edges are added to the bonds as thin cylinders
for i, p in enumerate(spec.get("polyhedra", [])):
    bm = bmesh.new()
    for v in p["verts"]:
        bm.verts.new(v)
    bmesh.ops.convex_hull(bm, input=bm.verts)
    me = bpy.data.meshes.new(f"poly{i}"); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(f"poly{i}", me); scn.collection.objects.link(ob)
    ob.data.materials.append(material(f"pm{i}", p["color"], p.get("alpha", 0.45), rough=0.35))
    # edges as thin cylinders
    ec = p.get("edge_color", "#6E675F")
    for e in me.edges:
        a, b = (me.vertices[k].co for k in e.vertices)
        spec.setdefault("bonds", []).append({"a": list(a), "b": list(b), "r": p.get("edge_r", 0.018), "color": ec})

# atoms as smooth spheres
for i, a in enumerate(spec.get("atoms", [])):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=a["r"], location=a["pos"], segments=48, ring_count=24)
    ob = bpy.context.active_object; bpy.ops.object.shade_smooth()
    ob.data.materials.append(material(f"am{i}", a["color"], a.get("alpha", 1.0), rough=a.get("rough", 0.45)))

# ellipsoids: unit spheres scaled by their radii
for i, e in enumerate(spec.get("ellipsoids", [])):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=e["pos"], segments=64, ring_count=32)
    ob = bpy.context.active_object; bpy.ops.object.shade_smooth()
    ob.scale = e["radii"]
    ob.data.materials.append(material(f"em{i}", e["color"], e.get("alpha", 1.0), rough=0.4))

for i, m in enumerate(spec.get("meshes", [])):            # explicit smooth meshes (orbital lobes)
    ob = add_mesh(f"mesh{i}", [tuple(v) for v in m["verts"]], m["faces"],
                  material(f"mm{i}", m["color"], m.get("alpha", 1.0), rough=0.35))
    for poly in ob.data.polygons:
        poly.use_smooth = True

for i, p in enumerate(spec.get("slabs", [])):          # thin translucent planes (corners given in order)
    c = [Vector(v) for v in p["corners"]]
    add_mesh(f"slab{i}", [tuple(v) for v in c], [list(range(len(c)))],
             material(f"sm{i}", p["color"], p.get("alpha", 0.2), rough=0.8))

# bonds as cylinders between their end points
for i, b in enumerate(spec.get("bonds", [])):
    A, B = Vector(b["a"]), Vector(b["b"]); d = B - A
    bpy.ops.mesh.primitive_cylinder_add(radius=b["r"], depth=d.length, location=(A + B) / 2, vertices=16)
    ob = bpy.context.active_object
    ob.rotation_mode = "QUATERNION"; ob.rotation_quaternion = d.to_track_quat("Z", "Y")
    ob.data.materials.append(material(f"bm{i}", b["color"], 1.0, rough=0.6))

# camera: orthographic, looking along -view at the scene centre
pts = [Vector(a["pos"]) for a in spec.get("atoms", [])] or [Vector((0, 0, 0))]
centre = Vector(spec.get("centre", list(sum(pts, Vector()) / len(pts))))
view = Vector(spec.get("view", [0.4, -0.8, 0.45])).normalized()
cam_data = bpy.data.cameras.new("cam"); cam_data.type = "ORTHO"; cam_data.ortho_scale = spec.get("ortho_scale", 4.0)
cam = bpy.data.objects.new("cam", cam_data); scn.collection.objects.link(cam); scn.camera = cam
cam.location = centre + 20 * view
cam.rotation_mode = "QUATERNION"
cam.rotation_quaternion = (-view).to_track_quat("-Z", "Z" if abs(view.z) < 0.95 else "Y")

# lights: soft key upper-left, fill right, rim
for name, loc, e, s in (("key", (-6, -5, 9), float(spec.get("key", 500)), 6), ("fill", (7, -6, 3), 160, 8), ("rim", (2, 8, 6), 160, 5)):
    L = bpy.data.lights.new(name, "AREA"); L.energy = e; L.size = s
    o = bpy.data.objects.new(name, L); o.location = centre + Vector(loc); scn.collection.objects.link(o)
    o.rotation_mode = "QUATERNION"; o.rotation_quaternion = (centre - o.location).to_track_quat("-Z", "Y")

scn.render.filepath = out
bpy.ops.render.render(write_still=True)

# write the image coordinates (0..1) of the named atoms and points next to the PNG
coords = {}
for a in spec.get("atoms", []) + spec.get("points", []):
    if a.get("name"):
        v = world_to_camera_view(scn, cam, Vector(a["pos"]))
        coords[a["name"]] = [v.x, v.y]
json.dump(coords, open(out.rsplit(".", 1)[0] + ".json", "w"), indent=1)
