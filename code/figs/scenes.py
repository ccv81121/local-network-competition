"""Scene specifications for the Blender renders of the structure insets, and the runner that produces them.
Each scene function returns a dict (polyhedra, atoms, bonds, view, ...) that blender_scene.py renders.
usage: python scenes.py [name ...]  (default: every entry of SCENES). It is ordinary Python: for each name it writes
<name>_scene.json and starts Blender in the background (blender on PATH or at the install paths in blender())
on blender_scene.py, which writes <name>.png (and <name>.json with atom image coordinates) into renders/.
fig1_framework.py, fig1_data.py and fig3_compose.py read these renders."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "figures" / "renders"
OUT.mkdir(parents=True, exist_ok=True)
LIGAND, ASITE = "#D9A21B", "#B8AFA3"
O_SMALL = "#8F8A84"      # vertex O in small insets: mid grey, visible on white
OCT = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)


def rz(t):
    """Return the 3 x 3 rotation matrix about z by the angle t (rad)."""
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rx(t):
    """Return the 3 x 3 rotation matrix about x by the angle t (rad)."""
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def octa(spec, c, R=np.eye(3), shared=(), face="#E4DFD8", alpha=0.95, atom="#F2F2F2", r=0.09):
    """Append to the scene spec an octahedron centered at c (vertices OCT rotated by R) and its vertex
    atoms except those in shared; return the vertices."""
    v = np.asarray(c) + OCT @ R.T
    spec["polyhedra"].append({"verts": v.tolist(), "color": face, "alpha": alpha, "edge_color": "#A89F94",
                              "edge_r": 0.016})
    for p in v:
        if not any(np.allclose(p, s, atol=1e-6) for s in shared):
            spec["atoms"].append({"pos": p.tolist(), "r": r, "color": atom})
    return v


def corner_pair(tilt=11.0, a_site=True):
    """Return the scene spec of two corner-sharing octahedra tilted by tilt (deg) in antiphase, with the
    shared ligand in gold and, if a_site, an A cation."""
    t = np.radians(tilt)
    s = {"polyhedra": [], "atoms": [], "bonds": [], "view": [0.30, -0.85, 0.45], "ortho_scale": 4.6, "samples": 48,
         "size_px": [1400, 1000]}
    shared = np.array([1.0, 0.0, 0.0])
    R1, R2 = rz(t) @ rx(t / 2), rz(-t) @ rx(-t / 2)
    c1, c2 = shared - R1 @ OCT[0], shared - R2 @ OCT[1]
    octa(s, c1, R1, [shared], face="#C9634B", atom=O_SMALL, r=0.12); octa(s, c2, R2, [shared], face="#E9A58E", atom=O_SMALL, r=0.12)
    s["atoms"].append({"pos": shared.tolist(), "r": 0.15, "color": LIGAND, "name": "shared", "rough": 0.35})
    if a_site:
        A = (c1 + c2) / 2 + np.array([0, 1.15, 0.95])
        s["atoms"].append({"pos": A.tolist(), "r": 0.24, "color": ASITE, "name": "A"})
    s["centre"] = ((c1 + c2) / 2).tolist()
    return s


def edge_pair():
    """Return the scene spec of two edge-sharing octahedra with the two shared ligands in gold."""
    s = {"polyhedra": [], "atoms": [], "bonds": [], "view": [0.30, -0.85, 0.44], "ortho_scale": 4.0, "samples": 48,
         "size_px": [1400, 1000]}
    c1, c2 = np.zeros(3), np.array([1.0, 1.0, 0.0])
    sh = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0])]
    octa(s, c1, shared=sh, face="#C9634B", atom=O_SMALL, r=0.12); octa(s, c2, shared=sh, face="#E9A58E", atom=O_SMALL, r=0.12)
    for i, p in enumerate(sh):
        s["atoms"].append({"pos": p.tolist(), "r": 0.15, "color": LIGAND, "name": f"shared{i}", "rough": 0.35})
    s["centre"] = ((c1 + c2) / 2).tolist()
    return s


def framework(theta=12.0, zlow=-2.5, nx=5, ny=4):
    """Fig. 1a centre: an nx x ny layer of corner-sharing octahedra (perovskite-like, alternating in-plane rotation
    by theta degrees). The two octahedra that share the gold ligand are coloured; the rest of the network is neutral."""
    t = np.radians(theta); sp = 2 * np.cos(t)
    s = {"polyhedra": [], "atoms": [], "bonds": [], "slabs": [], "points": [], "meshes": [],
         "view": [0.18, -0.55, 0.82], "ortho_scale": 7.6 * max(1.0, nx / 3), "size_px": [2600, 1800], "samples": 64}
    ia = (nx - 1) // 2 if nx > 3 else 1
    hi = {(ia, 1 if ny > 2 else 0): "#C9634B", (ia + 1, 1 if ny > 2 else 0): "#E9A58E"}
    shared = None; centres = {}
    for i in range(nx):
        for j in range(ny):
            c = np.array([i * sp, j * sp, 0.0]); centres[(i, j)] = c
            R = rz(t if (i + j) % 2 == 0 else -t)
            v = c + OCT @ R.T
            col = hi.get((i, j), "#E4DFD8")
            s["polyhedra"].append({"verts": v.tolist(), "color": col, "alpha": 0.93,
                                   "edge_color": "#8E5A4A" if (i, j) in hi else "#B9B1A6", "edge_r": 0.011})
            for q in v:
                s["atoms"].append({"pos": q.tolist(), "r": 0.085, "color": "#F2F2F2", "rough": 0.5})
    (k1, k2) = sorted(hi)
    c1, c2 = centres[k1], centres[k2]
    R1 = rz(t if (k1[0] + k1[1]) % 2 == 0 else -t)
    shared = c1 + R1 @ OCT[0]
    s["atoms"].append({"pos": shared.tolist(), "r": 0.16, "color": LIGAND, "name": "shared", "rough": 0.3})
    s["points"].append({"name": "ghost", "pos": (shared + np.array([0.0, -0.55, 0.0])).tolist()})
    xs, ys = (-1.35, (nx - 1) * sp + 1.35), (-1.35, (ny - 1) * sp + 1.35)
    for name, q in (("c1", c1), ("c2", c2), ("lvl_l", [c1[0], c1[1], zlow]), ("lvl_r", [c2[0], c2[1], zlow]),
                    ("orb", [shared[0], shared[1], zlow]), ("low_r", [xs[1], ys[0], zlow]),
                    ("low_l", [xs[0], ys[0], zlow]), ("top_r", [xs[1], ys[0], -1.0])):
        s["points"].append({"name": name, "pos": list(map(float, q))})
    s["centre"] = [(nx - 1) * sp / 2, (ny - 1) * sp / 2, 0.0]
    return s


def zoom_pair(theta=16.0):
    """Two corner-sharing octahedra: start (straight, faint outline) and after antiphase rotation (solid).
    Bonds keep their length; the shared ligand moves sideways."""
    t = np.radians(theta)
    s = {"polyhedra": [], "atoms": [], "bonds": [], "points": [], "samples": 64, "size_px": [1600, 1300],
         "view": [0.0, -0.42, 0.91], "ortho_scale": 5.2, "centre": [0.0, 0.1, 0.0]}
    for sgn, col in ((-1, "#C9634B"), (1, "#E9A58E")):
        c0 = np.array([sgn * 1.0, 0, 0])
        s["polyhedra"].append({"verts": (c0 + OCT).tolist(), "color": "#FFFFFF", "alpha": 0.12,
                               "edge_color": "#B9B1A6", "edge_r": 0.01})
        R = rz(-sgn * t)
        c = np.array([sgn * np.cos(t), 0, 0])
        v = c + OCT @ R.T
        s["polyhedra"].append({"verts": v.tolist(), "color": col, "alpha": 0.95, "edge_color": "#8E5A4A",
                               "edge_r": 0.014})
        for q in v:
            if abs(q[0]) > 1e-6 or abs(q[2]) > 1e-6:
                s["atoms"].append({"pos": q.tolist(), "r": 0.09, "color": "#F2F2F2"})
    sh1 = np.array([0.0, np.sin(t), 0.0])
    s["atoms"].append({"pos": sh1.tolist(), "r": 0.15, "color": LIGAND, "name": "shared", "rough": 0.3})
    s["atoms"].append({"pos": [0, 0, 0], "r": 0.15, "color": LIGAND, "alpha": 0.3, "name": "shared0"})
    for name, q in (("cL", [-np.cos(t), 0, 0]), ("cR", [np.cos(t), 0, 0])):
        s["points"].append({"name": name, "pos": q})
    return s


SCENES = {"framework": framework, "zoom_pair": zoom_pair, "edge_pair": edge_pair,
          "corner_pair_plain": lambda: corner_pair(a_site=False)}


def blender():
    """Return the path of the Blender executable (on PATH or at an install location) and exit if there is none."""
    for p in (shutil.which("blender"), r"D:\Tools\blender-4.5.10-windows-x64\blender.exe",
              r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"):
        if p and Path(p).exists():
            return p
    raise SystemExit("blender not found")


if __name__ == "__main__":
    for name in sys.argv[1:] or SCENES:
        spec = SCENES[name]()
        js = OUT / f"{name}_scene.json"
        js.write_text(json.dumps(spec))
        if "meta" in spec:
            (OUT / f"{name}_meta.json").write_text(json.dumps(spec["meta"]))
        subprocess.run([blender(), "-b", "-P", str(HERE / "blender_scene.py"), "--", str(js), str(OUT / f"{name}.png")],
                       check=True, stdout=subprocess.DEVNULL)
        print(name, "->", OUT / f"{name}.png")
