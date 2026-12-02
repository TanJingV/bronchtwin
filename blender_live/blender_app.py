"""Blender 5.0 live viewer for the MuJoCo bronchoscope sim.

Run from the project launcher: python launch.py.
The launcher supplies scene paths, state and input ports, and frame channels.
"""

from __future__ import annotations

import json
import math
import os
import socket
import struct
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

try:
    import bpy
except ModuleNotFoundError as exc:
    if exc.name != 'bpy' or __name__ != '__main__':
        raise
    # There is one launch path and one physical controller in BronchTwin.
    import runpy
    project = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project))
    runpy.run_path(str(project / 'launch.py'), run_name='__main__')
    raise SystemExit(0)
import blf
from mathutils import Quaternion, Vector

HERE = Path(__file__).resolve().parent
EXTERNAL = os.environ.get('BRONCHTWIN_EXTERNAL') == '1'
NATIVE_PANEL = EXTERNAL and os.environ.get('BRONCHTWIN_NATIVE_CONTROLS', '1') != '0'
NATIVE_CONTROLS = None
SCENE_DIR = Path(os.environ.get('BRONCHTWIN_SCENE_DIR', str(HERE)))
MANIFEST_PATH = SCENE_DIR / "scene_manifest.json"
OUT_DIR = SCENE_DIR / "out"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
TWIN_INPUT = TWIN_FRAMES = None

CMD_ADDR = ("127.0.0.1", 9871)
STATE_PORT = int(os.environ.get('BRONCHTWIN_STATE_PORT', '9872'))

FEED_RATE = 0.05       # m/s
BEND_RATE = 90.0       # deg/s
DIR_RATE = 180.0       # deg/s
WIRE_RATE = 3.0        # mm/s pull per held key


def parse_args():
    argv = sys.argv
    idx = argv.index("--") if "--" in argv else len(argv)
    args = argv[idx + 1:]
    return {
        "smoke": "--smoke" in args,
        "xray": "--xray" in args,
        "closeup": "--closeup" in args,
        "fly": "--fly" in args,
        "tag": next((a.split("=", 1)[1] for a in args
                     if a.startswith("--tag=")), ""),
        "cmd": json.loads(next((a.split("=", 1)[1] for a in args
                                if a.startswith("--cmd=")), "null")),
        "wait": float(next((a.split("=", 1)[1] for a in args
                            if a.startswith("--wait=")), "2.0")),
    }


ARGS = parse_args()
MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
NBODY = MANIFEST["nbody"]
CHAIN = MANIFEST["robot_chain_ids"]
ACT0 = MANIFEST["active_start_index"]
TUBE_GEOMS = MANIFEST["tube_geoms"]
NTUBE = len(TUBE_GEOMS)
WIRE_BASELINE = MANIFEST.get("wire_baseline", [0.02699] * 3 + [0.05399] * 3)
# tube geoms split into passive/active by body chain position
_CHAIN_POS = {b: i for i, b in enumerate(CHAIN)}
N_PASS_GEOMS = sum(1 for g in TUBE_GEOMS
                   if _CHAIN_POS.get(g["body_id"], 10**9) < ACT0)

# ---------------------------------------------------------------- state I/O

_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
_sock.setblocking(False)
try:
    _sock.bind(("127.0.0.1", STATE_PORT))
except OSError:
    if EXTERNAL:
        raise RuntimeError(f'BronchTwin state port {STATE_PORT} is already occupied')

HEADER = struct.Struct("<8d")
STATE = {"sim_time": 0.0, "rtf": 0.0, "ncon": 0.0, "frame": 0.0,
         "flags": 0.0, "feed_actual": 0.0, "feed_target": 0.0,
         "min_cdist": 9.999, "xpos": None, "xquat": None, "tip": None,
         "ctrl": None, "ten": None, "force": None, "tube": None,
         "echo": {}, "have": False}


def poll_state():
    """Drain the socket, keep newest packet."""
    latest = None
    while True:
        try:
            msg, _ = _sock.recvfrom(65535)
            latest = msg
        except (BlockingIOError, OSError):
            break
    if latest is None:
        return False
    t0 = time.perf_counter()
    import numpy as np
    (STATE["sim_time"], STATE["rtf"], STATE["ncon"], STATE["frame"],
     STATE["flags"], STATE["feed_actual"], STATE["feed_target"],
     STATE["min_cdist"]) = HEADER.unpack_from(latest)
    off = HEADER.size
    xpos = np.frombuffer(latest, dtype=np.float32, count=NBODY * 3, offset=off)
    off += NBODY * 12
    xquat = np.frombuffer(latest, dtype=np.float32, count=NBODY * 4, offset=off)
    off += NBODY * 16
    tip = np.frombuffer(latest, dtype=np.float32, count=3, offset=off)
    off += 12
    ctrl = np.frombuffer(latest, dtype=np.float32, count=7, offset=off)
    off += 28
    ten = np.frombuffer(latest, dtype=np.float32, count=6, offset=off)
    off += 24
    force = np.frombuffer(latest, dtype=np.float32, count=6, offset=off)
    off += 24
    # packet layout: centers (NTUBE*3) then axes (NTUBE*3)
    centers = np.frombuffer(latest, dtype=np.float32, count=NTUBE * 3,
                            offset=off)
    off += NTUBE * 12
    axes = np.frombuffer(latest, dtype=np.float32, count=NTUBE * 3,
                         offset=off)
    off += NTUBE * 12
    tube = np.concatenate(
        [centers.reshape(NTUBE, 3), axes.reshape(NTUBE, 3)], axis=1)
    try:
        echo = json.loads(latest[off:].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        echo = {}
    STATE.update(xpos=xpos, xquat=xquat, tip=tip, ctrl=ctrl, ten=ten,
                 force=force, tube=tube, echo=echo, have=True)
    STATE['_received_ns'] = time.monotonic_ns()
    STATE["parse_ms"] = (time.perf_counter() - t0) * 1000.0
    return True


def send_command(cmd):
    if EXTERNAL:
        return  # Integrated motion goes exclusively through the V1 compass.
    try:
        _sock.sendto(json.dumps(cmd).encode("utf-8"), CMD_ADDR)
    except OSError:
        pass


def home_state():
    import numpy as np
    STATE.update(
        xpos=np.asarray(MANIFEST["home_xpos"], dtype=np.float32),
        xquat=np.asarray(MANIFEST["home_xquat"], dtype=np.float32),
        tip=np.asarray(MANIFEST["home_tip"], dtype=np.float32),
        tube=default_tube(), have=True)


def default_tube():
    """Home-pose tube geom centers/axes from the manifest (world frame,
    matches physics_server.home_tube_state)."""
    import numpy as np
    return np.asarray(MANIFEST["home_tube"], dtype=np.float32)


def tube_gate():
    """Blender-side numeric gate on the rendered tube polylines:
    max consecutive spacing <= 22.5 mm, max interior turn < 35 deg,
    last point within 3 mm of tip_center."""
    import numpy as np
    ok = True
    for si, sp in enumerate(TUBE.data.splines):
        pts = np.asarray([p.co[:3] for p in sp.points])
        d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        max_sp = float(d.max()) * 1e3
        v1 = pts[1:-1] - pts[:-2]
        v2 = pts[2:] - pts[1:-1]
        n1 = np.linalg.norm(v1, axis=1)
        n2 = np.linalg.norm(v2, axis=1)
        m = (n1 > 1e-5) & (n2 > 1e-5)   # ignore duplicated joint points
        max_ang = 0.0
        if m.any():
            c = np.einsum("ij,ij->i", v1, v2)[m] / (n1[m] * n2[m])
            max_ang = float(np.degrees(
                np.arccos(np.clip(c, -1, 1)).max()))
        last = pts[-1]
        res = (f"[tube-gate spline{si}] max_sp={max_sp:.2f}mm "
               f"max_turn={max_ang:.1f}deg npts={len(pts)}")
        if max_ang >= 35.0:
            wi = int(np.argmax(np.degrees(
                np.arccos(np.clip(
                    np.einsum("ij,ij->i", v1, v2)[m] / (n1[m]*n2[m]),
                    -1, 1)))))
            j = np.nonzero(m)[0][wi] + 1
            res += (f" worst@pt{j}: "
                    f"{np.round(pts[j-1],5)} {np.round(pts[j],5)} "
                    f"{np.round(pts[j+1],5)}")
        if si == 1:
            dtip = float(np.linalg.norm(
                last - np.asarray(STATE["tip"]))) * 1e3
            res += f" last_to_tip={dtip:.2f}mm"
            ok = ok and dtip <= 3.0
        ok = ok and max_sp <= 22.5 and max_ang < 35.0
        print(res + (" OK" if ok else " FAIL"))
        if not ok:
            for i in (0, 1, 2, -3, -2, -1):
                print(f"   pt[{i}] = {tuple(round(v,4) for v in pts[i])}")
    return ok


# ---------------------------------------------------------------- scene build

EMPTIES = {}
EXT_CENTER = Vector((0.31, 0.015, 1.05))
EXT_CAM = None
TUBE = None
TIP_DOT = None
TIP_CAM = None
TIP_STAB = {"body": 0, "pos": None, "quat": None, "p": None, "q": None,
            "t": 0.0}
TIP_LAMP = {"light": None, "e0": 0.015, "k": 1.0, "d": 0.05}
# auto-exposure of the head lamp: energy ~ (nearest wall distance)^2 so the
# wall brightness stays constant (real endoscopes have automatic gain);
# without it the view whites out whenever the lens is a few mm from tissue.
LAMP_BACK = -0.00025     # m: LED centres just outside the rendered tip windows
LAMP_D_REF = 0.008       # m: distance at which energy == e0 (tuned for lumen view)
LAMP_K_MIN, LAMP_K_MAX = 0.3, 9.0
LAMP_D_FLOOR = 0.003     # m: ignore wall distances below this (contact chatter)
LAMP_TAU_CLOSE, LAMP_TAU_OPEN = 0.03, 0.30  # s, log-distance low-pass
LAMP_RELEASE_TAU = 0.15  # s, slow brighten (instant darken)
POS_FC_MIN, POS_BETA = 1.0, 0.04    # Hz, Hz per (mm/s)
ROT_FC_MIN, ROT_BETA = 2.0, 0.08    # Hz, Hz per (deg/s)
TIP_STAB_TAU = 0.06      # s, endoscope camera low-pass (0 = rigid)
BRONCH_OBJ = None
BRONCH_MATS = {}
BRONCH_L = None            # left-view copy of the bronchus (own material)
# bronchus opacity levels, set separately for the left and right view
OPACITY_LEVELS = (1.0, 0.6, 0.35, 0.18, 0.08)
OPAC = {"left": 2, "right": 0, "mats": {}}


def mat_bronchus():
    from mucosa_material import create_mucosa_material
    # One material in live and offline views; use sub-millimetre scattering.
    sss = os.environ.get("BLENDLIVE_SSS", "0.0,0.0003").split(",")
    return create_mucosa_material(subsurface_weight=float(sss[0]),
                                   subsurface_scale=float(sss[1]))


def mat_bronchus_xray():
    m = bpy.data.materials.new("bronchus_xray")
    m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs["Base Color"].default_value = (0.6, 0.15, 0.15, 1)
    bsdf.inputs["Roughness"].default_value = 0.4
    bsdf.inputs["Alpha"].default_value = 0.18
    m.surface_render_method = 'DITHERED'
    return m


def mat_light_window():
    m = bpy.data.materials.new("tip_light_window")
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs["Base Color"].default_value = (1.0, 0.93, 0.75, 1)
    b.inputs["Roughness"].default_value = 0.2
    try:
        b.inputs["Emission Color"].default_value = (1.0, 0.9, 0.7, 1)
        b.inputs["Emission Strength"].default_value = 3.0
    except Exception:
        pass
    return m


def mat_simple(name, color, metallic=0.0, rough=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m


def set_bronch_opacity(side, idx):
    idx %= len(OPACITY_LEVELS)
    OPAC[side] = idx
    m = OPAC["mats"].get(side)
    if m is None:
        return
    a = OPACITY_LEVELS[idx]
    bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs["Alpha"].default_value = a
    try:
        m.surface_render_method = 'DITHERED' if a >= 0.999 else 'BLENDED'
    except Exception:
        pass
    try:
        m.use_transparency_overlap = a < 0.999   # see the far wall through the near one
    except Exception:
        pass
    try:
        m.show_transparent_back = a < 0.999
    except Exception:
        pass


def build_scene():
    global TUBE, TIP_DOT, TIP_CAM, BRONCH_OBJ, EXT_CENTER, EXT_CAM, BRONCH_L
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    sc = bpy.context.scene
    # EEVEE viewport: avoid temporally unstable screen-space effects that show
    # up as flashing tiles during fast camera/object motion
    for _attr, _val in (("use_raytracing", False), ("use_fast_gi", False),
                        ("use_shadow_jitter_viewport", False)):
        try:
            setattr(sc.eevee, _attr, _val)
        except Exception:
            pass
    for _kv in filter(None, os.environ.get("BLENDLIVE_EEVEE", "").split(",")):
        _k, _v = _kv.split("=")
        try:
            setattr(sc.eevee, _k, type(getattr(sc.eevee, _k))(float(_v)))
        except Exception as _e:
            print(f"[eevee-env] {_k}: {_e}")
    sc.unit_settings.system = 'METRIC'
    sc.unit_settings.length_unit = 'METERS'

    for bid, name in enumerate(MANIFEST["body_names"]):
        e = bpy.data.objects.new(f"b_{bid}_{name}", None)
        e.empty_display_size = 0.005
        e.rotation_mode = 'QUATERNION'
        sc.collection.objects.link(e)
        EMPTIES[bid] = e

    m_bronch = mat_bronchus()
    m_xray = mat_bronchus_xray()
    BRONCH_MATS["tissue"] = m_bronch
    BRONCH_MATS["xray"] = m_xray
    m_metal = mat_simple("brushed_metal", (0.35, 0.37, 0.4), 0.85, 0.35)
    m_base = mat_simple("base_gray", (0.28, 0.3, 0.34), 0.4, 0.55)
    m_tube_p = mat_simple("tube_passive", (0.05, 0.05, 0.06), 0.1, 0.4)
    m_tube_a = mat_simple("tube_active", (0.02, 0.35, 0.12), 0.1, 0.4)
    m_tip = mat_simple("tip_metal", (0.7, 0.72, 0.78), 1.0, 0.2)

    import numpy as np
    for g in MANIFEST["mesh_geoms"]:
        with np.load(g["npz_path"]) as z:
            verts = z["verts"].tolist()
            faces = z["faces"].tolist()
        me = bpy.data.meshes.new(f"me_{g['mesh_name']}")
        me.from_pydata(verts, [], faces)
        me.update()
        for poly in me.polygons:
            poly.use_smooth = True
        obj = bpy.data.objects.new(f"mesh_{g['geom_name'] or g['mesh_name']}",
                                   me)
        sc.collection.objects.link(obj)
        obj.parent = EMPTIES[g["body_id"]]
        obj.location = g["pos"]
        obj.rotation_mode = 'QUATERNION'
        obj.rotation_quaternion = Quaternion(g["quat"])
        if g["mesh_name"] == "visual_mesh" or g.get('geom_name') == 'bronchial_visual':
            # Do not average normals across the STL's sharp fold-backs:
            # opposing faces otherwise produce black triangular patches.
            # This splits shading normals only, preserving all mesh vertices.
            me.set_sharp_from_angle(angle=math.radians(60.))
            me.materials.append(m_bronch)
            BRONCH_OBJ = obj
        elif g["mesh_name"] in ("qudong1", "qudong2"):
            me.materials.append(m_metal)
        else:
            me.materials.append(m_base)

    # separate bronchus object for the left view (shares the mesh) so the two
    # views can have different opacity; each object owns its material
    if BRONCH_OBJ is None:
        raise RuntimeError('Scene manifest is missing the bronchial_visual mesh')
    BRONCH_L = bpy.data.objects.new("bronchus_left", BRONCH_OBJ.data)
    sc.collection.objects.link(BRONCH_L)
    BRONCH_L.parent = BRONCH_OBJ.parent
    BRONCH_L.location = BRONCH_OBJ.location
    BRONCH_L.rotation_mode = 'QUATERNION'
    BRONCH_L.rotation_quaternion = BRONCH_OBJ.rotation_quaternion
    BRONCH_L.hide_render = True          # offline renders use BRONCH_OBJ only
    for _o, _side in ((BRONCH_OBJ, "right"), (BRONCH_L, "left")):
        _m = m_bronch if _side == "right" else mat_bronchus()
        _o.material_slots[0].link = 'OBJECT'
        _o.material_slots[0].material = _m
        OPAC["mats"][_side] = _m
        set_bronch_opacity(_side, OPAC[_side])
    if ARGS["smoke"]:
        set_bronch_opacity("right", 0)

    # robot tube: smooth NURBS through the capsule chain joints (one point per
    # joint; the old POLY with doubled joints showed facets at strong bends)
    cu = bpy.data.curves.new("robot_tube", 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = 1.0            # per-point .radius carries the radius
    cu.bevel_resolution = 8
    cu.materials.append(m_tube_p)
    cu.materials.append(m_tube_a)
    n_pass = N_PASS_GEOMS + 1
    n_act = (NTUBE - N_PASS_GEOMS) + 1
    for npts, mi in ((n_pass, 0), (n_act, 1)):
        sp = cu.splines.new('NURBS')
        sp.points.add(npts - 1)
        for p in sp.points:
            p.radius = 0.00175
        sp.order_u = min(4, npts)
        sp.use_endpoint_u = True
        sp.resolution_u = 4
        sp.material_index = mi
    TUBE = bpy.data.objects.new("robot_tube", cu)
    sc.collection.objects.link(TUBE)

    # distal tip: rigid cap with lens, two light windows and a working-channel
    # opening on the front face. Local frame = camera frame (looks along -Z),
    # origin on the lens plane, body extends backwards (+Z) over the tube end.
    import bmesh
    from mathutils import Matrix
    me = bpy.data.meshes.new("tip_dot")
    bm = bmesh.new()
    r_t = MANIFEST["tube_radius"]

    def cyl(r, z0, z1, mat, cx=0.0, cy=0.0, seg=28):
        ret = bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=seg, radius1=r,
            radius2=r, depth=abs(z1 - z0),
            matrix=Matrix.Translation((cx, cy, (z0 + z1) / 2)))
        for f in {f for v in ret["verts"] for f in v.link_faces}:
            f.material_index = mat
            f.smooth = True

    cyl(r_t, 0.0, 0.0050, 0)                       # rigid cap
    cyl(r_t * 1.0, 0.0050, 0.0062, 4)              # soft transition collar
    cyl(0.00072, -0.00012, 0.0002, 1)              # lens
    cyl(0.00092, -0.00004, 0.0001, 4, seg=28)      # lens bezel
    cyl(0.00034, -0.00010, 0.0002, 2, cx=0.00105, cy=0.00040)   # light window
    cyl(0.00034, -0.00010, 0.0002, 2, cx=-0.00105, cy=0.00040)  # light window
    cyl(0.00048, -0.00006, 0.0002, 3, cy=-0.00098)  # working channel opening
    bm.to_mesh(me)
    bm.free()
    for m_ in (mat_simple("tip_cap", (0.10, 0.11, 0.13), 0.5, 0.38), mat_simple("tip_lens", (0.01, 0.015, 0.03), 0.0, 0.04),
               mat_light_window(), mat_simple("tip_channel", (0.015, 0.015, 0.017), 0.0, 0.6),
               m_tube_p):
        me.materials.append(m_)
    TIP_DOT = bpy.data.objects.new("tip_dot", me)
    TIP_DOT.rotation_mode = 'QUATERNION'
    sc.collection.objects.link(TIP_DOT)

    camd = bpy.data.cameras.new("tip_camera")
    camd.sensor_fit = 'VERTICAL'
    camd.angle = math.radians(MANIFEST["tip_camera"]["fovy"])
    camd.clip_start = 0.0001
    camd.clip_end = 10.0
    TIP_CAM = bpy.data.objects.new("tip_camera", camd)
    sc.collection.objects.link(TIP_CAM)
    tc = MANIFEST["tip_camera"]
    # not parented: apply_state places it from the body pose through a short
    # low-pass (steadicam) so contact micro-jitter does not shake the view
    TIP_STAB["body"] = tc["body_id"]
    TIP_STAB["pos"] = Vector(tc["pos"])
    TIP_STAB["quat"] = Quaternion(tc["quat"])
    TIP_CAM.rotation_mode = 'QUATERNION'
    TIP_CAM.location = tc["pos"]
    TIP_CAM.rotation_quaternion = Quaternion(tc["quat"])

    # Two small endoscope LEDs produce local wet highlights. Their shadow
    # near plane must use the same millimetre scale as the airway; Blender's
    # default 50 mm plane misses nearby walls and causes light leaks.
    lamps, lamp_objects = [], []
    for index, (x, energy) in enumerate(((-.00105, .0048), (.00105, .0024))):
        name = "tip_light" if index == 0 else "tip_light_fill"
        ld = bpy.data.lights.new(name, 'SPOT')
        ld.energy = energy
        ld.color = (1.0, 1.0, 1.0)  # neutral white; pink comes from tissue pigment
        ld.spot_size = math.radians(110)
        ld.spot_blend = .85
        ld.shadow_soft_size = .00018
        ld.use_shadow = True
        ld.shadow_buffer_clip_start = .0001
        ld.shadow_maximum_resolution = .0005
        ld.shadow_filter_radius = 1.5
        ld.use_shadow_jitter = False
        lamp = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(lamp)
        lamp.parent = TIP_CAM
        lamp.location = (x, .0004, LAMP_BACK)
        lamps.append((ld, energy))
        lamp_objects.append(lamp)
        if index == 0:
            TIP_LAMP.update(obj=lamp, light=ld, e0=energy)
    TIP_LAMP["lamps"] = lamps
    TIP_LAMP["objects"] = lamp_objects

    # external framing: bronchus bbox + WHOLE insertion path at home
    hx = MANIFEST["home_xpos"]
    hq = MANIFEST["home_xquat"]
    pts = []
    for g in MANIFEST["mesh_geoms"]:
        if g["mesh_name"] != "visual_mesh":
            continue
        with np.load(g["npz_path"]) as z:
            verts = z["verts"]
        bid = g["body_id"]
        bq = Quaternion((hq[4*bid], hq[4*bid+1], hq[4*bid+2], hq[4*bid+3]))
        bp = Vector((hx[3*bid], hx[3*bid+1], hx[3*bid+2]))
        gq = Quaternion(g["quat"])
        gp = Vector(g["pos"])
        for v in verts[::50]:
            pts.append(bp + bq @ (gp + gq @ Vector(v)))
    for bid in CHAIN:                              # whole tube incl. base end
        pts.append(Vector((hx[3*bid], hx[3*bid+1], hx[3*bid+2])))
    for g in MANIFEST["mesh_geoms"]:               # base/drive bodies
        if g["mesh_name"] != "visual_mesh":
            b = g["body_id"]
            pts.append(Vector((hx[3*b], hx[3*b+1], hx[3*b+2])))
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts),
                 min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts),
                 max(p.z for p in pts)))
    center = (lo + hi) / 2
    radius = max((hi - lo).length / 2, 0.05)
    EXT_CENTER = center

    ext = bpy.data.cameras.new("ext_cam")
    ext.clip_start = 0.001
    ext.clip_end = 50.0
    ext.angle = math.radians(50)
    ext_cam = bpy.data.objects.new("ext_cam", ext)
    sc.collection.objects.link(ext_cam)
    view_dir = Vector((-0.15, -0.92, 0.36)).normalized()
    dist = radius / math.tan(ext.angle / 2) * 1.12
    ext_cam.location = center + view_dir * dist
    ext_cam.rotation_euler = (center - ext_cam.location).to_track_quat(
        '-Z', 'Y').to_euler()
    EXT_CAM = ext_cam

    def area(name, pos, energy, size, color):
        ld2 = bpy.data.lights.new(name, 'AREA')
        ld2.energy = energy
        ld2.shape = 'DISK'
        ld2.size = size
        ld2.color = color
        o = bpy.data.objects.new(name, ld2)
        # External beauty lights only for the offline smoke renders. In the
        # live GUI they would light the lumen THROUGH the wall (shadow-map
        # leak -> speckle/flash in the endoscope view); the left view uses
        # the studio HDRI and does not need them.
        if ARGS["smoke"] and os.environ.get("BLENDLIVE_NOEXT") != "1":
            sc.collection.objects.link(o)
        o.location = pos
        o.rotation_euler = (center - o.location).to_track_quat(
            '-Z', 'Y').to_euler()
        return o

    area("key", center + Vector((0.3, -0.4, 0.5)), 60, 0.4, (1.0, 0.9, 0.8))
    area("fill", center + Vector((-0.5, -0.2, 0.1)), 25, 0.4, (0.7, 0.8, 1.0))
    area("rim", center + Vector((0.2, 0.5, 0.3)), 50, 0.3, (1.0, 0.5, 0.4))

    world = bpy.data.worlds.new("w") if not bpy.data.worlds else bpy.data.worlds[0]
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.02, 0.025, 0.04, 1)
    bg.inputs[1].default_value = 0.6
    if not ARGS["smoke"]:
        # live: a cut branch end must look like more dark lumen, not grey-blue
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1)
        bg.inputs[1].default_value = 0.0

    return ext_cam


CAM_WALL_MARGIN = 0.003    # m: lens stops this far in front of the wall


def clamp_cam_to_lumen(p):
    """Keep the endoscope lens from crossing the bronchus surface.

    The lens sits ahead of the tip; in contact it pokes through the thin
    visual wall, the view flips to the lung exterior against the world
    background for a few frames (the 'flash'). The segment from the last good
    lens position to the new one is ray-cast against the wall; on a crossing
    the lens stops just in front of it. Large jumps (reset) pass through."""
    last = TIP_STAB.get("ok")
    TIP_STAB["ok"] = p
    if BRONCH_OBJ is None or last is None:
        return p
    if (p - last).length > 0.05:
        return p
    mw = BRONCH_OBJ.matrix_world
    inv = mw.inverted()
    pos = last.copy()
    p0 = p.copy()
    # collide-and-slide: stop at the wall, keep only the tangential motion;
    # the stand-off is taken along the wall normal (a grazing approach used to
    # leave the lens touching the wall)
    for _ in range(3):
        d = p - pos
        if d.length < 1e-7:
            break
        dl = inv.to_3x3() @ d
        n = dl.length
        ok, loc, nrm, _idx = BRONCH_OBJ.ray_cast(inv @ pos, dl / n, distance=n)
        if not ok:
            pos = p.copy()
            break
        hit = mw @ loc
        wn = (mw.to_3x3() @ nrm).normalized()
        if wn.dot(pos - hit) < 0.0:
            wn = -wn
        stop = hit + wn * CAM_WALL_MARGIN
        if (stop - pos).dot(d) > 0.0 or (pos - hit).dot(wn) < CAM_WALL_MARGIN:
            pos = stop
        rest = p - pos
        rest = rest - wn * rest.dot(wn)
        p = pos + rest
    # final safety: never closer than the stand-off to any wall (side walls)
    ok, loc, nrm, _idx = BRONCH_OBJ.closest_point_on_mesh(
        inv @ pos, distance=CAM_WALL_MARGIN)
    if ok:
        w = mw @ loc
        dist = (pos - w).length
        if 1e-7 < dist < CAM_WALL_MARGIN:
            pos = pos + (pos - w).normalized() * (CAM_WALL_MARGIN - dist)
    AUTO["corr"] = (pos - p0).length
    TIP_STAB["ok"] = pos
    return pos


def apply_state():
    """Apply STATE to empties + tube. Returns ms cost."""
    t0 = time.perf_counter()
    xpos = STATE["xpos"]
    xquat = STATE["xquat"]
    if xpos is None or STATE["tube"] is None:
        return 0.0
    for bid, e in EMPTIES.items():
        e.location = (xpos[3 * bid], xpos[3 * bid + 1], xpos[3 * bid + 2])
        e.rotation_quaternion = (xquat[4 * bid], xquat[4 * bid + 1],
                                 xquat[4 * bid + 2], xquat[4 * bid + 3])
    if TIP_STAB["pos"] is not None:
        b = TIP_STAB["body"]
        bq = Quaternion((xquat[4*b], xquat[4*b+1], xquat[4*b+2],
                         xquat[4*b+3]))
        tp = Vector((xpos[3*b], xpos[3*b+1], xpos[3*b+2]))             + bq @ TIP_STAB["pos"]
        tq = bq @ TIP_STAB["quat"]
        now = time.perf_counter()
        dtc = min(now - TIP_STAB["t"], 0.2)
        TIP_STAB["t"] = now
        tau = 0.0 if ARGS.get("smoke") else TIP_STAB_TAU
        if TIP_STAB["p"] is None or tau <= 0 or dtc <= 0:
            TIP_STAB["p"], TIP_STAB["q"] = tp, tq
            TIP_STAB["fp"] = None
        else:
            # speed-adaptive low-pass (One-Euro style): heavy smoothing while
            # the tip is (nearly) still, so contact chatter (~0.1-0.3 mm per
            # tick, 25+ contacts deep in the branches) does not shake the
            # picture; cutoff rises with speed so real motion has little lag
            if TIP_STAB.get("fp") is None:
                TIP_STAB["fp"], TIP_STAB["fq"] = tp.copy(), tq.copy()
                TIP_STAB["rp"], TIP_STAB["rq"] = tp.copy(), tq.copy()
                TIP_STAB["vs"] = TIP_STAB["ws"] = 0.0
            v = (tp - TIP_STAB["rp"]).length * 1000.0 / dtc
            w = math.degrees(TIP_STAB["rq"].rotation_difference(tq).angle) / dtc
            TIP_STAB["rp"], TIP_STAB["rq"] = tp.copy(), tq.copy()
            ad = 1.0 - math.exp(-dtc / 0.1)
            TIP_STAB["vs"] += (v - TIP_STAB["vs"]) * ad
            TIP_STAB["ws"] += (w - TIP_STAB["ws"]) * ad
            a = 1.0 - math.exp(-2 * math.pi * (POS_FC_MIN + POS_BETA * TIP_STAB["vs"]) * dtc)
            ar = 1.0 - math.exp(-2 * math.pi * (ROT_FC_MIN + ROT_BETA * TIP_STAB["ws"]) * dtc)
            TIP_STAB["fp"] = TIP_STAB["fp"].lerp(tp, a)
            TIP_STAB["fq"] = TIP_STAB["fq"].slerp(tq, ar)
            TIP_STAB["p"], TIP_STAB["q"] = TIP_STAB["fp"].copy(), TIP_STAB["fq"].copy()
        TIP_DOT.location = tp
        TIP_DOT.rotation_quaternion = tq
        TIP_STAB["p"] = clamp_cam_to_lumen(TIP_STAB["p"])
        TIP_CAM.location = TIP_STAB["p"]
        TIP_CAM.rotation_quaternion = TIP_STAB["q"]
    tube = STATE["tube"]
    splines = TUBE.data.splines
    # orient each geom's endpoints: forward = nearer the next geom's center
    # (mirrors physics_server.tube_polyline_points; fixed count kept)
    for si, (g0, count) in enumerate(((0, N_PASS_GEOMS),
                                      (N_PASS_GEOMS, NTUBE - N_PASS_GEOMS))):
        pts = splines[si].points
        for j in range(count):
            gi = g0 + j
            g = TUBE_GEOMS[gi]
            cx, cy, cz = tube[gi, 0], tube[gi, 1], tube[gi, 2]
            ax, ay, az = tube[gi, 3], tube[gi, 4], tube[gi, 5]
            h = g["half"]
            p0 = (cx - ax * h, cy - ay * h, cz - az * h)
            p1 = (cx + ax * h, cy + ay * h, cz + az * h)
            if gi + 1 < NTUBE:
                nx, ny, nz = tube[gi + 1, 0], tube[gi + 1, 1], tube[gi + 1, 2]
            else:
                nx, ny, nz = STATE["tip"]
            d0 = (p0[0]-nx)**2 + (p0[1]-ny)**2 + (p0[2]-nz)**2
            d1 = (p1[0]-nx)**2 + (p1[1]-ny)**2 + (p1[2]-nz)**2
            if d0 < d1:          # p0 nearer next center -> emit p1 first
                p0, p1 = p1, p0
            if j == 0:
                pts[0].co = (*p0, 1.0)
                pts[0].radius = g["radius"]
            pts[j + 1].co = (*p1, 1.0)
            pts[j + 1].radius = g["radius"]
    if TIP_STAB["pos"] is None:
        TIP_DOT.location = tuple(STATE["tip"])
    return (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------- HUD / input

CMD_STATE = {"mode": "shape", "feed_m": 0.0,
             "prox_bend_deg": 0.0, "prox_dir_deg": 0.0,
             "dist_bend_deg": 0.0, "dist_dir_deg": 0.0,
             "wire_dl_mm": [0.0] * 6,
             "lung_dx_mm": 50.0,      # lung shift along feed axis (+ = away)
             "ui": "tip",             # tip | shape | motor (server mode: motor / shape)
             "tip_u": 0.0, "tip_v": 0.0}   # tip aim (deg): right, up
LUNG_RATE_MM_S = 40.0
TIP_RATE = 60.0          # deg/s aim speed in tip mode
PROX_MAX_DEG, DIST_MAX_DEG = 140.0, 160.0
HELD = set()
XRAY = {"on": False}
# left view: orbit pivot follows the tip; zoom with - / = (or mouse wheel)
FOLLOW = {"on": True, "default_dist": 0.15}
ZOOM_RATE = 1.6          # e-folds per second while key held
FOLLOW_SMOOTH = 10.0     # 1/s
APPLY_MS = {"v": 0.0, "parse": 0.0}
SYNC_PENDING = {"v": False}

SHAPE_KEYS = {'W', 'S', 'A', 'D', 'I', 'K', 'J', 'L'}
MOTOR_KEYS = {'Q', 'A', 'W', 'S', 'E', 'D', 'U', 'J', 'I', 'K', 'O', 'L'}
COMMON_KEYS = {'V', 'UP_ARROW', 'DOWN_ARROW', 'R', 'X', 'F', 'TAB', 'ESC', 'C',
               'MINUS', 'EQUAL', 'NUMPAD_MINUS', 'NUMPAD_PLUS',
               'LEFT_BRACKET', 'RIGHT_BRACKET', 'N', 'M'}
# motor mode: key pairs (pull, release) per wire
MOTOR_WIRES = [('Q', 'A'), ('W', 'S'), ('E', 'D'), ('U', 'J'), ('I', 'K'),
               ('O', 'L')]


TIP_KEYS = {'W', 'S', 'A', 'D', 'E'}


def mapped_keys():
    if EXTERNAL:
        from twin_view import MOTION_KEYS
        return MOTION_KEYS | {'E', 'R', 'TAB', 'X', 'N', 'M', 'F', 'V', 'C',
                              'MINUS', 'EQUAL', 'NUMPAD_MINUS', 'NUMPAD_PLUS'}
    ui = CMD_STATE["ui"]
    return COMMON_KEYS | (MOTOR_KEYS if ui == "motor" else
                          TIP_KEYS if ui == "tip" else SHAPE_KEYS)


def tip_to_shape():
    """Aim vector (right, up) deg -> two-section command. Distal section
    bends first (steering like a real bronchoscope), proximal only takes
    what exceeds the distal range; both bend toward the same direction."""
    c = CMD_STATE
    u, v = c["tip_u"], c["tip_v"]
    theta = math.hypot(u, v)
    if theta > PROX_MAX_DEG + DIST_MAX_DEG:
        k = (PROX_MAX_DEG + DIST_MAX_DEG) / theta
        u, v, theta = u * k, v * k, PROX_MAX_DEG + DIST_MAX_DEG
        c["tip_u"], c["tip_v"] = u, v
    c["dist_bend_deg"] = min(theta, DIST_MAX_DEG)
    c["prox_bend_deg"] = min(max(theta - DIST_MAX_DEG, 0.0), PROX_MAX_DEG)
    if theta > 1e-6:
        d = math.degrees(math.atan2(v, -u)) % 360.0   # calibrated: 90=up, 180=right
        c["dist_dir_deg"] = d
        c["prox_dir_deg"] = d


def shape_to_tip():
    """Initialise the aim vector from the current shape command."""
    c = CMD_STATE
    theta = abs(c["dist_bend_deg"]) + abs(c["prox_bend_deg"])
    d = c["dist_dir_deg"] if abs(c["dist_bend_deg"]) >= abs(
        c["prox_bend_deg"]) else c["prox_dir_deg"]
    r = math.radians(d)
    c["tip_u"], c["tip_v"] = -math.cos(r) * theta, math.sin(r) * theta


def toggle_xray():
    """Offline (smoke): x-ray material on the rendered bronchus. Live: left
    view opaque <-> semi-transparent (N / M set the levels separately)."""
    XRAY["on"] = not XRAY["on"]
    if ARGS["smoke"]:
        if BRONCH_OBJ:
            BRONCH_OBJ.material_slots[0].material = BRONCH_MATS[
                "xray" if XRAY["on"] else "tissue"]
        return
    if XRAY["on"]:
        XRAY["prev"] = OPAC["left"]
        set_bronch_opacity("left", 0)
    else:
        set_bronch_opacity("left", XRAY.get("prev", 2))


def sync_from_echo():
    """Copy the server's echoed command state into the editable state."""
    e = STATE.get("echo") or {}
    for k in ("prox_bend_deg", "prox_dir_deg", "dist_bend_deg",
              "dist_dir_deg"):
        if k in e:
            CMD_STATE[k] = float(e[k])
    if "wire_dl_mm" in e:
        CMD_STATE["wire_dl_mm"] = [float(v) for v in e["wire_dl_mm"]]


def draw_hud():
    if STATE.get('_offscreen_capture'):
        return
    if NATIVE_CONTROLS is not None and bpy.context.area == CONTROL_AREA['area']:
        NATIVE_CONTROLS.draw()
        return
    if NATIVE_PANEL and bpy.context.area == RIGHT_AREA['area']:
        return  # The native endoscope viewport contains only its camera image.
    if EXTERNAL:
        draw_twin_hud()
        return
    if bpy.context.space_data and bpy.context.space_data.type != 'VIEW_3D':
        return
    font = 0
    blf.size(font, 14)
    c = CMD_STATE
    e = STATE.get("echo") or {}
    dl = c["wire_dl_mm"]
    fr = STATE.get("force")
    fr_s = " ".join(f"{v:6.2f}" for v in fr) if fr is not None else "  --  "
    dl_s = " ".join(f"{v:5.2f}" for v in dl)
    if c["ui"] == "tip":
        th = math.hypot(c["tip_u"], c["tip_v"])
        shape_s = (f"TIP AIM  right {c['tip_u']:+6.1f}  up {c['tip_v']:+6.1f}  "
                   f"(deflection {th:5.1f} deg;  dist {c['dist_bend_deg']:.0f}"
                   f" + prox {c['prox_bend_deg']:.0f})")
        help_s = ("W/S aim up/down  A/D aim left/right  E center | Up/Dn feed "
                  "| Tab shape/motor | R reset X x-ray F reframe ESC")
    elif c["ui"] == "shape":
        shape_s = (f"prox {c['prox_bend_deg']:5.1f}@{c['prox_dir_deg']:5.0f}  "
                   f"dist {c['dist_bend_deg']:5.1f}@{c['dist_dir_deg']:5.0f}")
        help_s = ("W/S prox bend A/D prox dir | I/K dist bend J/L dist dir "
                  "| Up/Dn feed | Tab motor | R reset X x-ray F reframe ESC")
    else:
        shape_s = f"wire dl mm: {dl_s}"
        help_s = ("QA WS ED pull/rel w1-3 | UJ IK OL w4-6 | Up/Dn feed "
                  "| Tab shape | R reset X x-ray F reframe ESC")
    lines = [
        f"mode {c['ui']:5s}  feed target {c['feed_m']*1000:6.1f} "
        f"actual {STATE['feed_actual']*1000:6.1f} mm",
        shape_s,
        f"wire force N: {fr_s}   dl tgt mm: {dl_s}   "
        f"lung shift {e.get('lung_dx_mm', 0.0):.0f}/{c['lung_dx_mm']:.0f} mm "
        f"([ ] adjust)  zoom - =  C follow  "
        f"V right-view mode {RIGHT_AREA['mode']}",
        f"RTF {STATE['rtf']:.2f}  contacts {int(STATE['ncon'])}  "
        f"min dist {STATE['min_cdist']*1000:.2f} mm  "
        f"apply {APPLY_MS['v']:.2f} ms"
        + ("   !! INSTABILITY" if int(STATE['flags']) & 1 else "")
        + ("   ** BLOCKED" if int(STATE['flags']) & 2 else "")
        + ("   [LUMEN]" if int(STATE['flags']) & 4 else ""),
        help_s,
    ]
    _left = LEFT_AREA["area"] is not None and bpy.context.area == LEFT_AREA["area"]
    _side = "left" if _left else "right"
    lines.insert(0, f"bronchus opacity ({_side} view) "
                    f"{int(OPACITY_LEVELS[OPAC[_side]] * 100)}%   "
                    f"{'N' if _left else 'M'} next level  Shift+"
                    f"{'N' if _left else 'M'} back   (N = left view, M = right view)")
    x, y = 20, 175
    for i, ln in enumerate(lines):
        blf.position(font, x, y - i * 20, 0)
        blf.color(font, 0.9, 0.95, 1.0, 0.9)
        blf.draw(font, ln)


DIAG = {"t": 0.0, "n": 0, "pk": 0, "last_frame": -1.0, "acc": 0.0,
        "kmin": 9.0, "kmax": 0.0, "dmin": 9.0, "fh": None, "minlum": 9.0}


def diag_log(msg):
    try:
        if DIAG["fh"] is None:
            DIAG["fh"] = open(SCENE_DIR / "gui_diag.log", "a",
                              encoding="utf-8")
        DIAG["fh"].write(f"{time.strftime('%H:%M:%S')} {msg}" + chr(10))
        DIAG["fh"].flush()
    except Exception:
        pass


def diag_tick(dt):
    """Once per second: modal tick rate, state-packet rate, lamp range."""
    D = DIAG
    D["n"] += 1
    D["acc"] += dt
    fr = STATE.get("frame", -1.0)
    if fr != D["last_frame"]:
        D["pk"] += 1
        D["last_frame"] = fr
    D["kmin"] = min(D["kmin"], TIP_LAMP["k"])
    D["kmax"] = max(D["kmax"], TIP_LAMP["k"])
    D["dmin"] = min(D["dmin"], TIP_LAMP["d"])
    if D["acc"] >= 1.0:
        if TWIN_FRAMES is not None:
            TWIN_FRAMES.report()
        diag_log(f"tick/s={D['n']/D['acc']:.0f} pkt/s={D['pk']/D['acc']:.0f} "
                 f"feed={STATE['feed_actual']*1000:.0f}mm rtf={STATE['rtf']:.2f} "
                 f"ncon={int(STATE['ncon'])} lamp k[{D['kmin']:.3f},"
                 f"{D['kmax']:.3f}] dmin={D['dmin']*1000:.1f}mm "
                 f"E={TIP_LAMP['light'].energy:.5f} "
                 f"rmode={RIGHT_AREA['mode']} flags={int(STATE['flags'])}")
        D.update(acc=0.0, n=0, pk=0, kmin=9.0, kmax=0.0, dmin=9.0)


AUTO = {"on": os.environ.get("BLENDLIVE_AUTO") == "1", "t0": None,
        "cap": 0.0, "n": 0}


def autopilot(dt, context):
    """Test hook (BLENDLIVE_AUTO=1): scripted delivery + captures of the live
    right viewport via Blender's own area screenshot (no OS screen capture)."""
    now = time.perf_counter()
    if AUTO["t0"] is None:
        AUTO["t0"] = now
        (OUT_DIR / "live").mkdir(parents=True, exist_ok=True)
    t = now - AUTO["t0"]
    dur = float(os.environ.get("BLENDLIVE_AUTODUR", "40"))
    if t > dur + 1:
        return
    c = CMD_STATE
    if t < dur:
        c["ui"] = "tip"
        if os.environ.get("BLENDLIVE_AUTOPAT") == "cycle":
            # user-like: 50 mm/s in, pause, 50 mm/s out, pause; aim near centre
            fmax = float(os.environ.get("BLENDLIVE_AUTOMAX", "0.27"))
            T = fmax / FEED_RATE
            ph = (max(0.0, t - 1.0)) % (2 * T + 2.0)
            if ph < T:
                f = FEED_RATE * ph
            elif ph < T + 1.0:
                f = fmax
            elif ph < 2 * T + 1.0:
                f = fmax - FEED_RATE * (ph - T - 1.0)
            else:
                f = 0.0
            c["feed_m"] = f
            c["tip_u"] = 8.0 * math.sin(0.7 * t)
            c["tip_v"] = 6.0 * math.sin(0.45 * t + 1.0)
        elif os.environ.get("BLENDLIVE_AUTOPAT") == "hold":
            hf = float(os.environ.get("BLENDLIVE_AUTOMAX", "0.2"))
            c["feed_m"] = min(hf, 0.03 * max(0.0, t - 1.0))
            c["tip_u"] = float(os.environ.get("BLENDLIVE_AUTOU", "0"))
            c["tip_v"] = float(os.environ.get("BLENDLIVE_AUTOV", "0"))
        elif os.environ.get("BLENDLIVE_AUTOPAT") == "sweep":
            amp = float(os.environ.get("BLENDLIVE_AUTOAMP", "90"))
            c["feed_m"] = min(0.25, 0.02 * max(0.0, t - 1.0))
            ramp = min(1.0, max(0.0, (c["feed_m"] - 0.10) / 0.05))
            c["tip_u"] = amp * ramp * math.cos(1.0 * t)
            c["tip_v"] = amp * ramp * math.sin(1.0 * t)
        else:
            c["feed_m"] = min(float(os.environ.get("BLENDLIVE_AUTOMAX", "0.27")),
                              float(os.environ.get("BLENDLIVE_AUTORATE", "0.012"))
                              * max(0.0, t - 2.0))
            c["tip_u"] = 35.0 * math.sin(0.7 * t)
            c["tip_v"] = 25.0 * math.sin(0.45 * t + 1.0)
        tip_to_shape()
        # per-tick scalars (what the lens/lamp did on every modal tick)
        pcur = TIP_STAB["p"].copy() if TIP_STAB["p"] is not None else None
        qcur = TIP_STAB["q"].copy() if TIP_STAB["q"] is not None else None
        pp, qq = AUTO.get("pp"), AUTO.get("qq")
        stp = (pcur - pp).length * 1000 if (pcur is not None and pp is not None) else 0.0
        rot = math.degrees(qcur.rotation_difference(qq).angle) if (qcur is not None and qq is not None) else 0.0
        AUTO["pp"], AUTO["qq"] = pcur, qcur
        _tip = Vector(STATE["tip"])
        _tp0 = AUTO.get("tip0")
        tstep = (_tip - _tp0).length * 1000 if _tp0 is not None else 0.0
        AUTO["tip0"] = _tip
        try:
            _dg = bpy.context.evaluated_depsgraph_get()
            _fw = TIP_STAB["q"] @ Vector((0.0, 0.0, -1.0))
            _h, _l, _n, _i, _ob, _m = bpy.context.scene.ray_cast(
                _dg, TIP_STAB["p"], _fw, distance=0.1)
            _who = (_ob.name if _ob else "-") + ":" + (
                f"{(_l - TIP_STAB['p']).length*1000:.1f}" if _h else "none")
        except Exception as _e:
            _who = "ERR"
        AUTO["who"] = _who
        try:
            _tc = tube_clearance()
        except Exception as _e:
            _tc = None
        _who = _who + ("|%.3f|%d" % _tc if _tc else "|na|0")
        AUTO.setdefault("rows", []).append(
            (round(t, 4), round(c["feed_m"], 4), round(STATE["feed_actual"], 4),
             round(TIP_LAMP["k"], 4), round(TIP_LAMP["d"] * 1000, 2),
             round(TIP_LAMP["light"].energy, 5), round(stp, 3), round(rot, 3),
             int(STATE["flags"]), int(STATE["ncon"]), _who, round(tstep, 4), round(AUTO.get("corr", 0.0) * 1000, 4), round(STATE.get("frame", -1.0))))
    elif AUTO.get("rows") is not None and not AUTO.get("dumped"):
        AUTO["dumped"] = True
        with open(OUT_DIR / "live" / "ticks.csv", "w") as fh:
            fh.write("t,feed_cmd,feed_act,k,d_mm,E,cam_step_mm,cam_rot_deg,flags,ncon,fwd,tip_step_mm,clamp_corr_mm,frame" + chr(10))
            for r in AUTO["rows"]:
                fh.write(",".join(map(str, r)) + chr(10))
    if os.environ.get("BLENDLIVE_AUTOZOOM") and LEFT_AREA["area"] is not None:
        LEFT_AREA["area"].spaces.active.region_3d.view_distance = float(
            os.environ["BLENDLIVE_AUTOZOOM"])
    if os.environ.get("BLENDLIVE_AUTOOPAC") and not AUTO.get("opac"):
        AUTO["opac"] = True
        set_bronch_opacity("left", int(os.environ["BLENDLIVE_AUTOOPAC"]))
    if now - AUTO["cap"] >= float(os.environ.get("BLENDLIVE_AUTOCAP", "0.2")) and t < dur:
        AUTO["cap"] = now
        area = RIGHT_AREA["area"]
        if area is not None:
            reg = [r for r in area.regions if r.type == 'WINDOW'][0]
            fn = str(OUT_DIR / "live" / f"c{AUTO['n']:04d}.png")
            try:
                with context.temp_override(window=context.window, area=area,
                                           region=reg):
                    bpy.ops.screen.screenshot_area(filepath=fn)
                if AUTO["n"] % int(os.environ.get("BLENDLIVE_AUTOLEFT", "4")) == 0 and LEFT_AREA["area"] is not None:
                    _la = LEFT_AREA["area"]
                    _lr = [r for r in _la.regions if r.type == 'WINDOW'][0]
                    with context.temp_override(window=context.window, area=_la,
                                               region=_lr):
                        bpy.ops.screen.screenshot_area(
                            filepath=str(OUT_DIR / "live" / f"L{AUTO['n']:04d}.png"))
                diag_log(f"CAP {AUTO['n']} t={t:.2f} feed={c['feed_m']:.3f} "
                         f"k={TIP_LAMP['k']:.3f} d={TIP_LAMP['d']*1000:.1f} "
                         f"cam-tip={(TIP_STAB['p']-Vector(STATE['tip'])).length*1000:.1f}")
            except Exception as _e:
                diag_log(f"CAPFAIL {type(_e).__name__}: {_e}")
            AUTO["n"] += 1


def tube_clearance():
    """Drawn robot tube vs drawn bronchus: (min clearance mm, #exited points).
    clearance = distance to the wall - tube radius for points on the lumen
    side (negative = the drawn tube sinks into the wall)."""
    if TUBE is None or BRONCH_OBJ is None or STATE.get("tip") is None:
        return None
    inv = BRONCH_OBJ.matrix_world.inverted()
    mw = BRONCH_OBJ.matrix_world
    if AUTO.get("isign") is None:
        if not int(STATE["flags"]) & 4:
            return None
        ok, loc, nrm, _ = BRONCH_OBJ.closest_point_on_mesh(inv @ Vector(STATE["tip"]))
        AUTO["isign"] = 1.0 if (inv @ Vector(STATE["tip"]) - loc).dot(nrm) > 0 else -1.0
    sg = AUTO["isign"]
    sides, dists, rads = [], [], []
    for sp in TUBE.data.splines:
        for pt in sp.points:
            w = TUBE.matrix_world @ Vector(pt.co[:3])
            ok, loc, nrm, _ = BRONCH_OBJ.closest_point_on_mesh(inv @ w, distance=0.03)
            if not ok:
                sides.append(0); dists.append(1.0); rads.append(0.0); continue
            d = (inv @ w - loc).length
            sides.append(1 if sg * (inv @ w - loc).dot(nrm) > 0 else -1)
            dists.append(d)
            rads.append(pt.radius * TUBE.data.bevel_depth)
    best = 9.0
    exited = 0
    for i in range(len(sides)):
        if sides[i] == 1:
            best = min(best, dists[i] - rads[i])
        elif sides[i] == -1 and 0 < i < len(sides) - 1 and sides[i - 1] != 0                 and sides[i - 1] == 1 and sides[i + 1] == 1:
            exited += 1
    return best * 1000.0, exited


def draw_twin_hud():
    if bpy.context.area is None or bpy.context.area.type != 'VIEW_3D':
        return
    echo = STATE.get('echo') or {}
    vectors = echo.get('compass_vectors', [[0., 0.], [0., 0.]])
    forces = STATE.get('force')
    force_text = ' '.join(f'{x:.2f}' for x in forces) if forces is not None else '--'
    lines = [
        'BronchTwin | keyboard and compass share the V1 controller',
        f"Near {vectors[0][0]:+.2f}, {vectors[0][1]:+.2f}  "
        f"Far {vectors[1][0]:+.2f}, {vectors[1][1]:+.2f}",
        f"Feed target / actual: {STATE['feed_target']*1000:.1f} / {STATE['feed_actual']*1000:.1f} mm",
        f"Wire force N: {force_text}",
        f"RTF {STATE['rtf']:.2f} | contacts {int(STATE['ncon'])} | "
        f"min distance {STATE['min_cdist']*1000:.2f} mm",
        'WASD near | IJKL far | Up/Down feed | E center | R reset',
        'N/M opacity | C follow | F reframe | V shading | +/- zoom',
    ]
    if time.monotonic_ns() - STATE.get('_received_ns', 0) > 1_000_000_000:
        lines.insert(0, 'Waiting for platform state; no local physics is running')
    blf.size(0, 14)
    blf.color(0, .92, .95, 1., 1.)
    for index, line in enumerate(reversed(lines)):
        blf.position(0, 18, 20 + index * 20, 0)
        blf.draw(0, line)


def twin_tick(context, dt):
    if poll_state():
        APPLY_MS['v'] = apply_state()
        APPLY_MS['parse'] = STATE.get('parse_ms', 0.0)
    TWIN_INPUT.pulse(STATE.get('echo'))
    if NATIVE_CONTROLS is not None:
        NATIVE_CONTROLS.tick()
        fit_native_camera()
    update_left_view(dt)
    update_tip_lamp(dt)
    if TWIN_FRAMES is not None:
        try:
            TWIN_FRAMES.capture(context, STATE, TIP_CAM, RIGHT_AREA['area'], LEFT_AREA['area'])
        except Exception as exc:
            # Throttle reporting, but make missing observation frames explicit.
            now = time.perf_counter()
            if now - TWIN_FRAMES.error_time > 2:
                TWIN_FRAMES.error_time = now
                print(f'[bronchtwin] frame export failed: {type(exc).__name__}: {exc}', flush=True)
    diag_tick(dt)
    for area in context.screen.areas:
        if area.type == 'VIEW_3D':
            area.tag_redraw()


class BronchLiveOperator(bpy.types.Operator):
    bl_idname = "wm.bronch_live"
    bl_label = "Bronchoscope Live"

    _timer = None
    _prev = 0.0

    def modal(self, context, event):
        if NATIVE_CONTROLS is not None and event.type != 'TIMER':
            if NATIVE_CONTROLS.handle_event(event):
                return {'RUNNING_MODAL'}
        if event.type == 'TIMER':
            now = time.perf_counter()
            dt = min(now - self._prev, 0.1)
            self._prev = now
            if EXTERNAL:
                twin_tick(context, dt)
                return {'RUNNING_MODAL'}
            c = CMD_STATE
            if AUTO["on"]:
                autopilot(dt, context)
            if 'UP_ARROW' in HELD:
                c["feed_m"] += FEED_RATE * dt
            if 'DOWN_ARROW' in HELD:
                c["feed_m"] -= FEED_RATE * dt
            c["feed_m"] = max(0.0, min(0.577, c["feed_m"]))
            if 'RIGHT_BRACKET' in HELD:
                c["lung_dx_mm"] += LUNG_RATE_MM_S * dt
            if 'LEFT_BRACKET' in HELD:
                c["lung_dx_mm"] -= LUNG_RATE_MM_S * dt
            c["lung_dx_mm"] = max(-100.0, min(300.0, c["lung_dx_mm"]))
            if c["ui"] == "tip":
                if 'W' in HELD:
                    c["tip_v"] += TIP_RATE * dt
                if 'S' in HELD:
                    c["tip_v"] -= TIP_RATE * dt
                if 'D' in HELD:
                    c["tip_u"] += TIP_RATE * dt
                if 'A' in HELD:
                    c["tip_u"] -= TIP_RATE * dt
                tip_to_shape()
            elif c["ui"] == "shape":
                if 'W' in HELD:
                    c["prox_bend_deg"] += BEND_RATE * dt
                if 'S' in HELD:
                    c["prox_bend_deg"] -= BEND_RATE * dt
                if 'A' in HELD:
                    c["prox_dir_deg"] += DIR_RATE * dt
                if 'D' in HELD:
                    c["prox_dir_deg"] -= DIR_RATE * dt
                if 'I' in HELD:
                    c["dist_bend_deg"] += BEND_RATE * dt
                if 'K' in HELD:
                    c["dist_bend_deg"] -= BEND_RATE * dt
                if 'J' in HELD:
                    c["dist_dir_deg"] += DIR_RATE * dt
                if 'L' in HELD:
                    c["dist_dir_deg"] -= DIR_RATE * dt
                c["prox_bend_deg"] = max(-140.0, min(140.0,
                                                   c["prox_bend_deg"]))
                c["dist_bend_deg"] = max(-160.0, min(160.0,
                                                   c["dist_bend_deg"]))
                c["prox_dir_deg"] %= 360.0
                c["dist_dir_deg"] %= 360.0
            else:
                for i, (pull, rel) in enumerate(MOTOR_WIRES):
                    if pull in HELD:
                        c["wire_dl_mm"][i] += WIRE_RATE * dt
                    if rel in HELD:
                        c["wire_dl_mm"][i] -= WIRE_RATE * dt
                    c["wire_dl_mm"][i] = max(-3.0, min(8.0,
                                                      c["wire_dl_mm"][i]))
            if SYNC_PENDING["v"]:
                if STATE.get("echo", {}).get("mode") == c["mode"]:
                    sync_from_echo()
                    if c["ui"] == "tip":
                        shape_to_tip()
                    SYNC_PENDING["v"] = False
                send_command({"mode": c["mode"], "feed_m": c["feed_m"],
                              "lung_dx_mm": c["lung_dx_mm"]})
            else:
                send_command(c)
            if poll_state():
                APPLY_MS["v"] = apply_state()
                APPLY_MS["parse"] = STATE.get("parse_ms", 0.0)
            try:
                update_left_view(dt)
                update_tip_lamp(dt)
            except Exception as _e:        # never let a view helper kill input
                diag_log(f"EXC {type(_e).__name__}: {_e}")
            diag_tick(dt)
            for area in context.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type == 'ESC':
            self.cleanup(context)
            if EXTERNAL:
                bpy.ops.wm.quit_blender()
            return {'CANCELLED'}

        if EXTERNAL:
            from twin_view import MOTION_KEYS
            if event.type == 'WINDOW_DEACTIVATE':
                TWIN_INPUT.release()
                TWIN_INPUT.pulse(STATE.get('echo'))
                return {'PASS_THROUGH'}
            if event.type in MOTION_KEYS:
                if event.value in ('PRESS', 'RELEASE'):
                    TWIN_INPUT.key(event.type, event.value == 'PRESS')
                    TWIN_INPUT.pulse(STATE.get('echo'))
                return {'RUNNING_MODAL'}
            if event.type in ('E', 'R'):
                if event.value == 'PRESS' and not getattr(event, 'is_repeat', False):
                    TWIN_INPUT.action('center' if event.type == 'E' else 'reset')
                    TWIN_INPUT.pulse(STATE.get('echo'))
                return {'RUNNING_MODAL'}
            if event.type == 'TAB':
                return {'RUNNING_MODAL'}  # Both inputs retain the V1 compass mapping.

        # only consume mapped keys; everything else (incl. all mouse
        # buttons / wheel / trackpad) passes through to the viewport
        if event.type not in mapped_keys():
            return {'PASS_THROUGH'}
        if event.value == 'PRESS':
            if event.type == 'R':
                send_command({"reset": True})
                CMD_STATE.update(mode="shape", ui="tip", tip_u=0.0,
                                 tip_v=0.0, feed_m=0.0,
                                 prox_bend_deg=0.0, prox_dir_deg=0.0,
                                 dist_bend_deg=0.0, dist_dir_deg=0.0,
                                 wire_dl_mm=[0.0] * 6)
                SYNC_PENDING["v"] = False
                return {'RUNNING_MODAL'}
            if event.type == 'X':
                toggle_xray()
                return {'RUNNING_MODAL'}
            if event.type in ('N', 'M'):
                side = "left" if event.type == 'N' else "right"
                set_bronch_opacity(side, OPAC[side] + (-1 if event.shift else 1))
                return {'RUNNING_MODAL'}
            if event.type == 'F':
                reframe_left_view(context)
                return {'RUNNING_MODAL'}
            if event.type == 'V':
                cycle_right_view()
                return {'RUNNING_MODAL'}
            if event.type == 'C':
                FOLLOW["on"] = not FOLLOW["on"]
                if FOLLOW["on"]:
                    reframe_left_view(context)
                return {'RUNNING_MODAL'}
            if event.type == 'TAB':
                old_mode = CMD_STATE["mode"]
                CMD_STATE["ui"] = {"tip": "shape", "shape": "motor",
                                   "motor": "tip"}[CMD_STATE["ui"]]
                CMD_STATE["mode"] = ("motor" if CMD_STATE["ui"] == "motor"
                                     else "shape")
                HELD.clear()
                if CMD_STATE["mode"] != old_mode:
                    SYNC_PENDING["v"] = True       # resolves in the timer
                elif CMD_STATE["ui"] == "tip":
                    shape_to_tip()
                return {'RUNNING_MODAL'}
            if event.type == 'E' and CMD_STATE["ui"] == "tip":
                CMD_STATE["tip_u"] = CMD_STATE["tip_v"] = 0.0
                return {'RUNNING_MODAL'}
            HELD.add(event.type)
            return {'RUNNING_MODAL'}
        if event.value == 'RELEASE':
            HELD.discard(event.type)
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}

    def cleanup(self, context):
        if NATIVE_CONTROLS is not None:
            NATIVE_CONTROLS.close()
        if TWIN_INPUT is not None:
            TWIN_INPUT.close()
        if TWIN_FRAMES is not None:
            TWIN_FRAMES.close()
        context.window_manager.event_timer_remove(self._timer)
        bpy.types.SpaceView3D.draw_handler_remove(self._hud, 'WINDOW')

    def invoke(self, context, event):
        self._prev = time.perf_counter()
        self._timer = context.window_manager.event_timer_add(
            1.0 / 60.0, window=context.window)
        self._hud = bpy.types.SpaceView3D.draw_handler_add(
            draw_hud, (), 'WINDOW', 'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}


# ---------------------------------------------------------------- layout

LEFT_AREA = {"area": None}
RIGHT_AREA = {"area": None, "mode": 0}
CONTROL_AREA = {"area": None}
_CAMERA_REGION_SIZE = None
# right (endoscope) view shading, cycled with V:
#   0 RENDERED  - scene world + head lamp (same pipeline as the offline
#                 renders; no studio-HDRI environment lighting)
#   1 MATERIAL  - scene world + scene lights
#   2 MATERIAL  - Blender default studio HDRI (original behaviour)
RIGHT_MODES = (("RENDERED", None, None),
               ("MATERIAL", True, True),
               ("MATERIAL", False, False))


def apply_right_mode(i):
    area = RIGHT_AREA["area"]
    if area is None:
        return
    shading = area.spaces.active.shading
    typ, world, lights = RIGHT_MODES[i % len(RIGHT_MODES)]
    shading.type = typ
    for attr, val in (("use_scene_world", world), ("use_scene_lights", lights)):
        if val is not None:
            try:
                setattr(shading, attr, val)
            except Exception:
                pass
    RIGHT_AREA["mode"] = i % len(RIGHT_MODES)


def cycle_right_view():
    apply_right_mode(RIGHT_AREA["mode"] + 1)


def tip_vec():
    t = STATE.get("tip")
    return Vector(t) if t is not None else Vector(EXT_CENTER)


def reframe_left_view(context):
    """F: keep the ext_cam angle. Follow on -> close-up around the tip;
    follow off -> whole-scene overview (old behaviour)."""
    area = LEFT_AREA["area"]
    if area is None or EXT_CAM is None:
        return
    rv = area.spaces.active.region_3d
    rv.view_perspective = 'PERSP'
    rv.view_matrix = EXT_CAM.matrix_world.inverted()
    if FOLLOW["on"]:
        rv.view_distance = FOLLOW["default_dist"]
        rv.view_location = tip_vec()


_RAY_DIRS = None


def update_tip_lamp(dt):
    """Scale head-lamp energy by distance to the nearest bronchus wall."""
    global _RAY_DIRS
    ld = TIP_LAMP["light"]
    if ld is None or BRONCH_OBJ is None or TIP_STAB["p"] is None:
        return
    if _RAY_DIRS is None:
        _RAY_DIRS = [Vector((0.0, 0.0, -1.0))]
        for a in (math.radians(25), math.radians(45)):
            for j in range(8):
                f = j * math.pi / 4
                _RAY_DIRS.append(Vector((math.sin(a) * math.cos(f),
                                         math.sin(a) * math.sin(f),
                                         -math.cos(a))))
    inv = BRONCH_OBJ.matrix_world.inverted()
    q = TIP_STAB["q"]
    o_l = inv @ TIP_STAB["p"]
    dists = []
    for d in _RAY_DIRS:
        w = q @ d
        dl = inv.to_3x3() @ w
        n = dl.length
        if n < 1e-9:
            continue
        ok, loc, _nrm, _idx = BRONCH_OBJ.ray_cast(o_l, dl / n, distance=0.05)
        if ok:
            dists.append((BRONCH_OBJ.matrix_world @ loc
                          - TIP_STAB["p"]).length)
        else:
            dists.append(0.05)
    # lower quartile of the ray distances: reacts to a near wall without a
    # single grazing ray blacking out the whole view
    dists.sort()
    dmin = dists[len(dists) // 4]
    TIP_LAMP["d"] = dmin
    # In contact the lens sits 0..3 mm from the wall and dmin chatters; the
    # old law (k ~ d^2, 0.03..6, instant darken) turned that into 200x
    # brightness jumps = whole-view flashes. Floor the distance, low-pass it
    # in the log domain (fast when closing in, slow when opening up) and keep
    # the gain range narrow.
    dl_ = math.log(max(dmin, LAMP_D_FLOOR))
    ds = TIP_LAMP.get("ds")
    if ds is None:
        ds = dl_
    tau = LAMP_TAU_CLOSE if dl_ < ds else LAMP_TAU_OPEN
    ds += (dl_ - ds) * (1.0 - math.exp(-dt / tau))
    TIP_LAMP["ds"] = ds
    k = ((math.exp(ds) + LAMP_BACK) / LAMP_D_REF) ** 2
    cur = max(LAMP_K_MIN, min(LAMP_K_MAX, k))
    TIP_LAMP["k"] = cur
    for lamp, reference_energy in TIP_LAMP["lamps"]:
        lamp.energy = reference_energy * cur


def update_left_view(dt):
    """Orbit pivot follows the robot tip (smoothed); -/= zoom, C toggles."""
    area = LEFT_AREA["area"]
    if area is None:
        return
    rv = area.spaces.active.region_3d
    if rv.view_perspective != 'PERSP':
        return
    zin = 'EQUAL' in HELD or 'NUMPAD_PLUS' in HELD
    zout = 'MINUS' in HELD or 'NUMPAD_MINUS' in HELD
    if zin != zout:
        k = math.exp((-1.0 if zin else 1.0) * ZOOM_RATE * dt)
        rv.view_distance = max(0.01, min(3.0, rv.view_distance * k))
    if FOLLOW["on"]:
        a = 1.0 - math.exp(-FOLLOW_SMOOTH * dt)
        tgt = tip_vec()
        rv.view_location = rv.view_location.lerp(tgt, a)


def _cfg_space(sp, clip_start):
    sp.shading.type = 'MATERIAL'
    sp.clip_start = clip_start
    sp.clip_end = 50.0
    sp.show_region_toolbar = False
    sp.show_region_ui = False
    try:
        sp.overlay.show_overlays = False
    except Exception:
        pass


def fit_native_camera():
    """Fit the square optical frame without stretching or changing its FOV."""
    global _CAMERA_REGION_SIZE
    area = RIGHT_AREA['area']
    if not NATIVE_PANEL or area is None or area.type != 'VIEW_3D':
        return
    region = next((r for r in area.regions if r.type == 'WINDOW'), None)
    if region is None or region.width < 8 or region.height < 8:
        return
    size = (region.width, region.height)
    if size == _CAMERA_REGION_SIZE:
        return
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    rv = area.spaces.active.region_3d
    rv.view_perspective = 'CAMERA'
    rv.view_camera_offset = (0., 0.)
    rv.update()
    corners = [location_3d_to_region_2d(region, rv, TIP_CAM.matrix_world @ p)
               for p in TIP_CAM.data.view_frame(scene=bpy.context.scene)]
    if any(p is None for p in corners):
        return
    width = max(p.x for p in corners)-min(p.x for p in corners)
    height = max(p.y for p in corners)-min(p.y for p in corners)
    if min(width, height) <= 0:
        return
    factor = min(region.width/width, region.height/height)
    zoom = (math.sqrt(2.) + rv.view_camera_zoom/50.) * math.sqrt(factor)
    rv.view_camera_zoom = max(-30., min(600., (zoom-math.sqrt(2.))*50.))
    rv.update()
    _CAMERA_REGION_SIZE = size


def setup_layout(tip_cam):
    """Arrange native editors after Blender has initialized each new area."""
    window = bpy.context.window
    screen = window.screen
    if NATIVE_PANEL:
        screen.show_statusbar = False
        for kind in ('PROPERTIES', 'OUTLINER', 'DOPESHEET_EDITOR'):
            extra = next((a for a in screen.areas if a.type == kind), None)
            if extra is not None:
                with bpy.context.temp_override(window=window, screen=screen, area=extra):
                    bpy.ops.screen.area_close()
        phase = [0]
        started = time.monotonic()
        def arrange():
            if time.monotonic()-started > 15.:
                raise RuntimeError('Blender native editor layout did not initialize')
            views = [a for a in screen.areas if a.type == 'VIEW_3D']
            if not views or any(a.width < 8 or a.height < 8 for a in views):
                return .05
            base = min(views, key=lambda a: a.x)
            with bpy.context.temp_override(window=window, screen=screen, area=base):
                if phase[0] == 0:
                    bpy.ops.screen.area_split(direction='VERTICAL', factor=.6)
                    phase[0] = 1
                    return .05
                if phase[0] == 1:
                    column = max(views, key=lambda a: a.x)
                    height = min(300., max(260., column.height*.23))
                    with bpy.context.temp_override(area=column):
                        bpy.ops.screen.area_split(direction='HORIZONTAL', factor=height/column.height)
                    phase[0] = 2
                    return .05
                column = sorted((a for a in views if a.x > base.x), key=lambda a: a.y)
                if len(column) != 2:
                    return .05
                control, camera = column
                CONTROL_AREA['area'] = control
                _cfg_space(control.spaces.active, .0001)
                csp = control.spaces.active
                csp.shading.type = 'SOLID'
                csp.show_region_header = csp.show_region_tool_header = csp.show_gizmo = False
                _configure_viewports(window, base, camera, tip_cam)
                start_live(window)
            return None
        bpy.app.timers.register(arrange, first_interval=.05)
        return False
    area = next((a for a in screen.areas if a.type == 'VIEW_3D'), None)
    if area is None:
        area = max(screen.areas, key=lambda a: a.width*a.height)
        area.type = 'VIEW_3D'
    with bpy.context.temp_override(window=window, screen=screen, area=area):
        bpy.ops.screen.area_split(direction='VERTICAL', factor=.5)
        views = sorted((a for a in screen.areas if a.type == 'VIEW_3D'), key=lambda a: a.x)
        _configure_viewports(window, views[0], views[-1], tip_cam)
    return True


def _configure_viewports(window, left, right, tip_cam):
    # RNA region-visibility updates also need a live window context.
    screen = window.screen
    LEFT_AREA['area'] = left
    lsp = left.spaces.active
    _cfg_space(lsp, .0005)
    lsp.region_3d.view_perspective = 'PERSP'
    lsp.region_3d.view_matrix = EXT_CAM.matrix_world.inverted()
    lsp.region_3d.view_distance = FOLLOW['default_dist']
    lsp.region_3d.view_location = tip_vec()
    rsp = right.spaces.active
    _cfg_space(rsp, .0001)
    rsp.camera = tip_cam
    if NATIVE_PANEL:
        for space in (lsp, rsp):
            space.show_region_header = False
            space.show_region_tool_header = False
        rsp.show_gizmo = False
        tip_cam.data.show_passepartout = True
        tip_cam.data.passepartout_alpha = 1.
    rsp.region_3d.view_perspective = 'CAMERA'
    RIGHT_AREA['area'] = right
    apply_right_mode(0)
    # endoscope view: show only the bronchus + head lamp (local view), so the
    # robot's own base / drive / tip meshes never fill the picture while the
    # lens is still inside the housing or right behind the tip marker
    try:
        vl = window.view_layer
        for o in window.scene.objects:
            o.select_set(False)
        keep = [BRONCH_OBJ, *TIP_LAMP["objects"]]
        for o in keep:
            o.select_set(True)
        vl.objects.active = keep[0]
        with bpy.context.temp_override(window=window, screen=screen, area=right, region=next(
                r for r in right.regions if r.type == 'WINDOW')):
            bpy.ops.view3d.localview(frame_selected=False)
        for o in keep:
            o.select_set(False)
        rsp.region_3d.view_perspective = 'CAMERA'
    except Exception as _e:
        print("[layout] right local view failed:", _e)
    # left (orbit) view: everything except the right view's bronchus copy
    try:
        vl = window.view_layer
        for o in window.scene.objects:
            try:
                o.select_set(o is not BRONCH_OBJ and o not in TIP_LAMP["objects"])
            except Exception:
                pass
        with bpy.context.temp_override(window=window, screen=screen, area=left, region=next(
                r for r in left.regions if r.type == 'WINDOW')):
            bpy.ops.view3d.localview(frame_selected=False)
        for o in window.scene.objects:
            try:
                o.select_set(False)
            except Exception:
                pass
        lsp.region_3d.view_perspective = 'PERSP'
        lsp.region_3d.view_matrix = EXT_CAM.matrix_world.inverted()
        lsp.region_3d.view_distance = FOLLOW["default_dist"]
        lsp.region_3d.view_location = tip_vec()
    except Exception as _e:
        print("[layout] left local view failed:", _e)


# ---------------------------------------------------------------- smoke test

def set_eevee(scene):
    for eng in ('BLENDER_EEVEE_NEXT', 'BLENDER_EEVEE', 'BLENDER_WORKBENCH'):
        try:
            scene.render.engine = eng
            return eng
        except Exception:
            continue
    return scene.render.engine


def tip_luminance_gate(path):
    """Numeric gate for tip renders: mean luminance in [0.2,0.6],
    <3% pixels with any channel >= 0.98."""
    img = bpy.data.images.load(str(path), check_existing=False)
    import numpy as np
    arr = np.asarray(img.pixels[:], dtype=np.float32).reshape(-1, 4)[:, :3]
    bpy.data.images.remove(img)
    lum = (0.2126 * arr[:, 0] + 0.7152 * arr[:, 1]
           + 0.0722 * arr[:, 2]).mean()
    hot = float((arr >= 0.98).any(axis=1).mean() * 100.0)
    ok = 0.2 <= lum <= 0.6 and hot < 3.0
    print(f"[tip-gate] mean_lum={lum:.3f} hot%={hot:.2f} "
          f"{'OK' if ok else 'FAIL'}")
    return ok


def render_views(ext_cam, tag):
    sc = bpy.context.scene
    sc.render.resolution_x = 960
    sc.render.resolution_y = 720
    sc.render.filepath = str(OUT_DIR / f"external{tag}.png")
    sc.camera = ext_cam
    bpy.ops.render.render(write_still=True)
    sc.render.filepath = str(OUT_DIR / f"tip{tag}.png")
    sc.camera = TIP_CAM
    bpy.ops.render.render(write_still=True)
    tip_luminance_gate(OUT_DIR / f"tip{tag}.png")


def run_fly(ext_cam):
    """Scripted delivery: feed ahead 0 -> 0.25 m at 40 mm/s, render the tip
    camera each ~0.12 s (low-res, 1 sample) and log luminance, to catch
    white-out / noise frames offline."""
    import numpy as np
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = 320, 240
    sc.render.resolution_percentage = 100
    sc.camera = TIP_CAM
    sc.render.image_settings.file_format = 'PNG'
    outdir = OUT_DIR / "fly"
    outdir.mkdir(exist_ok=True)
    for _ in range(3):
        send_command({"reset": True})
        time.sleep(0.05)
    time.sleep(1.0)
    rows = []
    t0 = time.time()
    last = t0
    i = 0
    while True:
        t = time.time() - t0
        if t > float(os.environ.get("BLENDLIVE_FLYSEC", "7")):
            break
        feed = min(0.30, float(os.environ.get("BLENDLIVE_FLYRATE", "0.05")) * t)
        send_command({"mode": "shape", "feed_m": feed, "prox_bend_deg": 0.0,
                      "prox_dir_deg": 0.0, "dist_bend_deg": 0.0,
                      "dist_dir_deg": 0.0, "wire_dl_mm": [0.0] * 6,
                      "lung_dx_mm": 50.0})
        if poll_state():
            apply_state()
            now = time.time()
            if os.environ.get("BLENDLIVE_NOAUTOEXP") != "1":
                update_tip_lamp(max(1e-3, now - last))
            last = now
        sc.render.filepath = str(outdir / f"f{i:03d}.png")
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(sc.render.filepath, check_existing=False)
        arr = np.asarray(img.pixels[:], dtype=np.float32).reshape(-1, 4)[:, :3]
        bpy.data.images.remove(img)
        lum = float((0.2126 * arr[:, 0] + 0.7152 * arr[:, 1]
                     + 0.0722 * arr[:, 2]).mean())
        hot = float((arr >= 0.98).all(axis=1).mean() * 100)
        rows.append((i, round(t, 2), round(feed, 3),
                     round(STATE["feed_actual"], 3), round(lum, 3),
                     round(hot, 1), round(TIP_LAMP["k"], 3),
                     round(TIP_LAMP["d"] * 1000, 1),
                     int(STATE["flags"]) >> 2 & 1))
        i += 1
    print("[fly] i t feed actual lum hot% lampk dmin_mm lumen")
    for r in rows:
        print("[fly]", *r)


def run_smoke():
    OUT_DIR.mkdir(exist_ok=True)
    ext_cam = build_scene()
    sc = bpy.context.scene
    eng = set_eevee(sc)
    if os.environ.get("BLENDLIVE_TAA"):
        sc.eevee.taa_render_samples = int(os.environ["BLENDLIVE_TAA"])
    try:
        sc.view_settings.view_transform = 'AgX'
    except Exception:
        pass
    print(f"[smoke] engine={eng} view={sc.view_settings.view_transform}")

    if ARGS["xray"]:
        toggle_xray()
    if ARGS["cmd"]:
        for _ in range(5):
            send_command(ARGS["cmd"])
            time.sleep(0.02)
        t_end = time.time() + ARGS["wait"]
        while time.time() < t_end:
            poll_state()
            time.sleep(0.05)

    if not poll_state():
        # give the server one last second, then hard-fail (renders must be
        # from live physics, never the fallback pose)
        t_end = time.time() + 1.0
        got = False
        while time.time() < t_end and not got:
            got = poll_state()
            time.sleep(0.05)
        if not got:
            raise RuntimeError(
                "[smoke] no live server packet — start physics_server first")
    costs = []
    for _ in range(120):
        costs.append(apply_state())
    costs.sort()
    print(f"[smoke] apply_ms median={costs[len(costs)//2]:.3f} "
          f"p95={costs[int(len(costs)*0.95)]:.3f} max={costs[-1]:.3f}")
    if not tube_gate():
        raise RuntimeError("[smoke] tube gate FAILED")
    for _ in range(30):
        apply_state()
        update_tip_lamp(1.0 / 60.0)
    print(f"[smoke] lamp auto-exposure k={TIP_LAMP['k']:.3f} "
          f"energy={TIP_LAMP['light'].energy:.5f} (e0={TIP_LAMP['e0']})")

    if os.environ.get("BLENDLIVE_TIPTEST"):
        m = TIP_CAM.matrix_world.to_3x3()
        print("[tiptest] cam right(world)", [round(x, 2) for x in m @ Vector((1, 0, 0))],
              "up", [round(x, 2) for x in m @ Vector((0, 1, 0))],
              "fwd", [round(x, 2) for x in m @ Vector((0, 0, -1))])
        for u, v in ((0, 0), (40, 0), (0, 40), (-40, 0), (0, -40), (200, 100), (0, 300), (250, 250)):
            CMD_STATE.update(tip_u=float(u), tip_v=float(v))
            tip_to_shape()
            print("[tiptest]", u, v, "-> dist", round(CMD_STATE["dist_bend_deg"], 1),
                  "prox", round(CMD_STATE["prox_bend_deg"], 1),
                  "dir", round(CMD_STATE["dist_dir_deg"], 1),
                  "clamped", round(CMD_STATE["tip_u"], 1), round(CMD_STATE["tip_v"], 1))
    if ARGS["fly"]:
        run_fly(ext_cam)
        return
    if ARGS["closeup"]:
        tip = tip_vec()
        ext_cam.location = tip + Vector((0.03, -0.035, 0.02))
        ext_cam.rotation_euler = (tip - ext_cam.location).to_track_quat(
            '-Z', 'Y').to_euler()
        ext_cam.data.lens = 60
    render_views(ext_cam, ARGS["tag"])
    print("[smoke] done")


# ---------------------------------------------------------------- main

def start_live(window):
    global TWIN_INPUT, TWIN_FRAMES, NATIVE_CONTROLS
    area = LEFT_AREA['area']
    region = next(r for r in area.regions if r.type == 'WINDOW')
    with bpy.context.temp_override(window=window, screen=window.screen, area=area, region=region):
        home_state()
        apply_state()
        if EXTERNAL:
            from twin_view import KeyboardBridge, FrameExporter
            TWIN_INPUT = KeyboardBridge()
            TWIN_FRAMES = FrameExporter()
            if NATIVE_PANEL:
                from native_controls import NativeControls
                NATIVE_CONTROLS = NativeControls(CONTROL_AREA['area'], STATE, TWIN_INPUT)
        bpy.utils.register_class(BronchLiveOperator)
        bpy.ops.wm.bronch_live('INVOKE_DEFAULT')


def main():
    if EXTERNAL:
        bpy.context.preferences.view.show_splash = False
    if ARGS['smoke']:
        run_smoke()
        return
    window = bpy.context.window
    build_scene()
    if setup_layout(TIP_CAM):
        start_live(window)


if __name__ == '__main__':
    main()
