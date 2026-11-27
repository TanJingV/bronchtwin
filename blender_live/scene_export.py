"""Compiled mesh and pose export from the Blender simulation; no physics loop."""
import json
from pathlib import Path
import numpy as np
import mujoco
TUBE_RADIUS = 0.00175
CACHE_DIR = Path("cache")
MANIFEST_PATH = Path("scene_manifest.json")

def name_id(model, obj, name):
    i = mujoco.mj_name2id(model, obj, name)
    if i < 0:
        raise RuntimeError(f"missing {name}")
    return i

def robot_chain_ids(model):
    """True serial path: cable_stiff .. body owning site tip_center."""
    start = name_id(model, mujoco.mjtObj.mjOBJ_BODY, "cable_stiff")
    tip_site = name_id(model, mujoco.mjtObj.mjOBJ_SITE, "tip_center")
    tip_body = int(model.site_bodyid[tip_site])
    path = [tip_body]
    while path[-1] != start:
        parent = int(model.body_parentid[path[-1]])
        if parent <= 0:
            raise RuntimeError("tip_center body is not under cable_stiff")
        path.append(parent)
    return list(reversed(path))

def section_split(model, chain):
    """Index in `chain` where the active TDCR (active_tdcr_base) starts."""
    act = name_id(model, mujoco.mjtObj.mjOBJ_BODY, "active_tdcr_base")
    return chain.index(act) if act in chain else len(chain)

def robot_collision_geoms(model, chain):
    """ONE collidable geom per chain body, ordered along the chain.

    Per body prefer the capsule; drop `__core` cylinders and any geom whose
    local center duplicates an already-kept one (<0.1 mm)."""
    chain_pos = {b: i for i, b in enumerate(chain)}
    by_body = {}
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        if model.geom_type[g] not in (
                int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
            continue
        b = int(model.geom_bodyid[g])
        if b not in chain_pos:
            continue
        by_body.setdefault(chain_pos[b], []).append(g)
    out = []
    for pos in sorted(by_body):
        cands = sorted(by_body[pos],
                       key=lambda g: (model.geom_type[g]
                                      != mujoco.mjtGeom.mjGEOM_CAPSULE, g))
        kept = None
        for g in cands:
            if kept is not None:
                continue  # strictly one geom per chain body (capsule first)
            kept = g
            out.append({
                "geom_id": int(g),
                "body_id": int(model.geom_bodyid[g]),
                "radius": float(model.geom_size[g][0]),
                "half": float(model.geom_size[g][1]),
            })
    return out

def tube_polyline_points(data, tube_geoms):
    """World-space polyline through each geom's axis endpoints, oriented so
    every geom's first endpoint is nearest the previous last endpoint."""
    gids = np.asarray([g["geom_id"] for g in tube_geoms])
    centers = np.asarray(data.geom_xpos[gids])
    axes = np.asarray(data.geom_xmat[gids].reshape(-1, 3, 3)[:, :, 2])
    pts = []
    n = len(tube_geoms)
    for i, g in enumerate(tube_geoms):
        a = axes[i] * g["half"]
        p0, p1 = centers[i] - a, centers[i] + a
        # forward = endpoint nearer the next geom's center (overlap-robust)
        nxt = centers[i + 1] if i + 1 < n else None
        if nxt is not None and np.linalg.norm(p0 - nxt) < np.linalg.norm(
                p1 - nxt):
            p0, p1 = p1, p0
        if pts and np.linalg.norm(p0 - pts[-1]) < 1e-5:
            pts.append(p1)          # skip duplicated joint point
        else:
            pts.extend((p0, p1))
    return np.asarray(pts)

def home_tube_state(data, tube_geoms):
    """Home-pose world centers + axes per tube geom (for manifest/fallback)."""
    gids = np.asarray([g["geom_id"] for g in tube_geoms])
    centers = np.asarray(data.geom_xpos[gids])
    axes = np.asarray(data.geom_xmat[gids].reshape(-1, 3, 3)[:, :, 2])
    return np.concatenate([centers, axes], axis=1).tolist()

def visible_mesh_geoms(model):
    """Visible mesh geoms: skip group 4/5 (collision-only) and alpha=0."""
    out = []
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if model.geom_group[g] in (4, 5) and model.geom(g).name != 'bronchial_visual':
            continue
        if model.geom_rgba[g][3] <= 0.01 and model.geom(g).name != 'bronchial_visual':
            continue
        mid = model.geom_dataid[g]
        mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid)
        out.append({
            "geom_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g),
            "body_id": int(model.geom_bodyid[g]),
            "mesh_name": mesh_name,
            "pos": model.geom_pos[g].tolist(),
            "quat": model.geom_quat[g].tolist(),
        })
    return out

def export_mesh(model, mesh_id):
    """Compiled (inertial-frame) mesh geometry -> cache/<name>.npz."""
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
    CACHE_DIR.mkdir(exist_ok=True)
    out = CACHE_DIR / f"{name}.npz"
    v0, vn = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
    f0, fn = model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
    verts = model.mesh_vert[v0:v0 + vn].astype(np.float32)
    faces = model.mesh_face[f0:f0 + fn].astype(np.int32)
    np.savez(out, verts=verts, faces=faces)
    return str(out)

def build_manifest(model, data):
    chain = robot_chain_ids(model)
    geoms = visible_mesh_geoms(model)
    for g in geoms:
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, g["mesh_name"])
        g["npz_path"] = export_mesh(model, mid)
    tube_geoms = robot_collision_geoms(model, chain)
    cam = name_id(model, mujoco.mjtObj.mjOBJ_CAMERA, "tip_camera")
    tip_site = name_id(model, mujoco.mjtObj.mjOBJ_SITE, "tip_center")

    spacing = []
    prev = None
    for b in chain:
        p = np.asarray(data.xpos[b])
        if prev is not None:
            spacing.append(float(np.linalg.norm(p - prev)))
        prev = p
    max_sp = max(spacing) if spacing else 0.0
    assert max_sp <= 0.0217 + 1e-6, f"chain spacing {max_sp*1000:.2f} mm > 21.7"
    chain_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in chain]
    print(f"[manifest] chain ({len(chain)}): {chain_names}", flush=True)
    print(f"[manifest] max point spacing = {max_sp*1000:.2f} mm  "
          f"tube_geoms={len(tube_geoms)}", flush=True)

    manifest = {
        "body_names": [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
            for b in range(model.nbody)
        ],
        "robot_chain_ids": chain,
        "active_start_index": section_split(model, chain),
        "mesh_geoms": geoms,
        "tube_geoms": tube_geoms,
        "tip_camera": {
            "body_id": int(model.cam_bodyid[cam]),
            "pos": model.cam_pos[cam].tolist(),
            "quat": model.cam_quat[cam].tolist(),
            "fovy": float(model.cam_fovy[cam]),
        },
        "tip_site_id": int(tip_site),
        "tube_radius": TUBE_RADIUS,
        "wire_baseline": model.key_ctrl[
            name_id(model, mujoco.mjtObj.mjOBJ_KEY, "home")][1:7].tolist(),
        "nbody": int(model.nbody),
        "home_xpos": data.xpos.reshape(-1).tolist(),
        "home_xquat": data.xquat.reshape(-1).tolist(),
        "home_tip": data.site_xpos[tip_site].tolist(),
        "home_tube": home_tube_state(data, tube_geoms),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest
