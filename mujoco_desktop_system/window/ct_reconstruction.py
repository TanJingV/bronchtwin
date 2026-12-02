"""End-to-end Lung CT Scan -> 3D Simulation Model & Centerline Reconstruction Pipeline.

Supports:
  - Clinical & animal DICOM series directories (``.dcm``)
  - NIfTI volumes (``.nii``, ``.nii.gz``), NRRD (``.nrrd``), and MetaImage (``.mhd``)
  - Automatic raw-CT airway tree segmentation (both in-vivo chest CT and ex-vivo lung CT)
    with explosion-controlled wavefront region growing & tubular dark-lumen enhancement
  - Optional companion/custom airway mask reconstruction (``*_label_airways.nii.gz`` etc.)
  - Cycle-free topological 3D centerline tree extraction & standard IGES 106/12 export
  - Canonical BronchTwin ``model_mm`` frame alignment (coaxial with continuum robot Home pose)
  - Closed 2-manifold hollow-wall collision STL (``bad_edges == 0`` verified for ``LumenClearance``
    & MuJoCo ``flexcomp``) + smooth high-detail visual mucosa STL + ready-to-run MuJoCo XML package
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
import glob
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Callable
import xml.etree.ElementTree as ET

import networkx as nx
import numpy as np
from scipy import ndimage
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

try:
    from .ct_dl_segmentation import (
        ATM26_LEFT_CLASSES,
        ATM26_RIGHT_CLASSES,
        ATM26_SEGMENT_NAMES_ZH_EN,
        ATM26_T2_LABELS,
        ATM26_TRACHEA_CLASS,
        load_medical_volume_sitk_lps,
        sanitize_scanner_fov_zyx,
        segment_airway_atm26_dl,
    )
except ImportError:
    from ct_dl_segmentation import (
        ATM26_LEFT_CLASSES,
        ATM26_RIGHT_CLASSES,
        ATM26_SEGMENT_NAMES_ZH_EN,
        ATM26_T2_LABELS,
        ATM26_TRACHEA_CLASS,
        load_medical_volume_sitk_lps,
        sanitize_scanner_fov_zyx,
        segment_airway_atm26_dl,
    )


REPO_ROOT = Path(__file__).resolve().parents[2]
CT_SCANS_DIR = REPO_ROOT / "data" / "ct_scans"
CT_MODELS_DIR = REPO_ROOT / "data" / "ct_models"
TEMPLATE_MUJOCO_XML = REPO_ROOT / "mujoco_desktop_system" / "meshes" / "bronchtwin.xml"
SHARED_ROBOT_ASSETS_DIR = REPO_ROOT / "mujoco_desktop_system" / "meshes" / "assets"

# Canonical tracheal inlet anchor in BronchTwin model_mm so the continuum robot
# at Home pose ([4.795, -139.8, 40.64], dir=[0, +1, 0]) enters coaxially.
CANONICAL_TRACHEA_ROOT_MM = np.array([4.80, -95.00, 40.64], dtype=float)


@dataclass
class CTVolumeData:
    """Loaded 3D CT scalar volume in (Z, Y, X) order with physical geometry."""

    path: str
    format_kind: str  # 'dicom' | 'nifti' | 'nrrd' | 'mhd'
    hu_zyx: np.ndarray  # float32/int16 (nz, ny, nx)
    spacing_zyx_mm: tuple[float, float, float]  # (sz, sy, sx) in mm
    origin_xyz_mm: tuple[float, float, float]
    direction_xyz: np.ndarray  # 3x3 voxel-xyz to physical-mm rotation/flip
    companion_airway_mask_path: str | None = None
    companion_lung_mask_path: str | None = None
    title: str = ""
    is_canonical_lps: bool = False

    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.hu_zyx.shape)

    @property
    def spacing_xyz_mm(self) -> tuple[float, float, float]:
        sz, sy, sx = self.spacing_zyx_mm
        return (sx, sy, sz)


@dataclass
class ReconstructionConfig:
    """User-configurable parameters for unified zero-tuning CT -> 3D airway reconstruction."""

    model_name: str = ""
    segmentation_mode: str = "universal"  # Unified 3-Fold ATM'26 3D nnU-Net + continuous SDF (or 'mask' with custom_mask_path)
    custom_mask_path: str | None = None
    hu_threshold: float = -875.0
    iso_pitch_mm: float = 0.68
    wall_thickness_mm: float = 1.65
    min_branch_length_mm: float = 4.5
    min_lumen_radius_mm: float = 0.55
    scale_factor: float = 1.0
    target_collision_faces: int = 38000
    target_visual_faces: int = 120000
    smooth_iterations: int = 12


@dataclass
class ReconstructionResult:
    """Complete output package metadata for a CT-reconstructed 3D simulation model."""

    model_id: str
    model_name: str
    package_dir: str
    mujoco_xml_path: str
    visual_stl_path: str
    collision_stl_path: str
    centerline_igs_path: str
    routes_json_path: str
    manifest_path: str
    source_ct_path: str
    segmentation_used: str
    trachea_root_mm: list[float]
    carina_mm: list[float]
    branch_count: int
    terminal_count: int
    visual_faces: int
    collision_faces: int
    collision_bad_edges: int
    lumen_verified: bool
    elapsed_s: float
    sample_terminals_mm: list[list[float]] = field(default_factory=list)


ProgressCallback = Callable[[int, str], None]


def _notify(cb: ProgressCallback | None, pct: int, msg: str) -> None:
    if cb is not None:
        cb(int(max(0, min(100, pct))), str(msg))


# ---------------------------------------------------------------------------
# 1. Dataset Discovery & Multi-Format CT Volume Loading
# ---------------------------------------------------------------------------

def discover_dicom_series(root_dir: str | Path) -> list[dict]:
    """Recursively find usable volumetric CT DICOM series (>= 30 slices) under ``root_dir``."""
    root = Path(root_dir)
    if not root.exists():
        return []
    results = []
    for cur_root, _dirs, files in os.walk(root):
        dcm_files = [f for f in files if f.lower().endswith(".dcm")]
        if len(dcm_files) >= 30:
            p = Path(cur_root)
            rel = p.relative_to(root).as_posix() if p != root else p.name
            results.append({
                "path": str(p.resolve()),
                "rel_path": rel,
                "slice_count": len(dcm_files),
                "format": "dicom",
            })
    results.sort(key=lambda d: (-d["slice_count"], d["rel_path"]))
    return results


def scan_project_ct_catalog(ct_root: str | Path = CT_SCANS_DIR) -> list[dict]:
    """Scan ``data/ct_scans`` for all local DICOM series and public NIfTI/NRRD/MHD volumes."""
    root = Path(ct_root)
    entries: list[dict] = []
    if not root.is_dir():
        return entries

    # 1) Volumetric single-file formats (.nii.gz, .nii, .nrrd, .mhd)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        low = path.name.lower()
        if "label_" in low or low.endswith("_mask.nii.gz") or low.endswith("_seg.nii.gz"):
            continue
        if low.endswith((".nii.gz", ".nii", ".nrrd", ".mhd")):
            source_group = "public" if "public" in path.parts else "local"
            companion_airway = _find_companion_mask(path, "airways")
            companion_lung = _find_companion_mask(path, "lungs")
            parent_tag = path.parent.name
            label = f"[{'公开' if source_group == 'public' else '本地'}] {parent_tag} / {path.name}"
            if companion_airway:
                label += " (含气道标注)"
            entries.append({
                "id": _slugify(f"{parent_tag}_{path.stem.replace('.nii', '')}"),
                "label": label,
                "source_group": source_group,
                "format": "nifti" if ".nii" in low else ("nrrd" if low.endswith(".nrrd") else "mhd"),
                "path": str(path.resolve()),
                "size_mb": round(path.stat().st_size / 1e6, 2),
                "companion_airway_mask": companion_airway,
                "companion_lung_mask": companion_lung,
            })

    # 2) DICOM slice directories
    for dcm in discover_dicom_series(root):
        p = Path(dcm["path"])
        source_group = "public" if "public" in p.parts else "local"
        rel = p.relative_to(root).as_posix()
        parts = rel.split("/")
        case_tag = parts[1] if len(parts) > 1 else parts[0]
        series_tag = p.name
        total_bytes = sum(f.stat().st_size for f in p.glob("*.dcm"))
        entries.append({
            "id": _slugify(f"{case_tag}_{series_tag}"),
            "label": f"[{'公开' if source_group == 'public' else '本地'}] {case_tag} / {series_tag} ({dcm['slice_count']} 层 DICOM)",
            "source_group": source_group,
            "format": "dicom",
            "path": str(p.resolve()),
            "slice_count": dcm["slice_count"],
            "size_mb": round(total_bytes / 1e6, 2),
            "companion_airway_mask": None,
            "companion_lung_mask": None,
        })

    catalog_path = root / "catalog.json"
    try:
        catalog_path.write_text(
            json.dumps({"updated_at": datetime.now().isoformat(timespec="seconds"), "datasets": entries},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
    return entries


def list_generated_ct_models(models_root: str | Path = CT_MODELS_DIR) -> list[dict]:
    """Return metadata for all CT-reconstructed 3D simulation packages in ``data/ct_models``."""
    root = Path(models_root)
    if not root.is_dir():
        return []
    models: list[dict] = []
    for manifest_file in sorted(root.glob("*/ct_model_manifest.json")):
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            xml_path = Path(data.get("mujoco_xml_path", ""))
            if not xml_path.is_file():
                xml_path = manifest_file.parent / f"{manifest_file.parent.name}.xml"
            if xml_path.is_file():
                data["mujoco_xml_path"] = str(xml_path.resolve())
                data["visual_stl_path"] = str((manifest_file.parent / "visual_airway.stl").resolve())
                data["collision_stl_path"] = str((manifest_file.parent / "collision_wall.stl").resolve())
                data["centerline_igs_path"] = str((manifest_file.parent / "centerline.igs").resolve())
                models.append(data)
        except Exception:
            continue
    return models


def find_ct_model_manifest_for_xml(xml_path: str | Path | None) -> dict | None:
    """If ``xml_path`` belongs to a CT-generated model package, return its manifest dict."""
    if not xml_path:
        return None
    p = Path(xml_path).resolve()
    manifest = p.parent / "ct_model_manifest.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            data["package_dir"] = str(p.parent)
            data["mujoco_xml_path"] = str(p)
            data["visual_stl_path"] = str((p.parent / "visual_airway.stl").resolve())
            data["collision_stl_path"] = str((p.parent / "collision_wall.stl").resolve())
            data["centerline_igs_path"] = str((p.parent / "centerline.igs").resolve())
            return data
        except Exception:
            return None
    return None


def _find_companion_mask(ct_path: Path, suffix_kind: str) -> str | None:
    stem = ct_path.name
    for ext in (".nii.gz", ".nii", ".nrrd"):
        if stem.lower().endswith(ext):
            base = stem[: -len(ext)]
            for pattern in (
                f"{base}_label_{suffix_kind}{ext}",
                f"{base}_{suffix_kind}{ext}",
                f"{base}_mask{ext}" if suffix_kind == "airways" else "",
            ):
                if pattern:
                    cand = ct_path.with_name(pattern)
                    if cand.is_file():
                        return str(cand.resolve())
    return None


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", text.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or f"ct_model_{int(time.time())}"


def load_ct_volume(path: str | Path, *, sanitize_hu: bool = True) -> CTVolumeData:
    """Load a 3D CT volume into canonical ``LPS`` physical orientation via SimpleITK (VTK fallback)."""
    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"CT 数据路径不存在: {target}")

    if target.is_dir():
        dcm_here = list(target.glob("*.dcm"))
        if len(dcm_here) < 10:
            sub_series = discover_dicom_series(target)
            if not sub_series:
                vol_files = [
                    p for p in target.iterdir()
                    if p.is_file() and p.name.lower().endswith((".nii.gz", ".nii", ".nrrd", ".mhd", ".mha"))
                    and "label_" not in p.name.lower()
                ]
                if vol_files:
                    return load_ct_volume(vol_files[0], sanitize_hu=sanitize_hu)
                raise ValueError(f"目录中未找到有效的 DICOM 序列或 NIfTI/NRRD 体数据: {target}")
            target = Path(sub_series[0]["path"])
    elif target.name.lower().endswith(".dcm"):
        return load_ct_volume(target.parent, sanitize_hu=sanitize_hu)

    # Primary clinical loader: SimpleITK GDCM/ITK + canonical LPS orientation
    try:
        loaded = load_medical_volume_sitk_lps(target)
        arr = loaded["hu_zyx"]
        if sanitize_hu and float(arr.min()) < -100.0:
            sanitize_scanner_fov_zyx(arr)
        comp_airway = None if target.is_dir() else _find_companion_mask(target, "airways")
        comp_lung = None if target.is_dir() else _find_companion_mask(target, "lungs")
        return CTVolumeData(
            path=str(target),
            format_kind=loaded["format_kind"],
            hu_zyx=arr,
            spacing_zyx_mm=loaded["spacing_zyx_mm"],
            origin_xyz_mm=loaded["origin_xyz_mm"],
            direction_xyz=loaded["direction_xyz"],
            companion_airway_mask_path=comp_airway,
            companion_lung_mask_path=comp_lung,
            title=f"{target.parent.name}/{target.name}",
            is_canonical_lps=True,
        )
    except Exception:
        pass

    # Fallback VTK reader if SimpleITK is unavailable
    if target.is_dir():
        reader = vtk.vtkDICOMImageReader()
        reader.SetDirectoryName(str(target))
        reader.Update()
        out = reader.GetOutput()
        nx, ny, nz = out.GetDimensions()
        if nz < 10:
            raise ValueError(f"DICOM 序列切片过少 ({nx}x{ny}x{nz}): {target}")
        sx, sy, sz = (float(v) for v in out.GetSpacing())
        ox, oy, oz = (float(v) for v in out.GetOrigin())
        scalars = out.GetPointData().GetScalars()
        arr = vtk_to_numpy(scalars).reshape(nz, ny, nx).astype(np.float32, copy=True)
        if sanitize_hu and float(arr.min()) < -100.0:
            sanitize_scanner_fov_zyx(arr)
        return CTVolumeData(
            path=str(target),
            format_kind="dicom",
            hu_zyx=arr,
            spacing_zyx_mm=(abs(sz), abs(sy), abs(sx)),
            origin_xyz_mm=(ox, oy, oz),
            direction_xyz=np.eye(3, dtype=float),
            title=f"{target.parent.name}/{target.name}",
            is_canonical_lps=False,
        )

    low = target.name.lower()
    direction = np.eye(3, dtype=float)
    if low.endswith((".nii", ".nii.gz")):
        reader = vtk.vtkNIFTIImageReader()
        reader.SetFileName(str(target))
        reader.Update()
        out = reader.GetOutput()
        kind = "nifti"
    elif low.endswith(".nrrd"):
        reader = vtk.vtkNrrdReader()
        reader.SetFileName(str(target))
        reader.Update()
        out = reader.GetOutput()
        if hasattr(out, "GetDirectionMatrix") and out.GetDirectionMatrix() is not None:
            dm = out.GetDirectionMatrix()
            direction = np.array([[dm.GetElement(i, j) for j in range(3)] for i in range(3)], dtype=float)
        kind = "nrrd"
    elif low.endswith((".mhd", ".mha")):
        reader = vtk.vtkMetaImageReader()
        reader.SetFileName(str(target))
        reader.Update()
        out = reader.GetOutput()
        kind = "mhd"
    else:
        raise ValueError(f"不支持的 CT 文件格式: {target.name}")

    nx, ny, nz = out.GetDimensions()
    if min(nx, ny, nz) < 8:
        raise ValueError(f"体数据尺寸无效 ({nx}x{ny}x{nz}): {target}")
    sx, sy, sz = (float(v) for v in out.GetSpacing())
    ox, oy, oz = (float(v) for v in out.GetOrigin())
    arr = vtk_to_numpy(out.GetPointData().GetScalars()).reshape(nz, ny, nx).astype(np.float32, copy=True)
    if sanitize_hu and float(arr.min()) < -100.0:
        sanitize_scanner_fov_zyx(arr)

    return CTVolumeData(
        path=str(target),
        format_kind=kind,
        hu_zyx=arr,
        spacing_zyx_mm=(abs(sz), abs(sy), abs(sx)),
        origin_xyz_mm=(ox, oy, oz),
        direction_xyz=direction,
        companion_airway_mask_path=_find_companion_mask(target, "airways"),
        companion_lung_mask_path=_find_companion_mask(target, "lungs"),
        title=f"{target.parent.name}/{target.name}",
        is_canonical_lps=False,
    )


def _load_mask_volume_zyx(mask_path: str | Path, expected_shape_zyx: tuple[int, int, int]) -> np.ndarray:
    vol = load_ct_volume(mask_path, sanitize_hu=False)
    mask = vol.hu_zyx > 0.5
    if mask.shape != expected_shape_zyx:
        zoom = tuple(e / s for e, s in zip(expected_shape_zyx, mask.shape))
        mask = ndimage.zoom(mask.astype(np.uint8), zoom, order=0) > 0
    return mask


# ---------------------------------------------------------------------------
# 2. Isotropic Resampling & Automatic Raw-CT Airway Tree Segmentation
# ---------------------------------------------------------------------------

def _resample_isotropic_zyx(
    arr_zyx: np.ndarray,
    spacing_zyx_mm: tuple[float, float, float],
    pitch_mm: float,
    *,
    is_mask: bool = False,
) -> tuple[np.ndarray, float]:
    pitch = float(max(0.48, min(2.0, pitch_mm)))
    zoom = tuple(float(sp) / pitch for sp in spacing_zyx_mm)
    # Guard memory for huge volumes while keeping sub-millimeter distal bronchi crisp
    est_voxels = float(np.prod([s * z for s, z in zip(arr_zyx.shape, zoom)]))
    if est_voxels > 1.45e8:
        scale_down = (1.45e8 / est_voxels) ** (1.0 / 3.0)
        zoom = tuple(z * scale_down for z in zoom)
        pitch = float(spacing_zyx_mm[0]) / zoom[0]
    if is_mask:
        # Anti-aliased trilinear resampling prevents thin diagonal bronchioles from breaking!
        out = ndimage.zoom(arr_zyx.astype(np.float32), zoom, order=1) >= 0.30
    else:
        out = ndimage.zoom(arr_zyx.astype(np.float32), zoom, order=1)
    return out, pitch


def _compute_closed_body_3d(body_mask: np.ndarray, pitch_mm: float) -> np.ndarray:
    """Fast 3D slice-wise outer body closing (~4.2 mm to seal metal-artifact skin streaks) + hole filling."""
    nz, ny, nx = body_mask.shape
    ds = 2 if min(ny, nx) >= 160 else 1
    sub = body_mask[:, ::ds, ::ds]
    close_r = max(2, int(round(4.2 / (pitch_mm * ds))))
    yy, xx = np.ogrid[-close_r : close_r + 1, -close_r : close_r + 1]
    disk = (xx * xx + yy * yy) <= close_r * close_r

    closed = np.zeros_like(body_mask, dtype=bool)
    for z in range(nz):
        b_sub = sub[z]
        if not np.any(b_sub):
            continue
        c_sub = ndimage.binary_fill_holes(ndimage.binary_closing(b_sub, structure=disk))
        if ds > 1:
            up = np.repeat(np.repeat(c_sub, ds, axis=0), ds, axis=1)[:ny, :nx]
            closed[z] = ndimage.binary_fill_holes(body_mask[z] | up)
        else:
            closed[z] = c_sub
    return closed


def _find_invivo_trachea_seed(
    hu: np.ndarray,
    body_mask: np.ndarray,
    pitch_mm: float,
    *,
    closed_body_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Locate the superior trachea lumen seed in an in-vivo chest CT.

    Scans both superior/inferior ends of Z to stay agnostic to slice ordering.
    Returns ``(seed_mask_3d, superior_sign)`` where ``superior_sign`` is ``+1`` if
    trachea inlet is near ``z = nz-1`` or ``-1`` if near ``z = 0``.
    """
    nz, ny, nx = hu.shape
    area_px_min = max(6, int(round(math.pi * (3.0 / pitch_mm) ** 2)))
    area_px_max = int(round(math.pi * (19.5 / pitch_mm) ** 2))
    closed_all = closed_body_3d if closed_body_3d is not None else _compute_closed_body_3d(body_mask, pitch_mm)

    # Pre-label core air (-880 HU) inside closed body so <3.2 mL esophagus/neck/gut bubbles are strictly skipped!
    core_air = closed_all & (~body_mask) & (hu <= -880.0)
    lbl_core, _ = ndimage.label(core_air, structure=ndimage.generate_binary_structure(3, 2))
    core_counts = np.bincount(lbl_core.ravel())
    core_counts[0] = 0
    voxel_ml = (pitch_mm ** 3) / 1000.0
    max_track_slices = max(14, int(round(20.0 / pitch_mm)))
    seed_slices = max(10, int(round(14.0 / pitch_mm)))

    best_end = None
    best_score = -1.0
    best_tracks: list[tuple[int, np.ndarray, float, float]] = []

    for sign, z_indices in (
        (1, range(nz - 1, max(1, int(nz * 0.55)), -1)),
        (-1, range(0, min(nz - 1, int(nz * 0.45)))),
    ):
        tracks: list[tuple[int, np.ndarray, float, float]] = []
        prev_cy_cx: tuple[float, float] | None = None
        for z in z_indices:
            b_slice = body_mask[z]
            if np.count_nonzero(b_slice) < area_px_max:
                continue
            closed_body = closed_all[z]
            ys, xs = np.nonzero(closed_body)
            by0, by1 = int(ys.min()), int(ys.max())
            bx0, bx1 = int(xs.min()), int(xs.max())
            bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
            mid_x, mid_y = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)

            cav = closed_body & (~b_slice) & (hu[z] <= -870.0)
            lbl, n_cc = ndimage.label(cav)
            if n_cc == 0:
                continue
            best_slice_cand = None
            for cid in range(1, n_cc + 1):
                comp = lbl == cid
                area = int(np.count_nonzero(comp))
                if not (area_px_min <= area <= area_px_max):
                    continue
                cy_arr, cx_arr = np.nonzero(comp)
                h_box = int(cy_arr.max() - cy_arr.min()) + 1
                w_box = int(cx_arr.max() - cx_arr.min()) + 1
                aspect = h_box / max(1.0, float(w_box))
                fill_ratio = area / float(h_box * w_box)
                if not (0.38 <= aspect <= 2.50 and fill_ratio >= 0.38):
                    continue
                cy, cx = float(cy_arr.mean()), float(cx_arr.mean())
                if abs(cx - mid_x) > 0.34 * bw or abs(cy - mid_y) > 0.48 * bh:
                    continue
                # Strictly reject isolated <3.2 mL esophagus/neck/bowel bubbles!
                c_ids = lbl_core[z][comp]
                c_ids = c_ids[c_ids > 0]
                if not len(c_ids):
                    continue
                dom_id = int(np.bincount(c_ids).argmax())
                dom_ml = float(core_counts[dom_id]) * voxel_ml
                if dom_ml < 3.2:
                    continue
                tree_bonus = 10.0 if (4.5 <= dom_ml <= 500.0) else 3.0
                centrality = 1.0 - (abs(cx - mid_x) / (0.36 * bw))
                continuity = 0.0
                if prev_cy_cx is not None:
                    d_mm = math.hypot(cy - prev_cy_cx[0], cx - prev_cy_cx[1]) * pitch_mm
                    if d_mm < 7.5:
                        continuity = 2.5
                cand_score = tree_bonus + centrality + continuity + min(2.5, area / (area_px_min * 2.5))
                if best_slice_cand is None or cand_score > best_slice_cand[0]:
                    best_slice_cand = (cand_score, comp, cy, cx)
            if best_slice_cand is not None:
                _, comp, cy, cx = best_slice_cand
                tracks.append((z, comp, cy, cx))
                prev_cy_cx = (cy, cx)
                if len(tracks) >= max_track_slices:
                    break

        if len(tracks) >= 4:
            pts = np.array([[t[2], t[3]] for t in tracks], dtype=float)
            jitter_mm = float(np.median(np.linalg.norm(np.diff(pts, axis=0), axis=1))) * pitch_mm if len(pts) > 1 else 0.0
            cand_seed_ids = set()
            for z, comp, _cy, _cx in tracks[:seed_slices]:
                vals = lbl_core[z][comp]
                cand_seed_ids.update(int(v) for v in vals[vals > 0])
            reach_ml = sum(float(core_counts[i]) * voxel_ml for i in cand_seed_ids)
            if reach_ml < 3.2:
                continue
            reach_bonus = 50.0 if (4.5 <= reach_ml <= 550.0) else 25.0
            score = reach_bonus + len(tracks) * 2.5 - jitter_mm
            if score > best_score:
                best_score = score
                best_end = sign
                best_tracks = tracks

    if best_end is None or not best_tracks:
        raise RuntimeError("未能在胸部 CT 中自动定位主气管种子，请调整 HU 阈值或检查扫描范围。")

    seed = np.zeros_like(body_mask, dtype=bool)
    for z, comp, _cy, _cx in best_tracks[:seed_slices]:
        seed[z] |= comp
    # Keep largest connected component in seed
    lbl_s, n_s = ndimage.label(seed)
    if n_s > 1:
        counts = np.bincount(lbl_s.ravel())
        counts[0] = 0
        seed = lbl_s == int(np.argmax(counts))
    return seed, int(best_end)


def _estimate_anterior_vector_xyz(
    hu_zyx: np.ndarray,
    direction_xyz: np.ndarray,
    *,
    is_canonical_lps: bool = True,
) -> np.ndarray:
    """Estimate physical Patient Anterior unit vector.

    In SimpleITK canonical ``LPS`` coordinates (``+X = Left``, ``+Y = Posterior``, ``+Z = Superior``),
    Patient Anterior is strictly ``[0, -1, 0]``, cross-checked against vertebral bone vs chest centroid.
    """
    default_ant_y = -1.0 if is_canonical_lps else 1.0
    nz, ny, nx = hu_zyx.shape
    z0, z1 = int(nz * 0.25), max(int(nz * 0.25) + 1, int(nz * 0.75))
    step = max(1, (z1 - z0) // 24)
    slab = hu_zyx[z0:z1:step, ::2, ::2]
    body_zyx = np.argwhere(slab > -450.0)
    bone_zyx = np.argwhere(slab > 320.0)
    ant_local = np.array([0.0, default_ant_y, 0.0], dtype=float)
    if not is_canonical_lps and len(body_zyx) > 500 and len(bone_zyx) > 80:
        dy = float(body_zyx[:, 1].mean() - bone_zyx[:, 1].mean())
        if abs(dy) > 3.0:
            ant_local = np.array([0.0, 1.0 if dy > 0.0 else -1.0, 0.0], dtype=float)
    v = direction_xyz @ ant_local
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, default_ant_y, 0.0], dtype=float)


def _make_exvivo_or_fallback_seed(
    hu_iso: np.ndarray,
    pitch_mm: float,
    hu_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build pure excised-lung interior mask (stripping thin CT scanner table sheets!) and central trachea seed."""
    organ_raw = hu_iso > -845.0
    # Strip thin (<3.5 mm) carbon-fiber CT scanner table / tray sheets via 2x-subsampled morphological opening!
    sub = organ_raw[::2, ::2, ::2]
    sub_opened = ndimage.binary_opening(sub, structure=ndimage.generate_binary_structure(3, 1), iterations=2)
    lbl_s, n_s = ndimage.label(sub_opened, structure=ndimage.generate_binary_structure(3, 2))
    if n_s > 0:
        sz_s = np.bincount(lbl_s.ravel())
        sz_s[0] = 0
        # Keep substantial solid lung lobes (>= 15% of largest lobe so both Left & Right lobes stay!)
        max_lobe = float(np.max(sz_s))
        keep_ids = np.flatnonzero(sz_s >= max(20.0, 0.12 * max_lobe))
        keep_ids = keep_ids[keep_ids > 0]
        core_sub = np.isin(lbl_s, keep_ids)
        core_dil = ndimage.binary_dilation(core_sub, structure=ndimage.generate_binary_structure(3, 2), iterations=3)
        nz, ny, nx = organ_raw.shape
        up = np.repeat(np.repeat(np.repeat(core_dil, 2, axis=0), 2, axis=1), 2, axis=2)[:nz, :ny, :nx]
        organ = organ_raw & up
    else:
        lbl_o, n_o = ndimage.label(organ_raw)
        if n_o == 0:
            raise RuntimeError("CT 体数据中未检测到有效肺组织信号。")
        sz_o = np.bincount(lbl_o.ravel())
        sz_o[0] = 0
        organ = lbl_o == int(np.argmax(sz_o))

    # Fast 2x-subsampled 3-axis hole filling inside tight organ ROI (~0.4s instead of 45s!)
    oz, oy, ox = np.nonzero(organ)
    if len(oz) == 0:
        raise RuntimeError("离体肺组织掩膜为空。")
    z0, z1 = max(0, int(oz.min()) - 2), min(organ.shape[0], int(oz.max()) + 3)
    y0, y1 = max(0, int(oy.min()) - 2), min(organ.shape[1], int(oy.max()) + 3)
    x0, x1 = max(0, int(ox.min()) - 2), min(organ.shape[2], int(ox.max()) + 3)

    org_roi = organ[z0:z1, y0:y1, x0:x1]
    sub_roi = org_roi[::2, ::2, ::2]
    # Orthogonal >=2-plane 2D ring closure keeps open-ended cylindrical bronchi (closed rings in >=2
    # orthogonal slice planes) while excluding open flat interlobar fissures between collapsed lobes!
    sub_closed = ndimage.binary_closing(sub_roi, structure=ndimage.generate_binary_structure(3, 1), iterations=1)
    fill_cnt = np.zeros(sub_closed.shape, dtype=np.uint8)
    for ax in range(3):
        for idx in range(sub_closed.shape[ax]):
            sl = [slice(None)] * 3
            sl[ax] = idx
            fill_cnt[tuple(sl)] += ndimage.binary_fill_holes(sub_closed[tuple(sl)]).astype(np.uint8)
    filled_sub = fill_cnt >= 2
    if int(np.count_nonzero(filled_sub & (~sub_roi))) < 400:
        filled_sub = fill_cnt >= 1
    rz, ry, rx = org_roi.shape
    filled_roi = np.repeat(np.repeat(np.repeat(filled_sub, 2, axis=0), 2, axis=1), 2, axis=2)[:rz, :ry, :rx]
    interior = np.zeros_like(organ, dtype=bool)
    interior[z0:z1, y0:y1, x0:x1] = filled_roi & (~org_roi)

    core = interior & (hu_iso <= min(-920.0, hu_threshold - 15.0))
    lbl_c, n_c = ndimage.label(core, structure=ndimage.generate_binary_structure(3, 2))
    if n_c == 0:
        raise RuntimeError("肺腔内部未检测到气道管腔空气区域。")
    sz_c = np.bincount(lbl_c.ravel())
    sz_c[0] = 0
    main_air = lbl_c == int(np.argmax(sz_c))
    edt_core = ndimage.distance_transform_edt(main_air) * pitch_mm
    peak_zyx = np.unravel_index(int(np.argmax(edt_core)), edt_core.shape)
    peak_r = float(edt_core[peak_zyx])
    zz, yy, xx = np.ogrid[: hu_iso.shape[0], : hu_iso.shape[1], : hu_iso.shape[2]]
    seed_r_px = max(3.0, (peak_r * 1.6) / pitch_mm)
    seed_mask = main_air & (
        (zz - peak_zyx[0]) ** 2 + (yy - peak_zyx[1]) ** 2 + (xx - peak_zyx[2]) ** 2 <= seed_r_px ** 2
    )
    return interior, seed_mask


def segment_airway_lumen_isotropic(
    hu_iso: np.ndarray,
    pitch_mm: float,
    *,
    hu_threshold: float = -855.0,
    progress_cb: ProgressCallback | None = None,
) -> tuple[np.ndarray, dict]:
    """Segment a complete multi-generation 3D bronchial tree from raw isotropic HU volume."""
    _notify(progress_cb, 18, "正在分析胸腔/肺标本轮廓与主气管入口种子…")
    tissue_fraction = float(np.mean(hu_iso > -500.0))
    voxel_mm3 = pitch_mm ** 3

    sup_sign = 0
    if tissue_fraction >= 0.10:
        scan_kind = "in_vivo_chest_ct"
        body = hu_iso > -500.0
        lbl_b, n_b = ndimage.label(body)
        if n_b > 0:
            sz_b = np.bincount(lbl_b.ravel())
            sz_b[0] = 0
            body = lbl_b == int(np.argmax(sz_b))
        closed_body_3d = _compute_closed_body_3d(body, pitch_mm)
        interior = closed_body_3d & (~body)
        try:
            seed_mask, sup_sign = _find_invivo_trachea_seed(
                hu_iso, body, pitch_mm, closed_body_3d=closed_body_3d
            )
            interior |= seed_mask
        except Exception:
            scan_kind = "ex_vivo_lung_ct"
            interior, seed_mask = _make_exvivo_or_fallback_seed(hu_iso, pitch_mm, hu_threshold)
    else:
        scan_kind = "ex_vivo_lung_ct"
        interior, seed_mask = _make_exvivo_or_fallback_seed(hu_iso, pitch_mm, hu_threshold)

    _notify(progress_cb, 30, "正在执行多尺度黑顶帽管状增强与防泄漏波前支气管树生长…")
    iz, iy, ix = np.nonzero(interior | seed_mask)
    if len(iz) == 0:
        raise RuntimeError("未检测到胸腔或肺部内部有效感兴趣区域 (ROI)。")
    pad_roi = 3
    z0, z1 = max(0, int(iz.min()) - pad_roi), min(hu_iso.shape[0], int(iz.max()) + pad_roi + 1)
    y0, y1 = max(0, int(iy.min()) - pad_roi), min(hu_iso.shape[1], int(iy.max()) + pad_roi + 1)
    x0, x1 = max(0, int(ix.min()) - pad_roi), min(hu_iso.shape[2], int(ix.max()) + pad_roi + 1)

    hu_sub = hu_iso[z0:z1, y0:y1, x0:x1]
    int_sub = interior[z0:z1, y0:y1, x0:x1]
    mask_sub = seed_mask[z0:z1, y0:y1, x0:x1].copy()

    # Tight 3x3x3 black top-hat tubular enhancement: highlights thin 1.2-2.2 mm bronchi surrounded directly
    # by airway wall without bridging across distant pulmonary blood vessels in alveoli!
    hu_clipped = np.clip(hu_sub, -1024.0, 200.0)
    wall_contrast = ndimage.grey_closing(hu_clipped, size=(3, 3, 3)) - hu_clipped
    del hu_clipped

    struct_26 = ndimage.generate_binary_structure(3, 3)
    struct_18 = ndimage.generate_binary_structure(3, 2)
    struct_6 = ndimage.generate_binary_structure(3, 1)

    # Scale-adaptive dead-space caps from 3D seed EDT (proven on both 4 mm animal CTs & 9.5 mm human CTs!)
    seed_sub = mask_sub.copy()
    seed_edt_max = float(ndimage.distance_transform_edt(seed_sub).max()) * pitch_mm
    caliber_ratio = float(np.clip(seed_edt_max / 8.2, 0.45, 1.35))
    vol_scale = caliber_ratio ** 2.3

    if scan_kind == "ex_vivo_lung_ct":
        organ_hu_vals = hu_sub[(hu_sub > -880.0) & (hu_sub < -250.0)]
        alveolar_guard = float(np.percentile(organ_hu_vals, 12)) - 45.0 if len(organ_hu_vals) > 100 else -895.0
        target_hu = float(min(hu_threshold, max(-955.0, min(-865.0, alveolar_guard))))
        start_hu = -1002.0
        central_cap_ml = float(np.clip(125.0 * vol_scale, 28.0, 160.0))
        distal_ext_cap_ml = float(np.clip(9.5 * vol_scale, 2.2, 12.0))
        max_tree_ml = float(np.clip(155.0 * vol_scale, 38.0, 190.0))
        central_unlock_ml = float(np.clip(22.0 * vol_scale, 6.0, 32.0))
    elif seed_edt_max < 4.5:
        # Small experimental animal chest CT (e.g. 20-30 kg porcine/canine P146..P148, trachea r ~ 3-4 mm)
        target_hu = float(np.clip(hu_threshold, -970.0, -760.0))
        start_hu = -1000.0
        central_cap_ml = 22.0
        distal_ext_cap_ml = 2.2
        max_tree_ml = 32.0
        central_unlock_ml = 6.0
    else:
        # Adult human / large chest CT (trachea r >= 4.5 mm)
        target_hu = float(np.clip(hu_threshold, -970.0, -760.0))
        start_hu = -1000.0
        central_cap_ml = float(np.clip(85.0 * vol_scale, 42.0, 105.0))
        distal_ext_cap_ml = float(np.clip(8.5 * vol_scale, 5.5, 11.0))
        max_tree_ml = float(np.clip(115.0 * vol_scale, 55.0, 138.0))
        central_unlock_ml = float(np.clip(26.0 * vol_scale, 20.0, 32.0))

    thresholds = list(np.arange(start_hu, target_hu + 1.0, 10.0))
    if not thresholds or thresholds[-1] < target_hu:
        thresholds.append(target_hu)

    sz_z, sz_y, sz_x = mask_sub.shape
    voxel_ml = voxel_mm3 / 1000.0
    for t_idx, thr in enumerate(thresholds):
        cur_vol_ml = float(np.count_nonzero(mask_sub)) * voxel_ml
        pct = 30 + int(24 * (t_idx + 1) / len(thresholds))
        _notify(progress_cb, pct, f"多级支气管追踪 {thr:.0f} HU（已捕获 {cur_vol_ml:.1f} mL）…")
        if cur_vol_ml >= max_tree_ml * 0.98:
            break

        tubular_bonus = (
            (scan_kind == "in_vivo_chest_ct")
            & (thr >= -895.0)
            & (hu_sub <= thr + 50.0)
            & (wall_contrast >= 140.0)
        )
        allowed = int_sub & ((hu_sub <= thr) | tubular_bonus)
        delta_cand = allowed & (~mask_sub)
        if not np.any(delta_cand):
            continue

        lbl_c, n_c = ndimage.label(delta_cand, structure=struct_18)
        if n_c == 0:
            continue
        counts_c = np.bincount(lbl_c.ravel())

        mz, my, mx = np.nonzero(mask_sub)
        if len(mz) == 0:
            break
        bz0, bz1 = max(0, int(mz.min()) - 1), min(sz_z, int(mz.max()) + 2)
        by0, by1 = max(0, int(my.min()) - 1), min(sz_y, int(my.max()) + 2)
        bx0, bx1 = max(0, int(mx.min()) - 1), min(sz_x, int(mx.max()) + 2)

        rim_box = ndimage.binary_dilation(mask_sub[bz0:bz1, by0:by1, bx0:bx1], structure=struct_18, iterations=1)
        lbl_box = lbl_c[bz0:bz1, by0:by1, bx0:bx1]
        touch_ids = np.unique(lbl_box[rim_box & (lbl_box > 0)])
        if not len(touch_ids):
            continue

        ext_limit_ml = central_cap_ml if cur_vol_ml < central_unlock_ml else distal_ext_cap_ml
        valid_cids = [
            (float(counts_c[int(cid)]) * voxel_ml, int(cid))
            for cid in touch_ids
            if float(counts_c[int(cid)]) * voxel_ml <= ext_limit_ml
        ]
        if not valid_cids:
            continue
        valid_cids.sort(key=lambda item: item[0])
        accepted_ids = []
        running_ml = cur_vol_ml
        for ext_ml, cid in valid_cids:
            if running_ml + ext_ml <= max_tree_ml:
                accepted_ids.append(cid)
                running_ml += ext_ml
        if accepted_ids:
            mask_sub |= np.isin(lbl_c, accepted_ids)

    # Fallback for hyper-inflated ventilated animal CTs (e.g. P146/P147/P148 where alveoli are <-950 HU):
    # If Stage 1 stopped at the unbranched central trachea (X-span < 52 mm), pinch shut <1.6 mm terminal
    # alveolar pores via 3D morphological opening and propagate geodesic wavefront down the walled bronchi!
    mz_f, _my_f, mx_f = np.nonzero(mask_sub)
    if len(mx_f) > 0 and float(mx_f.max() - mx_f.min()) * pitch_mm < 52.0:
        opened_air = ndimage.binary_opening(
            int_sub & (hu_sub <= min(target_hu, -895.0)),
            structure=struct_6,
            iterations=1,
        )
        walled_bronchi = int_sub & (hu_sub <= target_hu) & (wall_contrast >= 150.0)
        al_fb = opened_air | walled_bronchi | mask_sub
        front_fb = ndimage.binary_dilation(mask_sub, structure=struct_18, iterations=1) & al_fb & (~mask_sub)
        fb_cap_ml = max(52.0, max_tree_ml)
        for _w in range(90):
            fz, fy, fx = np.nonzero(front_fb)
            if len(fz) == 0:
                break
            pre_fb = mask_sub.copy()
            bz0, bz1 = max(0, int(fz.min()) - 3), min(sz_z, int(fz.max()) + 4)
            by0, by1 = max(0, int(fy.min()) - 3), min(sz_y, int(fy.max()) + 4)
            bx0, bx1 = max(0, int(fx.min()) - 3), min(sz_x, int(fx.max()) + 4)
            step1 = (ndimage.binary_dilation(front_fb[bz0:bz1, by0:by1, bx0:bx1], structure=struct_18, iterations=1) | front_fb[bz0:bz1, by0:by1, bx0:bx1]) & al_fb[bz0:bz1, by0:by1, bx0:bx1]
            step2 = (ndimage.binary_dilation(step1, structure=struct_18, iterations=1) | step1) & al_fb[bz0:bz1, by0:by1, bx0:bx1]
            new_vox = step2 & (~mask_sub[bz0:bz1, by0:by1, bx0:bx1])
            if not np.any(new_vox):
                break
            mask_sub[bz0:bz1, by0:by1, bx0:bx1] |= new_vox
            if float(np.count_nonzero(mask_sub)) * voxel_ml > fb_cap_ml:
                mask_sub = pre_fb
                break
            nxt_fb = np.zeros_like(mask_sub, dtype=bool)
            rim_fb = ndimage.binary_dilation(new_vox, structure=struct_18, iterations=1)
            nxt_fb[bz0:bz1, by0:by1, bx0:bx1] = rim_fb & al_fb[bz0:bz1, by0:by1, bx0:bx1] & (~mask_sub[bz0:bz1, by0:by1, bx0:bx1])
            front_fb = nxt_fb

    lbl_m, n_m = ndimage.label(mask_sub, structure=struct_26)
    if n_m > 1:
        seed_cids = np.unique(lbl_m[seed_sub & (lbl_m > 0)])
        if len(seed_cids):
            mask_sub = np.isin(lbl_m, seed_cids)
        else:
            counts_m = np.bincount(lbl_m.ravel())
            counts_m[0] = 0
            mask_sub = lbl_m == int(np.argmax(counts_m))
    mask_sub = ndimage.binary_closing(mask_sub, structure=struct_6, iterations=1)
    mask_sub = ndimage.binary_fill_holes(mask_sub)

    mask = np.zeros_like(hu_iso, dtype=bool)
    mask[z0:z1, y0:y1, x0:x1] = mask_sub

    vol_ml = float(np.count_nonzero(mask)) * voxel_ml
    if vol_ml < 2.0:
        raise RuntimeError(f"分割出的气道体积过小 ({vol_ml:.2f} mL)，请适当调高 HU 阈值（如 -820 HU）。")

    stats = {
        "scan_kind": scan_kind,
        "tissue_fraction": round(tissue_fraction, 4),
        "segmented_volume_ml": round(vol_ml, 2),
        "superior_z_sign": sup_sign,
        "seed_radius_mm": round(seed_edt_max, 2),
    }
    return mask, stats


# ---------------------------------------------------------------------------
# 3. Topological 3D Centerline Tree Extraction & Canonical Frame Alignment
# ---------------------------------------------------------------------------

def _unbiased_lumen_edt_mm(cropped_mask: np.ndarray, cpad: int, pitch_mm: float) -> np.ndarray:
    """Compute 3D lumen radius EDT without artificial drop-off at open slice-cut boundaries."""
    ext = max(4, int(math.ceil(16.0 / pitch_mm)))
    # Inner bounding slices of the actual mask inside cropped_mask
    z_lo, z_hi = cpad, cropped_mask.shape[0] - cpad - 1
    y_lo, y_hi = cpad, cropped_mask.shape[1] - cpad - 1
    x_lo, x_hi = cpad, cropped_mask.shape[2] - cpad - 1

    work = cropped_mask[z_lo : z_hi + 1, y_lo : y_hi + 1, x_lo : x_hi + 1]
    min_open_px = max(8, int(round(12.0 / (pitch_mm * pitch_mm))))
    pads = [
        (ext if np.count_nonzero(work[0, :, :]) >= min_open_px else cpad,
         ext if np.count_nonzero(work[-1, :, :]) >= min_open_px else cpad),
        (ext if np.count_nonzero(work[:, 0, :]) >= min_open_px else cpad,
         ext if np.count_nonzero(work[:, -1, :]) >= min_open_px else cpad),
        (ext if np.count_nonzero(work[:, :, 0]) >= min_open_px else cpad,
         ext if np.count_nonzero(work[:, :, -1]) >= min_open_px else cpad),
    ]
    # Pad open cut faces with 'edge' replication so an open trachea cylinder keeps its true radius,
    # while closed faces get zero padding!
    padded = work
    for ax, (p_before, p_after) in enumerate(pads):
        if p_before == ext or p_after == ext:
            edge_pad = [(0, 0)] * 3
            edge_pad[ax] = (p_before if p_before == ext else 0, p_after if p_after == ext else 0)
            padded = np.pad(padded, edge_pad, mode="edge")
        zero_pad = [(0, 0)] * 3
        zero_pad[ax] = (cpad if p_before != ext else 1, cpad if p_after != ext else 1)
        padded = np.pad(padded, zero_pad, mode="constant", constant_values=False)

    edt_full = ndimage.distance_transform_edt(padded) * pitch_mm
    sz = (p_before + 1) if pads[0][0] == ext else cpad
    sy = (pads[1][0] + 1) if pads[1][0] == ext else cpad
    sx = (pads[2][0] + 1) if pads[2][0] == ext else cpad
    edt_work = edt_full[sz : sz + work.shape[0], sy : sy + work.shape[1], sx : sx + work.shape[2]]
    out = np.zeros_like(cropped_mask, dtype=np.float32)
    out[z_lo : z_hi + 1, y_lo : y_hi + 1, x_lo : x_hi + 1] = edt_work
    return out


def _locate_trachea_inlet_root(
    tree: nx.Graph,
    superior_z_sign: int = 0,
    has_semantic_trachea: bool = False,
) -> tuple[int, float]:
    """Unambiguously locate the Main Trachea inlet root node using Pure-Caliber T_wide + Semantic lock.

    Guarantees distal subsegmental or apical upper-lobe twigs (even if climbing higher in Z than a cut
    ex-vivo trachea or mislabeled by human Track-2 on excised animal lungs) can NEVER beat the Main Trachea:
      1. ``T_wide`` central-trunk subgraph built strictly from true lumen radius around ``thickest_node``.
      2. Each candidate portal's ``own_r`` is measured strictly on its own external chain (never polluted by
         its parent main bronchus inside ``T_wide``), disqualifying thin ``< 0.40 * r_max`` side twigs.
      3. Balances ``free_trunk`` topology (0 downstream lung lobes), ``own_r`` lumen caliber, end-of-trunk
         ``T_wide`` degree-1 priority, validated semantic ``trachea``, and cranial ``Z`` coordinate.
    """
    all_r = np.array([tree.nodes[n]["radius"] for n in tree.nodes], dtype=float)
    max_r = float(np.max(all_r))
    sem_trachea_nodes = [
        n for n in tree.nodes
        if tree.nodes[n].get("sem", 0) == ATM26_TRACHEA_CLASS and tree.nodes[n]["radius"] >= 0.58 * max_r
    ]
    if has_semantic_trachea and len(sem_trachea_nodes) >= 8:
        thickest_node = max(sem_trachea_nodes, key=lambda n: tree.nodes[n]["radius"])
    else:
        thickest_node = max(tree.nodes, key=lambda n: tree.nodes[n]["radius"])
    total_tree_len = max(1.0, sum(float(d["length"]) for _, _, d in tree.edges(data=True)))

    z_all = np.array([tree.nodes[n]["zyxi"][0] for n in tree.nodes], dtype=float)
    z_min, z_max = float(z_all.min()), float(z_all.max())
    z_span = max(1.0, z_max - z_min)

    wide_set: set[int] = set()
    for frac in (0.56, 0.48, 0.40):
        cand_nodes = [
            n for n in tree.nodes
            if tree.nodes[n]["radius"] >= max(1.65, frac * max_r)
        ]
        if thickest_node not in cand_nodes:
            cand_nodes.append(thickest_node)
        w_sub = tree.subgraph(cand_nodes)
        for comp in nx.connected_components(w_sub):
            if thickest_node in comp:
                wide_set = set(comp)
                break
        if len(wide_set) >= 6:
            break

    wide_graph = tree.subgraph(wide_set)

    portals: list[tuple[int, int | None]] = []
    for w in wide_graph.nodes:
        ext_nbs = [nb for nb in tree.neighbors(w) if nb not in wide_set]
        for enb in ext_nbs:
            portals.append((w, enb))
        if wide_graph.degree(w) <= 1:
            if not ext_nbs:
                portals.append((w, None))
            else:
                # If w is a terminal end of wide_graph with only small (<35 mm, <=5 leaves) cap stubs outside
                # wide_set, ALSO evaluate (w, None) so w gets wide_graph's true tracheal caliber!
                q_cap = deque(ext_nbs)
                seen_cap = set(wide_set) | set(ext_nbs)
                cap_len = sum(float(tree[w][nb]["length"]) for nb in ext_nbs)
                cap_leaves = 0
                while q_cap:
                    uc = q_cap.popleft()
                    un_c = [vc for vc in tree.neighbors(uc) if vc not in seen_cap]
                    if not un_c:
                        cap_leaves += 1
                    for vc in un_c:
                        seen_cap.add(vc)
                        cap_len += float(tree[uc][vc]["length"])
                        q_cap.append(vc)
                if cap_len <= 35.0 and cap_leaves <= 5:
                    portals.append((w, None))
    if not portals:
        portals = [(thickest_node, None)]

    def _portal_subtree_stats(w: int, first_nb: int | None) -> tuple[float, float, int, list[int]]:
        """Return (total_ext_len, off_axis_len, ext_leaves, axial_chain) for portal ``(w, first_nb)``."""
        if first_nb is None:
            return 0.0, 0.0, 1, [w]
        d0 = float(tree[w][first_nb]["length"])
        ext_len = d0
        ext_leaves = 0
        best_leaf = first_nb
        best_leaf_dist = d0
        furthest_any = first_nb
        furthest_any_dist = d0
        parent_map = {w: -1, first_nb: w}
        q = deque([(first_nb, d0)])
        seen = set(wide_set) | {first_nb}
        min_axial_r = max(1.45, 0.38 * max_r)
        while q:
            u, dist_u = q.popleft()
            unseen_nbrs = [v for v in tree.neighbors(u) if v not in seen]
            if not unseen_nbrs:
                ext_leaves += 1
            if dist_u > furthest_any_dist:
                furthest_any = u
                furthest_any_dist = dist_u
            if dist_u > best_leaf_dist and tree.nodes[u]["radius"] >= min_axial_r:
                best_leaf = u
                best_leaf_dist = dist_u
            for v in unseen_nbrs:
                seen.add(v)
                parent_map[v] = u
                el = float(tree[u][v]["length"])
                ext_len += el
                q.append((v, dist_u + el))
        if ext_leaves <= 6 and furthest_any_dist > best_leaf_dist:
            best_leaf = furthest_any
            best_leaf_dist = furthest_any_dist
        chain = [best_leaf]
        cur = best_leaf
        while parent_map.get(cur, -1) != -1:
            cur = parent_map[cur]
            chain.append(cur)
        chain.reverse()
        off_axis_len = max(0.0, ext_len - best_leaf_dist)
        return ext_len, off_axis_len, max(1, ext_leaves), chain

    def _portal_caliber_and_sem(w: int, first_nb: int | None, ext_chain: list[int]) -> tuple[float, float]:
        """Measure portal's OWN lumen caliber (unpolluted by parent wide_graph!) and semantic fraction."""
        if first_nb is not None and len(ext_chain) >= 2:
            ext_r = [float(tree.nodes[n]["radius"]) for n in ext_chain[1:]]
            own_r = float(np.percentile(ext_r, 75))
            sem_hits = [1.0 if tree.nodes[n].get("sem", 0) == ATM26_TRACHEA_CLASS else 0.0 for n in ext_chain[1:]]
            return own_r, float(np.mean(sem_hits))
        # Pure degree-1 terminal end of wide_graph itself: measure local 22 mm terminal trunk segment
        vals = [float(tree.nodes[w]["radius"])]
        sem_hits = [1.0 if tree.nodes[w].get("sem", 0) == ATM26_TRACHEA_CLASS else 0.0]
        q = deque([(w, 0.0)])
        seen = {w}
        while q:
            u, d_u = q.popleft()
            for v in wide_graph.neighbors(u):
                if v not in seen:
                    nd = d_u + float(wide_graph[u][v]["length"])
                    if nd <= 22.0:
                        seen.add(v)
                        vals.append(float(tree.nodes[v]["radius"]))
                        sem_hits.append(1.0 if tree.nodes[v].get("sem", 0) == ATM26_TRACHEA_CLASS else 0.0)
                        q.append((v, nd))
        return float(np.percentile(vals, 75)), float(np.mean(sem_hits))

    def _wide_stem_length_mm(w: int, ext_chain: list[int]) -> float:
        """Unbranched axial stem length from portal tip inward before hitting a wide_graph bifurcation."""
        ext_stem = 0.0
        if len(ext_chain) >= 2:
            for a, b in zip(ext_chain[:-1], ext_chain[1:]):
                ext_stem += float(tree[a][b]["length"])
        if wide_graph.degree(w) >= 3:
            return ext_stem
        w_stem = 0.0
        cur_w = w
        prev_w = -1
        for _ in range(250):
            nbs_w = [nw for nw in wide_graph.neighbors(cur_w) if nw != prev_w]
            if len(nbs_w) != 1:
                break
            nxt_w = nbs_w[0]
            w_stem += float(wide_graph[cur_w][nxt_w]["length"])
            if wide_graph.degree(nxt_w) >= 3:
                break
            prev_w, cur_w = cur_w, nxt_w
        return ext_stem + w_stem

    best_chain = [portals[0][0]]
    best_trunk_r, _ = _portal_caliber_and_sem(portals[0][0], portals[0][1], best_chain)
    best_score = -1e12

    free_end_cap_mm = 65.0
    leaf_cap = 6
    min_trachea_own_r = max(1.75, 0.40 * max_r)

    for pass_strict in (True, False):
        for w, first_nb in portals:
            total_ext_l, off_axis_len, n_leaves, ext_chain = _portal_subtree_stats(w, first_nb)
            w_deg = int(wide_graph.degree(w))
            if first_nb is not None and w_deg >= 2 and total_ext_l < 16.0:
                continue
            stem_len = _wide_stem_length_mm(w, ext_chain)
            if pass_strict and stem_len < 10.0:
                continue
            own_r, sem_frac = _portal_caliber_and_sem(w, first_nb, ext_chain)
            # Strictly reject thin (< 0.40 * max_r) side/apical bronchiole twigs on the primary pass!
            if pass_strict and first_nb is not None and own_r < min_trachea_own_r:
                continue
            if pass_strict and first_nb is not None and w_deg >= 2 and own_r < max(1.85, 0.44 * max_r) and total_ext_l < 24.0:
                continue

            is_free_trunk = (off_axis_len <= free_end_cap_mm) and (n_leaves <= leaf_cap)
            free_bonus = 950.0 if is_free_trunk else (-1.6 * off_axis_len - 180.0 * n_leaves)
            end_of_wide_bonus = 380.0 if w_deg <= 1 else 0.0
            stem_bonus = 9.0 * min(45.0, stem_len)
            caliber_ratio = min(1.0, own_r / max(2.2, 0.76 * max_r))
            caliber_bonus = 1100.0 * (caliber_ratio ** 1.35)
            sem_bonus = (420.0 * sem_frac * caliber_ratio) if (has_semantic_trachea and is_free_trunk) else 0.0

            z_val = float(tree.nodes[ext_chain[-1]]["zyxi"][0])
            if superior_z_sign > 0:
                z_frac = (z_val - z_min) / z_span
                z_bonus = 650.0 * z_frac
            elif superior_z_sign < 0:
                z_frac = (z_max - z_val) / z_span
                z_bonus = 650.0 * z_frac
            else:
                z_bonus = 0.0

            score = free_bonus + end_of_wide_bonus + stem_bonus + caliber_bonus + sem_bonus + z_bonus
            if score > best_score:
                best_score = score
                best_chain = ext_chain
                best_trunk_r = own_r
        if best_score > -1e11:
            break

    proximal_tip = best_chain[-1]
    all_pos = np.array([tree.nodes[n]["pos"] for n in tree.nodes], dtype=float)
    centroid_pos = np.mean(all_pos, axis=0)
    deep_anchor_node = min(tree.nodes, key=lambda n: float(np.linalg.norm(tree.nodes[n]["pos"] - centroid_pos)))
    path_to_core = nx.shortest_path(tree, proximal_tip, deep_anchor_node)
    r_peak_prox = max(
        float(best_trunk_r),
        max(float(tree.nodes[n]["radius"]) for n in path_to_core[: min(len(path_to_core), 42)]),
    )
    root_node = proximal_tip
    walked_mm = 0.0
    for idx, node in enumerate(path_to_core[:-1]):
        r_cur = float(tree.nodes[node]["radius"])
        if r_cur >= 0.72 * r_peak_prox:
            root_node = node
            break
        if walked_mm >= 14.0 and r_cur >= max(2.6, 0.58 * r_peak_prox):
            root_node = node
            break
        if walked_mm >= 26.0:
            root_node = node
            break
        walked_mm += float(tree[node][path_to_core[idx + 1]]["length"])

    # Delete ALL upstream cap/side stubs attached to root_node except the unique downstream interior_next
    interior_next = path_to_core[path_to_core.index(root_node) + 1] if root_node != deep_anchor_node else -1
    to_trim = set()
    for nb in list(tree.neighbors(root_node)):
        if nb == interior_next:
            continue
        q = deque([nb])
        comp = {nb}
        sub_l = float(tree[root_node][nb]["length"])
        while q:
            u = q.popleft()
            for v in tree.neighbors(u):
                if v != root_node and v not in comp:
                    comp.add(v)
                    sub_l += float(tree[u][v]["length"])
                    q.append(v)
        if sub_l <= max(65.0, 0.12 * total_tree_len):
            to_trim.update(comp)
    if to_trim:
        tree.remove_nodes_from(to_trim)

    return root_node, max(best_trunk_r, max_r * 0.85)


def _fit_huber_trachea_lumen_axis(
    lumen_mask_zyx: np.ndarray,
    pitch_mm: float,
    direction_xyz: np.ndarray,
    trachea_pts: np.ndarray,
    trachea_r_raw: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the exact 3D Main Trachea axis via Huber IRLS over volumetric axial lumen slab centroids.

    Eliminates discrete 1-voxel medial-skeleton drift on oval/D-shaped tracheas or near a porcine
    ``bronchus trachealis`` takeoff, achieving sub-degree (<0.5 deg) coaxial registration.
    """
    root_pos_raw = trachea_pts[0].copy()
    carina_pos = trachea_pts[-1].copy()
    if len(trachea_pts) >= 3:
        cum_d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(trachea_pts, axis=0), axis=1))]
        L_tot = float(cum_d[-1])
        s_up = L_tot - cum_d
        th_sel = (cum_d <= max(16.0, min(28.0, L_tot * 0.85))) & (s_up >= min(3.5, L_tot * 0.10))
        prox_pts = trachea_pts[th_sel] if int(np.count_nonzero(th_sel)) >= 3 else trachea_pts
        c_init = np.mean(prox_pts, axis=0)
        _, _, vt_t = np.linalg.svd(prox_pts - c_init, full_matrices=False)
        u_init = vt_t[0]
        if np.dot(u_init, prox_pts[-1] - prox_pts[0]) < 0.0:
            u_init = -u_init
    else:
        prox_pts = trachea_pts
        c_init = 0.5 * (root_pos_raw + carina_pos)
        u_init = carina_pos - root_pos_raw

    n_init = float(np.linalg.norm(u_init))
    if n_init < 1e-6:
        return c_init, u_init
    u_init = u_init / n_init

    if len(prox_pts) < 3 or pitch_mm <= 0.0:
        return c_init, u_init

    try:
        # Map straight thoracic skeleton ROI back to voxel box in lumen_mask_zyx
        pad_r_mm = max(4.5, 1.45 * float(trachea_r_raw) + 3.0)
        vox_pts_xyz = ((direction_xyz.T @ prox_pts.T).T) / float(pitch_mm)
        pad_vox = int(math.ceil(pad_r_mm / float(pitch_mm))) + 2
        nz, ny, nx = lumen_mask_zyx.shape
        x0 = max(0, int(math.floor(float(vox_pts_xyz[:, 0].min()))) - pad_vox)
        x1 = min(nx, int(math.ceil(float(vox_pts_xyz[:, 0].max()))) + pad_vox + 1)
        y0 = max(0, int(math.floor(float(vox_pts_xyz[:, 1].min()))) - pad_vox)
        y1 = min(ny, int(math.ceil(float(vox_pts_xyz[:, 1].max()))) + pad_vox + 1)
        z0 = max(0, int(math.floor(float(vox_pts_xyz[:, 2].min()))) - pad_vox)
        z1 = min(nz, int(math.ceil(float(vox_pts_xyz[:, 2].max()))) + pad_vox + 1)

        vz, vy, vx = np.nonzero(lumen_mask_zyx[z0:z1, y0:y1, x0:x1])
        if len(vz) < 60:
            return c_init, u_init

        vox_local_xyz = np.column_stack([vx + x0, vy + y0, vz + z0]).astype(float) * float(pitch_mm)
        v_phys = (direction_xyz @ vox_local_xyz.T).T

        # Restrict strictly within cylindrical radius around straight thoracic skeleton (excludes side bronchi)
        dense_tr = _densify_polyline(prox_pts, 1.0)
        d_to_tr, _ = cKDTree(dense_tr).query(v_phys, k=1)
        in_trachea = d_to_tr <= max(3.2, 1.35 * float(trachea_r_raw))
        v_tr = v_phys[in_trachea]
        if len(v_tr) < 50:
            return c_init, u_init

        t_proj = (v_tr - c_init) @ u_init
        t_lo = float(t_proj.min()) + 1.8
        t_hi = float(t_proj.max()) - 1.8
        if t_hi - t_lo < 10.0:
            return c_init, u_init

        slab_step = 2.2
        n_slabs = max(5, int(math.floor((t_hi - t_lo) / slab_step)))
        edges = np.linspace(t_lo, t_hi, n_slabs + 1)
        bin_ids = np.digitize(t_proj, edges) - 1
        centroids = []
        for b in range(n_slabs):
            pts_b = v_tr[bin_ids == b]
            if len(pts_b) >= 8:
                centroids.append(np.mean(pts_b, axis=0))
        if len(centroids) < 5:
            return c_init, u_init

        g_arr = np.asarray(centroids, dtype=float)
        weights = np.ones(len(g_arr), dtype=float)
        delta_mm = 1.15
        g_bar = c_init
        u_fit = u_init
        for _ in range(5):
            w_sum = max(float(np.sum(weights)), 1e-8)
            g_bar = np.sum(g_arr * weights[:, None], axis=0) / w_sum
            centered = (g_arr - g_bar) * np.sqrt(weights)[:, None]
            _, _, vt_w = np.linalg.svd(centered, full_matrices=False)
            u_cand = vt_w[0]
            if np.dot(u_cand, carina_pos - root_pos_raw) < 0.0:
                u_cand = -u_cand
            u_fit = u_cand / max(float(np.linalg.norm(u_cand)), 1e-9)
            rel = g_arr - g_bar
            perp = rel - (rel @ u_fit)[:, None] * u_fit[None, :]
            res = np.linalg.norm(perp, axis=1)
            weights = np.where(res <= delta_mm, 1.0, delta_mm / np.maximum(res, 1e-6))

        if float(np.dot(u_fit, u_init)) >= 0.94:
            return g_bar, u_fit
    except Exception:
        pass
    return c_init, u_init


def extract_and_align_centerline_tree(
    lumen_mask_zyx: np.ndarray,
    pitch_mm: float,
    direction_xyz: np.ndarray,
    *,
    semantic_mask_zyx: np.ndarray | None = None,
    is_canonical_lps: bool = True,
    is_ex_vivo: bool = False,
    min_branch_length_mm: float = 4.5,
    min_lumen_radius_mm: float = 0.55,
    scale_factor: float = 1.0,
    superior_z_sign: int = 0,
    anterior_vec_xyz: np.ndarray | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict:
    """Extract a complete cycle-free bronchial centerline tree and align coaxially to ``model_mm``."""
    _notify(progress_cb, 56, "正在计算无偏三维管腔半径场与全树中心线拓扑…")
    mz, my, mx = np.nonzero(lumen_mask_zyx)
    if len(mz) < 25:
        raise RuntimeError("分割出的气道体素过少，无法提取中心线骨架。")
    cpad = 2
    cz0, cz1 = max(0, int(mz.min()) - cpad), min(lumen_mask_zyx.shape[0], int(mz.max()) + cpad + 1)
    cy0, cy1 = max(0, int(my.min()) - cpad), min(lumen_mask_zyx.shape[1], int(my.max()) + cpad + 1)
    cx0, cx1 = max(0, int(mx.min()) - cpad), min(lumen_mask_zyx.shape[2], int(mx.max()) + cpad + 1)
    cropped_mask = lumen_mask_zyx[cz0:cz1, cy0:cy1, cx0:cx1]

    edt_mm = _unbiased_lumen_edt_mm(cropped_mask, cpad, pitch_mm)
    skel = skeletonize(cropped_mask)
    skel_local_zyx = np.argwhere(skel)
    if len(skel_local_zyx) < 25:
        raise RuntimeError("气道骨架点过少，无法提取有效的支气管中心线树。")
    skel_zyx = skel_local_zyx + np.array([cz0, cy0, cx0], dtype=int)

    pts_xyz_local = skel_zyx[:, ::-1].astype(float) * pitch_mm
    pts_phys = (direction_xyz @ pts_xyz_local.T).T
    radii = edt_mm[skel_local_zyx[:, 0], skel_local_zyx[:, 1], skel_local_zyx[:, 2]].astype(float)
    max_skel_r = float(np.max(radii))

    # Propagate semantic ATM'26 Track-2 labels (if available) to skeleton voxels within 3.5 voxels,
    # and sanitize domain-shift Track-2 trachea over-predictions on excised animal lungs!
    node_sem = np.zeros(len(skel_zyx), dtype=np.int32)
    has_sem_trachea = False
    if semantic_mask_zyx is not None and semantic_mask_zyx.shape == lumen_mask_zyx.shape:
        sem_crop = semantic_mask_zyx[cz0:cz1, cy0:cy1, cx0:cx1]
        if np.any(sem_crop > 0):
            dist_s, nearest_idx = ndimage.distance_transform_edt(sem_crop == 0, return_indices=True)
            lz, ly, lx = skel_local_zyx[:, 0], skel_local_zyx[:, 1], skel_local_zyx[:, 2]
            nz_i = nearest_idx[0, lz, ly, lx]
            ny_i = nearest_idx[1, lz, ly, lx]
            nx_i = nearest_idx[2, lz, ly, lx]
            near_lbl = sem_crop[nz_i, ny_i, nx_i].astype(np.int32)
            node_sem = np.where(dist_s[lz, ly, lx] <= 3.5, near_lbl, 0)
            tr_mask_s = node_sem == ATM26_TRACHEA_CLASS
            n_sem_tr = int(np.count_nonzero(tr_mask_s))
            if is_ex_vivo or n_sem_tr > int(0.30 * len(node_sem)):
                # Clear mislabeled 'trachea' tags on narrow distal bronchioles (< 0.62 * max_r)
                node_sem = np.where(tr_mask_s & (radii < 0.62 * max_skel_r), 0, node_sem)
                has_sem_trachea = False
            elif n_sem_tr >= 10:
                has_sem_trachea = float(np.median(radii[tr_mask_s])) >= 0.58 * max_skel_r

    # Build 26-connected skeleton graph; bridge tiny <= 2.4*pitch skeleton gaps if any
    kdt = cKDTree(pts_xyz_local)
    pairs = kdt.query_pairs(r=pitch_mm * 1.85)
    raw_g = nx.Graph()
    for idx in range(len(skel_zyx)):
        raw_g.add_node(
            idx,
            pos=pts_phys[idx],
            zyxi=skel_zyx[idx],
            radius=float(radii[idx]),
            sem=int(node_sem[idx]),
        )
    for u, v in pairs:
        length = float(np.linalg.norm(pts_phys[u] - pts_phys[v]))
        mean_r = 0.5 * (radii[u] + radii[v])
        cost = length / (mean_r * mean_r + 0.15)
        raw_g.add_edge(u, v, length=length, cost=cost)

    # Bridge <= 9.5 mm endotracheal-cuff / partial-volume pinches between skeleton subtrees!
    ccs = sorted(nx.connected_components(raw_g), key=len, reverse=True)
    if len(ccs) > 1:
        main_set = set(ccs[0])
        for comp in ccs[1:]:
            if len(comp) < 4:
                continue
            main_list = list(main_set)
            comp_list = list(comp)
            kdt_main = cKDTree(pts_phys[main_list])
            dists, idxs = kdt_main.query(pts_phys[comp_list], k=1)
            best_i = int(np.argmin(dists))
            gap_mm = float(dists[best_i])
            if gap_mm <= 9.5:
                u_b = comp_list[best_i]
                v_b = main_list[int(idxs[best_i])]
                mean_r = 0.5 * (radii[u_b] + radii[v_b])
                raw_g.add_edge(u_b, v_b, length=gap_mm, cost=gap_mm / (mean_r * mean_r + 0.15))
                main_set.update(comp)

    largest_cc = max(nx.connected_components(raw_g), key=len)
    sub_g = raw_g.subgraph(largest_cc).copy()
    tree = nx.minimum_spanning_tree(sub_g, weight="cost")

    # 1) Pre-prune medial-axis wall burrs (< 1.35 * parent_r) BEFORE portal search so Carina wall bumps
    #    never masquerade as degree-1 free trunk endpoints inside T_wide!
    _notify(progress_cb, 62, "正在清理中轴毛刺并定位主气管入口与双侧隆突…")
    _prune_skeleton_tree(
        tree,
        -1,
        min_branch_length_mm=min_branch_length_mm,
        min_lumen_radius_mm=min_lumen_radius_mm,
    )

    # 2) Unambiguously locate Main Trachea Inlet Root (Pure-Caliber T_wide + Stem-Length + Semantic lock!)
    root_node, trachea_r_raw = _locate_trachea_inlet_root(
        tree,
        superior_z_sign=superior_z_sign,
        has_semantic_trachea=has_sem_trachea,
    )

    # 3) Clean wall burrs on trachea & locate BOTH first genuine takeoff AND true bilateral Main Carina
    #    (properly handles porcine bronchus trachealis ~20 mm upstream of Main Carina!)
    root_node, main_carina_node = _clean_trachea_and_find_main_carina(tree, root_node)

    # 4) Automatic Laryngeal / Vocal-Cord Bend Trimming & Excess Cervical Neck Trimming:
    #    Fit the straight intrathoracic trachea axis upstream from the first bifurcation, and slice off
    #    any curved subglottic/laryngeal hook (>15.5 deg bend or vocal-cord stenosis) or >76 mm cervical excess,
    #    while NEVER chopping natural 20-34 mm flattened extrapulmonary porcine/ex-vivo tracheas!
    tr_path = nx.shortest_path(tree, root_node, main_carina_node)
    unbranched_prefix = [root_node]
    for n_step in tr_path[1:]:
        unbranched_prefix.append(n_step)
        if tree.degree(n_step) > 2 or n_step == main_carina_node:
            break

    if len(unbranched_prefix) >= 8 and tree.number_of_nodes() > 25:
        up_pts = np.array([tree.nodes[n]["pos"] for n in unbranched_prefix], dtype=float)
        up_rad = np.array([tree.nodes[n]["radius"] for n in unbranched_prefix], dtype=float)
        seg_d = np.linalg.norm(np.diff(up_pts, axis=0), axis=1)
        s_from_root = np.r_[0.0, np.cumsum(seg_d)]
        total_up_mm = float(s_from_root[-1])
        s_up = total_up_mm - s_from_root

        if total_up_mm >= 34.0:
            th_mask = (s_up >= 5.0) & (s_up <= max(20.0, min(52.0, 0.78 * total_up_mm)))
            if int(np.count_nonzero(th_mask)) < 4:
                th_mask = s_up <= max(18.0, 0.75 * total_up_mm)
            th_pts = up_pts[th_mask]
            th_center = np.mean(th_pts, axis=0)
            _, _, vt_th = np.linalg.svd(th_pts - th_center, full_matrices=False)
            u_th = vt_th[0]
            if np.dot(u_th, up_pts[-1] - up_pts[0]) < 0.0:
                u_th = -u_th
            u_th /= max(float(np.linalg.norm(u_th)), 1e-9)
            r_med = float(np.median(up_rad[th_mask]))

            cut_idx = 0
            cos_15deg = math.cos(math.radians(15.5))
            for idx_u in range(len(unbranched_prefix) - 4, -1, -1):
                su = float(s_up[idx_u])
                if su < 28.0:
                    continue
                j_dn = idx_u + 1
                while j_dn < len(unbranched_prefix) - 1 and (s_from_root[j_dn] - s_from_root[idx_u]) < 9.5:
                    j_dn += 1
                chord = up_pts[j_dn] - up_pts[idx_u]
                chord_len = float(np.linalg.norm(chord))
                cos_loc = float(np.dot(chord / max(chord_len, 1e-8), u_th)) if chord_len > 1.5 else 1.0
                rel = up_pts[idx_u] - th_center
                perp_err = float(np.linalg.norm(rel - np.dot(rel, u_th) * u_th))
                is_bent_larynx = su >= 30.0 and (
                    cos_loc < cos_15deg
                    or perp_err > max(3.0, 0.52 * r_med)
                    or float(up_rad[idx_u]) < 0.54 * r_med
                )
                is_excess_neck = su > 76.0
                if is_bent_larynx or is_excess_neck:
                    cut_idx = idx_u + 1
                    break

            if 0 < cut_idx <= len(unbranched_prefix) - 4:
                next_keep = unbranched_prefix[cut_idx]
                tree.remove_nodes_from(unbranched_prefix[:cut_idx])
                root_node = next_keep
                trachea_r_raw = max(r_med, trachea_r_raw * 0.88)
                root_node, main_carina_node = _clean_trachea_and_find_main_carina(tree, root_node)

    # Guarantee tree stays a single connected component containing root_node & main_carina_node
    comp_root = nx.node_connected_component(tree, root_node)
    if len(comp_root) < tree.number_of_nodes():
        tree.remove_nodes_from(set(tree.nodes) - comp_root)
    if main_carina_node not in tree:
        _, main_carina_node = _clean_trachea_and_find_main_carina(tree, root_node)

    raw_branches, _first_junc, _ = _decompose_directed_branches(tree, root_node)
    if len(raw_branches) < 2:
        raise RuntimeError("提取的支气管分叉不足 2 条，无法构建导航拓扑树。")

    # 5) Exact Coaxial Main Trachea Registration into BronchTwin model_mm (Huber IRLS 3D Lumen-Centroid Fit):
    #    +Y = Trimmed Straight Thoracic Trachea 3D Lumen Axis (<0.5 deg collinear with Robot Home shaft!)
    #    +X = Patient Right Lung (verified by Semantic RB vs LB + Canonical LPS)
    #    +Z = Patient Anterior (+X cross +Y, det(R) == +1)
    trachea_chain = nx.shortest_path(tree, root_node, main_carina_node)
    trachea_pts = np.array([tree.nodes[n]["pos"] for n in trachea_chain], dtype=float)
    root_pos_raw = trachea_pts[0].copy()
    carina_pos = trachea_pts[-1].copy()

    c_prox, u_y = _fit_huber_trachea_lumen_axis(
        lumen_mask_zyx=lumen_mask_zyx,
        pitch_mm=pitch_mm,
        direction_xyz=direction_xyz,
        trachea_pts=trachea_pts,
        trachea_r_raw=trachea_r_raw,
    )
    if np.linalg.norm(u_y) < 1e-6:
        u_y = np.mean([tree.nodes[n]["pos"] for n in tree.nodes], axis=0) - root_pos_raw
    u_y = u_y / max(float(np.linalg.norm(u_y)), 1e-9)

    # Project root_pos onto the exact Huber 3D lumen center-axis of the proximal thoracic trachea so the
    # physical tracheal lumen bore is centered coaxially on CANONICAL_TRACHEA_ROOT_MM!
    proj_root = c_prox + float(np.dot(root_pos_raw - c_prox, u_y)) * u_y
    if float(np.linalg.norm(proj_root - root_pos_raw)) <= max(5.0, 0.80 * trachea_r_raw):
        root_pos = proj_root
    else:
        root_pos = root_pos_raw

    # Coronal Left-Right vector from bilateral main bronchi + semantic RB/LB lock (only when BOTH sides have >=45 nodes!)
    lat = _compute_carina_lateral_vector(tree, main_carina_node, set(trachea_chain[:-1]), u_y)
    rb_pts = [tree.nodes[n]["pos"] for n in tree.nodes if int(tree.nodes[n].get("sem", 0)) in ATM26_RIGHT_CLASSES]
    lb_pts = [tree.nodes[n]["pos"] for n in tree.nodes if int(tree.nodes[n].get("sem", 0)) in ATM26_LEFT_CLASSES]

    if len(rb_pts) >= 45 and len(lb_pts) >= 45:
        sem_right = np.mean(rb_pts, axis=0) - np.mean(lb_pts, axis=0)
        sem_right = sem_right - float(np.dot(sem_right, u_y)) * u_y
        if float(np.linalg.norm(sem_right)) > 1e-5:
            sem_right /= float(np.linalg.norm(sem_right))
            lat_n = lat / max(float(np.linalg.norm(lat)), 1e-9)
            if np.dot(lat_n, sem_right) < 0.0:
                lat_n = -lat_n
            # Blend bifurcation plane with semantic Right-Lung vector for rock-solid coronal roll
            u_x = 0.65 * lat_n + 0.35 * sem_right
            u_x = u_x - float(np.dot(u_x, u_y)) * u_y
            u_x /= max(float(np.linalg.norm(u_x)), 1e-9)
            u_z = np.cross(u_x, u_y)
            u_z /= max(float(np.linalg.norm(u_z)), 1e-9)
        else:
            u_x = lat / max(float(np.linalg.norm(lat)), 1e-9)
            u_z = np.cross(u_x, u_y)
            u_z /= max(float(np.linalg.norm(u_z)), 1e-9)
    else:
        u_x = lat / max(float(np.linalg.norm(lat)), 1e-9)
        u_z = np.cross(u_x, u_y)
        u_z /= max(float(np.linalg.norm(u_z)), 1e-9)
        if is_canonical_lps and not is_ex_vivo:
            # In canonical SimpleITK LPS, Patient Right = [-1, 0, 0] and Patient Anterior = [0, -1, 0]
            right_lps = direction_xyz @ np.array([-1.0, 0.0, 0.0], dtype=float)
            ant_lps = anterior_vec_xyz if anterior_vec_xyz is not None else (direction_xyz @ np.array([0.0, -1.0, 0.0], dtype=float))
            if (np.dot(u_x, right_lps) + np.dot(u_z, ant_lps)) < 0.0:
                u_x = -u_x
                u_z = -u_z
        else:
            ant_ref = anterior_vec_xyz if anterior_vec_xyz is not None else (direction_xyz @ np.array([0.0, -1.0 if is_canonical_lps else 1.0, 0.0]))
            if np.dot(u_z, ant_ref) < 0.0:
                u_x = -u_x
                u_z = -u_z

    u_x = np.cross(u_y, u_z)
    u_x /= max(float(np.linalg.norm(u_x)), 1e-9)
    u_z = np.cross(u_x, u_y)
    u_z /= max(float(np.linalg.norm(u_z)), 1e-9)

    rot_phys_to_model = np.vstack([u_x, u_y, u_z])  # 3x3 proper SO(3) rotation, det == +1
    if np.linalg.det(rot_phys_to_model) < 0:
        rot_phys_to_model[0] *= -1.0

    scale = float(np.clip(scale_factor, 0.4, 2.5))

    def _to_model_mm(pts_p: np.ndarray) -> np.ndarray:
        return scale * (rot_phys_to_model @ (pts_p - root_pos).T).T + CANONICAL_TRACHEA_ROOT_MM

    node_coords_mm: dict[int, np.ndarray] = {}
    for n in tree.nodes:
        node_coords_mm[n] = np.round(_to_model_mm(tree.nodes[n]["pos"].reshape(1, 3))[0], 5)
    node_coords_mm[root_node] = CANONICAL_TRACHEA_ROOT_MM.copy()

    curves_mm: list[np.ndarray] = []
    branch_radii_mm: list[float] = []
    branch_point_radii_mm: list[np.ndarray] = []
    branch_sem_codes: list[str] = []
    for b_idx, node_chain in enumerate(raw_branches):
        raw_pts = _to_model_mm(np.array([tree.nodes[n]["pos"] for n in node_chain], dtype=float))
        raw_r = np.array([float(tree.nodes[n]["radius"]) * scale for n in node_chain], dtype=float)
        raw_pts[0] = node_coords_mm[node_chain[0]]
        raw_pts[-1] = node_coords_mm[node_chain[-1]]
        # Smoothly blend sub-mm skeleton jitter at the very start of the trachea onto the exact coaxial axis
        if b_idx == 0 and node_chain[0] == root_node and len(raw_pts) >= 3:
            dy_from_root = np.maximum(0.0, raw_pts[:, 1] - CANONICAL_TRACHEA_ROOT_MM[1])
            w_blend = np.clip(dy_from_root / 12.0, 0.0, 1.0)
            w_blend[-1] = 1.0
            raw_pts[:, 0] = CANONICAL_TRACHEA_ROOT_MM[0] + w_blend * (raw_pts[:, 0] - CANONICAL_TRACHEA_ROOT_MM[0])
            raw_pts[:, 2] = CANONICAL_TRACHEA_ROOT_MM[2] + w_blend * (raw_pts[:, 2] - CANONICAL_TRACHEA_ROOT_MM[2])
        smoothed = _smooth_and_resample_branch(raw_pts, spacing_mm=1.6)
        curves_mm.append(smoothed)
        branch_radii_mm.append(float(np.mean(raw_r)))
        if len(raw_r) >= 2:
            raw_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(raw_pts, axis=0), axis=1))]
            sm_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(smoothed, axis=0), axis=1))]
            if raw_arc[-1] > 1e-5 and sm_arc[-1] > 1e-5:
                interp_r = np.interp(sm_arc / sm_arc[-1], raw_arc / raw_arc[-1], raw_r)
            else:
                interp_r = np.full(len(smoothed), float(np.mean(raw_r)), dtype=float)
        else:
            interp_r = np.full(len(smoothed), float(raw_r[0]), dtype=float)
        branch_point_radii_mm.append(interp_r)

        sem_vals = [int(tree.nodes[n].get("sem", 0)) for n in node_chain if int(tree.nodes[n].get("sem", 0)) > 0]
        if sem_vals:
            dom_sem = int(np.bincount(sem_vals).argmax())
            branch_sem_codes.append(ATM26_T2_LABELS.get(dom_sem, ""))
        else:
            branch_sem_codes.append("")

    # Guarantee:
    #   (1) root_node has strictly minimum Y across ALL points (even when apical RB1/LB1 climb high), AND
    #   (2) only if CT cropped the trachea very short (< 32 mm above carina), extrude seamlessly along [0, +1, 0]!
    all_pts_stack = np.vstack(curves_mm)
    min_other_y = float(np.min(all_pts_stack[:, 1]))
    carina_y_raw = float(node_coords_mm[main_carina_node][1])
    trachea_span_y = carina_y_raw - CANONICAL_TRACHEA_ROOT_MM[1]

    ext_for_apex = max(0.0, (CANONICAL_TRACHEA_ROOT_MM[1] + 5.0) - min_other_y)
    ext_for_short_trachea = max(0.0, 38.0 - trachea_span_y) if trachea_span_y < 32.0 else 0.0
    inlet_extension_mm = float(max(ext_for_apex, ext_for_short_trachea))

    if inlet_extension_mm > 0.5:
        shift = np.array([0.0, inlet_extension_mm, 0.0], dtype=float)
        curves_mm = [c + shift for c in curves_mm]
        ext_steps = max(3, int(math.ceil(inlet_extension_mm / 1.8)) + 1)
        collar = np.column_stack([
            np.linspace(CANONICAL_TRACHEA_ROOT_MM[0], curves_mm[0][0, 0], ext_steps),
            np.linspace(CANONICAL_TRACHEA_ROOT_MM[1], curves_mm[0][0, 1], ext_steps),
            np.linspace(CANONICAL_TRACHEA_ROOT_MM[2], curves_mm[0][0, 2], ext_steps),
        ])
        collar[0] = CANONICAL_TRACHEA_ROOT_MM
        collar[-1] = curves_mm[0][0]
        collar_r = np.full(len(collar), float(trachea_r_raw) * scale, dtype=float)
        if tree.degree(root_node) == 1:
            curves_mm[0] = np.vstack([collar[:-1], curves_mm[0]])
            branch_point_radii_mm[0] = np.r_[collar_r[:-1], branch_point_radii_mm[0]]
        else:
            curves_mm.insert(0, collar)
            branch_radii_mm.insert(0, float(trachea_r_raw) * scale)
            branch_point_radii_mm.insert(0, collar_r)
            branch_sem_codes.insert(0, "trachea")
        for k in node_coords_mm:
            node_coords_mm[k] = node_coords_mm[k] + shift

    curves_mm = [np.round(c, 5) for c in curves_mm]
    from export_terminal_branch_trajectories import build_endpoint_tree
    _adj, verified_root, terminals, _parent = build_endpoint_tree(curves_mm)

    carina_mm = node_coords_mm[main_carina_node].tolist()
    return {
        "curves_mm": curves_mm,
        "branch_radii_mm": branch_radii_mm,
        "branch_point_radii_mm": branch_point_radii_mm,
        "branch_sem_codes": branch_sem_codes,
        "root_mm": np.asarray(verified_root, dtype=float),
        "carina_mm": np.asarray(carina_mm, dtype=float),
        "terminals_mm": [np.asarray(t, dtype=float) for t in terminals],
        "rot_phys_to_model": rot_phys_to_model,
        "root_phys_mm": root_pos,
        "scale_factor": scale,
        "inlet_extension_mm": inlet_extension_mm,
        "trachea_radius_mm": float(trachea_r_raw) * scale,
    }


def _prune_skeleton_tree(
    tree: nx.Graph,
    root_node: int,
    *,
    min_branch_length_mm: float,
    min_lumen_radius_mm: float,
) -> None:
    """Scale-invariant medial-axis burr pruning: removes wall bumps while keeping thin distal bronchi."""
    changed = True
    while changed:
        changed = False
        leaves = [n for n in list(tree.nodes) if tree.degree(n) == 1 and n != root_node]
        for leaf in leaves:
            if leaf not in tree or tree.number_of_nodes() <= 8:
                continue
            chain = [leaf]
            cur = leaf
            length = 0.0
            while True:
                nbrs = [nb for nb in tree.neighbors(cur) if (len(chain) < 2 or nb != chain[-2])]
                if not nbrs:
                    break
                nxt = nbrs[0]
                length += float(tree[cur][nxt]["length"])
                chain.append(nxt)
                if tree.degree(nxt) != 2 or nxt == root_node:
                    break
                cur = nxt
            junc = chain[-1]
            junc_r = float(tree.nodes[junc]["radius"])
            mean_r = float(np.mean([tree.nodes[n]["radius"] for n in chain[:-1]]))
            # A skeleton spur inside a wide parent tube has length <= ~1.35 * parent_radius;
            # a real subsegmental bronchus extending out of a narrow parent has length >> 1.35 * junc_r!
            is_wall_burr = length < (1.35 * junc_r + 1.0)
            is_too_short = length < min_branch_length_mm
            is_micro_noise = mean_r < min_lumen_radius_mm
            if is_wall_burr or is_too_short or is_micro_noise:
                for rm_node in chain[:-1]:
                    if rm_node != root_node and rm_node in tree:
                        tree.remove_node(rm_node)
                changed = True


def _clean_trachea_and_find_main_carina(tree: nx.Graph, root_node: int) -> tuple[int, int]:
    """Remove tiny surface burrs along the trachea and locate the TRUE Bilateral Main Carina.

    Handles both human anatomy (Main Trachea -> RMB + LMB) and preclinical porcine anatomy
    (where a smaller ``bronchus trachealis`` exits ~20 mm upstream of the larger RMB/LMB Carina).
    """
    def _subtree_length(start: int, blocked: int) -> float:
        total = float(tree[blocked][start]["length"]) if tree.has_edge(blocked, start) else 0.0
        q = deque([start])
        seen = {blocked, start}
        while q:
            u = q.popleft()
            for v in tree.neighbors(u):
                if v not in seen:
                    seen.add(v)
                    total += float(tree[u][v]["length"])
                    q.append(v)
        return total

    max_r = float(np.max([tree.nodes[n]["radius"] for n in tree.nodes]))
    cur = root_node
    prev = -1
    main_carina = root_node
    best_bilateral_carina: int | None = None
    best_second_branch_len = -1.0
    walked_mm = 0.0
    cap_trimmed_once = False

    for _ in range(350):
        nbrs = [n for n in tree.neighbors(cur) if n != prev]
        if not nbrs:
            if best_bilateral_carina is None:
                main_carina = cur
            break
        if len(nbrs) == 1:
            walked_mm += float(tree[cur][nbrs[0]]["length"])
            prev, cur = cur, nbrs[0]
            if best_bilateral_carina is None:
                main_carina = cur
            continue

        scored = sorted([(_subtree_length(nb, cur), nb) for nb in nbrs], reverse=True)
        cur_r = float(tree.nodes[cur]["radius"])
        is_mouth_zone = walked_mm < max(16.0, 2.2 * max_r)
        burr_limit = max(28.0 if is_mouth_zone else 8.5, (3.4 if is_mouth_zone else 1.45) * cur_r)

        # Estimate local forward tracheal vector along dominant trunk to detect backward-pointing cut-cap crowns
        dom_nb = scored[0][1]
        cur_pos = tree.nodes[cur]["pos"]
        fwd_pts = []
        q_f = deque([(dom_nb, float(tree[cur][dom_nb]["length"]))])
        seen_f = {cur, dom_nb}
        while q_f:
            uf, df = q_f.popleft()
            if 4.0 <= df <= 24.0:
                fwd_pts.append(tree.nodes[uf]["pos"])
            if df <= 24.0:
                for vf in tree.neighbors(uf):
                    if vf not in seen_f:
                        seen_f.add(vf)
                        q_f.append((vf, df + float(tree[uf][vf]["length"])))
        fwd_vec = (np.mean(fwd_pts, axis=0) - cur_pos) if fwd_pts else (tree.nodes[dom_nb]["pos"] - cur_pos)
        fwd_norm = float(np.linalg.norm(fwd_vec))
        fwd_vec = fwd_vec / max(fwd_norm, 1e-9)

        kept = []
        pruned_cap_crown = False
        for sub_len, nb in scored:
            if len(scored) >= 2 and nb != dom_nb:
                q = deque([nb])
                to_rm = {nb}
                while q:
                    u = q.popleft()
                    for v in tree.neighbors(u):
                        if v != cur and v not in to_rm:
                            to_rm.add(v)
                            q.append(v)
                sub_leaves = sum(
                    1 for x in to_rm
                    if sum(1 for vn in tree.neighbors(x) if vn != cur and vn in to_rm) == 0
                )
                is_single_diverticulum = (sub_leaves <= 1) and (cur_r >= 0.58 * max_r) and (sub_len < max(24.0, 2.8 * cur_r))
                sub_mean = np.mean([tree.nodes[x]["pos"] for x in to_rm], axis=0)
                goes_upstream = is_mouth_zone and float(np.dot(sub_mean - cur_pos, fwd_vec)) < 2.0
                if sub_len < burr_limit or is_single_diverticulum or (goes_upstream and sub_len < 55.0):
                    tree.remove_nodes_from(to_rm)
                    if (not cap_trimmed_once) and walked_mm <= 8.5 and goes_upstream and sub_len >= 6.0:
                        pruned_cap_crown = True
                    continue
            kept.append((sub_len, nb))

        # Only trim an off-axis cap spoke AT MOST ONCE within 8.5 mm of the raw cut mouth (NEVER resetting walked_mm!)
        if pruned_cap_crown and len(kept) == 1 and tree.number_of_nodes() > 30:
            q_up = deque([prev]) if prev != -1 and prev in tree else deque()
            rm_up = set(q_up)
            while q_up:
                u = q_up.popleft()
                for v in tree.neighbors(u):
                    if v != cur and v not in rm_up:
                        rm_up.add(v)
                        q_up.append(v)
            if rm_up and len(rm_up) < 15 and len(rm_up) < tree.number_of_nodes() - 25:
                tree.remove_nodes_from(rm_up)
                root_node = cur
                main_carina = cur
                cap_trimmed_once = True
                prev = -1

        if len(kept) >= 2:
            second_len = float(kept[1][0])
            first_len = float(kept[0][0])
            # Major bilateral RMB/LMB Carina: both subtrees are massive (>= 32% of dominant side & >= 95 mm)
            if second_len >= 95.0 and second_len >= 0.34 * first_len:
                main_carina = cur
                break
            # Candidate bifurcation (e.g. porcine bronchus trachealis OR modest-size LMB): remember it,
            # and peek up to 35 mm further along the wide main trunk in case the true Main Carina is just ahead!
            if second_len >= 32.0 and second_len >= 0.14 * first_len:
                if second_len > best_second_branch_len:
                    best_second_branch_len = second_len
                    best_bilateral_carina = cur
                    main_carina = cur
                # Stop peeking once trunk narrows below central-trachea caliber (< 0.52 * max_r)
                if cur_r < 0.52 * max_r or walked_mm >= 135.0:
                    break

        if best_bilateral_carina is not None and (cur_r < 0.50 * max_r or walked_mm >= 140.0):
            break

        walked_mm += float(tree[cur][kept[0][1]]["length"])
        prev, cur = cur, kept[0][1]
        if best_bilateral_carina is None:
            main_carina = cur

    if best_bilateral_carina is not None and best_second_branch_len > 0:
        # If main_carina wasn't overridden by a stronger >=0.34 bilateral split, use the strongest split found
        if main_carina == cur and best_bilateral_carina != cur:
            main_carina = best_bilateral_carina

    return root_node, main_carina


def _compute_carina_lateral_vector(
    tree: nx.Graph,
    carina_node: int,
    upstream_nodes: set[int],
    u_y: np.ndarray,
) -> np.ndarray:
    """Compute Left-Right coronal bifurcation vector perpendicular to ``u_y`` at ``carina_node``."""
    carina_pos = tree.nodes[carina_node]["pos"]
    child_centroids = []
    for nb in tree.neighbors(carina_node):
        if nb in upstream_nodes:
            continue
        pts = []
        total_l = 0.0
        q = deque([(nb, float(tree[carina_node][nb]["length"]))])
        seen = set(upstream_nodes) | {carina_node, nb}
        while q:
            u, d_u = q.popleft()
            if 6.0 <= d_u <= 48.0:
                pts.append(tree.nodes[u]["pos"])
            for v in tree.neighbors(u):
                if v not in seen:
                    seen.add(v)
                    el = float(tree[u][v]["length"])
                    total_l += el
                    q.append((v, d_u + el))
        if pts:
            child_centroids.append((total_l, np.mean(pts, axis=0) - carina_pos))

    centered = np.array([tree.nodes[n]["pos"] for n in tree.nodes], dtype=float) - carina_pos
    proj = centered - np.outer(centered @ u_y, u_y)
    _, s_pca, vt = np.linalg.svd(proj, full_matrices=False)
    pca_lat = vt[0] - np.dot(vt[0], u_y) * u_y
    pca_n = float(np.linalg.norm(pca_lat))
    if pca_n > 1e-6:
        pca_lat = pca_lat / pca_n

    child_centroids.sort(key=lambda item: item[0], reverse=True)
    if len(child_centroids) >= 2:
        car_lat = child_centroids[0][1] - child_centroids[1][1]
        car_lat = car_lat - np.dot(car_lat, u_y) * u_y
        car_n = float(np.linalg.norm(car_lat))
        if car_n > 1e-6:
            car_lat = car_lat / car_n
            if np.dot(pca_lat, car_lat) < 0.0:
                pca_lat = -pca_lat
            if len(s_pca) >= 2 and float(s_pca[0]) > 1.35 * float(s_pca[1]):
                lat = 0.45 * car_lat + 0.55 * pca_lat
            else:
                lat = 0.75 * car_lat + 0.25 * pca_lat
        else:
            lat = pca_lat
    else:
        lat = pca_lat
    lat = lat - np.dot(lat, u_y) * u_y
    if np.linalg.norm(lat) < 1e-6:
        lat = np.array([1.0, 0.0, 0.0]) - u_y[0] * u_y
    return lat


def _decompose_directed_branches(
    tree: nx.Graph,
    root_node: int,
) -> tuple[list[list[int]], int, list[list[int]]]:
    """Split tree at degree != 2 junctions into root-to-leaf directed node chains."""
    branches: list[list[int]] = []
    carina_node = root_node
    carina_children: list[list[int]] = []

    queue = deque()
    for nb in tree.neighbors(root_node):
        queue.append((root_node, nb))

    first_trunk = True
    while queue:
        start, second = queue.popleft()
        chain = [start, second]
        prev, cur = start, second
        while tree.degree(cur) == 2:
            nxt = next(n for n in tree.neighbors(cur) if n != prev)
            chain.append(nxt)
            prev, cur = cur, nxt
        branches.append(chain)
        children_chains = []
        for nb in tree.neighbors(cur):
            if nb != prev:
                queue.append((cur, nb))
        if first_trunk:
            carina_node = cur
            first_trunk = False

    # Collect immediate child branches starting at carina_node
    carina_children = [b for b in branches if b[0] == carina_node]
    return branches, carina_node, carina_children


def _smooth_and_resample_branch(points: np.ndarray, spacing_mm: float = 1.8) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    # Deduplicate consecutive identical points
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-4:
            keep.append(i)
    pts = pts[keep]
    if len(pts) <= 2:
        p0, p1 = pts[0], pts[-1]
        if np.linalg.norm(p1 - p0) < 1e-4:
            p1 = p0 + np.array([0.0, 0.5, 0.0])
        n = max(2, int(math.ceil(np.linalg.norm(p1 - p0) / spacing_mm)) + 1)
        out = np.linspace(p0, p1, n)
        out[0], out[-1] = pts[0], pts[-1]
        return out

    seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total_len = float(np.sum(seg_len))
    n_out = max(3, int(math.ceil(total_len / spacing_mm)) + 1)
    if len(pts) >= 5 and total_len >= 6.0:
        try:
            k_deg = min(3, len(pts) - 1)
            tck, _ = splprep(pts.T, s=len(pts) * 0.18, k=k_deg)
            u_new = np.linspace(0.0, 1.0, n_out)
            sm = np.column_stack(splev(u_new, tck))
            sm[0] = pts[0]
            sm[-1] = pts[-1]
            return sm
        except Exception:
            pass
    arc = np.r_[0.0, np.cumsum(seg_len)]
    s_new = np.linspace(0.0, total_len, n_out)
    sm = np.column_stack([np.interp(s_new, arc, pts[:, ax]) for ax in range(3)])
    # Gentle interior Laplacian smoothing
    for _ in range(2):
        if len(sm) > 3:
            sm[1:-1] = 0.25 * sm[:-2] + 0.50 * sm[1:-1] + 0.25 * sm[2:]
    sm[0] = pts[0]
    sm[-1] = pts[-1]
    return sm


# ---------------------------------------------------------------------------
# 4. Sub-Voxel Continuous SDF Closed 2-Manifold Collision & Visual Meshing
# ---------------------------------------------------------------------------

def _smin_sdf(a: np.ndarray, b: np.ndarray, k: float = 0.80) -> np.ndarray:
    """C1-continuous polynomial smooth-minimum of two Signed Distance Fields (negative inside)."""
    inv_k = 1.0 / max(float(k), 1e-6)
    h = np.maximum(float(k) - np.abs(a - b), 0.0) * inv_k
    return np.minimum(a, b) - (h * h) * (0.25 * float(k))


def _smax_sdf(a: np.ndarray, b: np.ndarray, k: float = 0.30) -> np.ndarray:
    """C1-continuous polynomial smooth-maximum of two Signed Distance Fields (smooth CSG intersection)."""
    return -_smin_sdf(-a, -b, k=k)


def build_simulation_meshes(
    lumen_mask_zyx: np.ndarray,
    iso_pitch_mm: float,
    direction_xyz: np.ndarray,
    alignment: dict,
    *,
    lumen_field_zyx: np.ndarray | None = None,
    wall_thickness_mm: float = 1.65,
    smooth_iterations: int = 12,
    target_collision_faces: int = 38000,
    target_visual_faces: int = 120000,
    progress_cb: ProgressCallback | None = None,
) -> dict:
    """Build seam-free sub-voxel implicit SDF visual STL & closed 2-manifold collision STL in ``model_mm``."""
    _notify(progress_cb, 72, "正在构建亚体素连续有符号距离场 (SDF) 与无接缝同轴气管入口…")
    curves_mm: list[np.ndarray] = alignment["curves_mm"]
    all_c_pts = np.vstack(curves_mm)
    pad_mm = max(16.0, alignment["trachea_radius_mm"] + wall_thickness_mm + 8.0)
    b_min = np.floor(np.min(all_c_pts, axis=0) - pad_mm)
    b_max = np.ceil(np.max(all_c_pts, axis=0) + pad_mm)
    b_min[1] = min(b_min[1], CANONICAL_TRACHEA_ROOT_MM[1] - 10.0)

    grid_pitch = float(max(0.60, min(0.86, iso_pitch_mm)))
    dims_xyz = np.maximum(16, np.ceil((b_max - b_min) / grid_pitch).astype(int) + 1)
    while float(np.prod(dims_xyz)) > 6.8e7:
        grid_pitch *= 1.10
        dims_xyz = np.maximum(16, np.ceil((b_max - b_min) / grid_pitch).astype(int) + 1)

    nx, ny, nz = int(dims_xyz[0]), int(dims_xyz[1]), int(dims_xyz[2])

    scale = alignment["scale_factor"]
    rot = alignment["rot_phys_to_model"]
    root_phys = alignment["root_phys_mm"]
    ext_shift = np.array([0.0, alignment["inlet_extension_mm"], 0.0], dtype=float)
    anchor = CANONICAL_TRACHEA_ROOT_MM + ext_shift

    m_lin = (1.0 / iso_pitch_mm) * (direction_xyz.T @ rot.T) * (1.0 / scale)
    a_xyz_to_src_xyz = m_lin * grid_pitch
    offset_src_xyz = m_lin @ (b_min - anchor) + (1.0 / iso_pitch_mm) * (direction_xyz.T @ root_phys)

    perm = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=float)
    matrix_zyx = perm @ a_xyz_to_src_xyz @ perm
    offset_zyx = perm @ offset_src_xyz

    src_field = (
        np.ascontiguousarray(lumen_field_zyx, dtype=np.float32)
        if (lumen_field_zyx is not None and lumen_field_zyx.shape == lumen_mask_zyx.shape)
        else lumen_mask_zyx.astype(np.float32)
    )
    f_grid = ndimage.affine_transform(
        src_field,
        matrix=matrix_zyx,
        offset=offset_zyx,
        output_shape=(nz, ny, nx),
        order=1,
        mode="constant",
        cval=0.0,
    ).astype(np.float32, copy=False)

    # Build per-point anatomical radius envelope around retained centerline tree
    pt_radii_list = alignment.get("branch_point_radii_mm")
    dense_pts = []
    dense_rads = []
    for b_i, curve in enumerate(curves_mm):
        d_c = _densify_polyline(curve, 0.60 * grid_pitch)
        dense_pts.append(d_c)
        if pt_radii_list and b_i < len(pt_radii_list) and len(pt_radii_list[b_i]) == len(curve):
            pr = pt_radii_list[b_i]
            c_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
            d_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(d_c, axis=0), axis=1))]
            if c_arc[-1] > 1e-5 and d_arc[-1] > 1e-5:
                dense_rads.append(np.interp(d_arc / d_arc[-1], c_arc / c_arc[-1], pr))
            else:
                dense_rads.append(np.full(len(d_c), float(np.mean(pr)), dtype=float))
        else:
            r_fb = alignment["branch_radii_mm"][b_i] if b_i < len(alignment["branch_radii_mm"]) else 3.0
            dense_rads.append(np.full(len(d_c), float(r_fb), dtype=float))

    dense_pts_all = np.vstack(dense_pts)
    dense_rads_all = np.concatenate(dense_rads)

    tube_mask = np.zeros((nz, ny, nx), dtype=bool)
    rad_seed_grid = np.zeros((nz, ny, nx), dtype=np.float32)
    vox_xyz = np.round((dense_pts_all - b_min[None, :]) / grid_pitch).astype(int)
    valid_v = (
        (vox_xyz[:, 0] >= 2) & (vox_xyz[:, 0] < nx - 2)
        & (vox_xyz[:, 1] >= 2) & (vox_xyz[:, 1] < ny - 2)
        & (vox_xyz[:, 2] >= 2) & (vox_xyz[:, 2] < nz - 2)
    )
    vox_xyz = vox_xyz[valid_v]
    rads_v = dense_rads_all[valid_v].astype(np.float32)
    tube_mask[vox_xyz[:, 2], vox_xyz[:, 1], vox_xyz[:, 0]] = True
    np.maximum.at(rad_seed_grid, (vox_xyz[:, 2], vox_xyz[:, 1], vox_xyz[:, 0]), rads_v)

    edt_px, near_idx = ndimage.distance_transform_edt(~tube_mask, return_indices=True)
    edt_to_centerline = (edt_px * grid_pitch).astype(np.float32, copy=False)
    local_branch_r = rad_seed_grid[near_idx[0], near_idx[1], near_idx[2]]
    del edt_px, near_idx, rad_seed_grid
    allowed_env_mm = np.maximum(2.0, 1.28 * local_branch_r + 1.35)

    # Connected CT airway binary core + exact sub-voxel Euclidean Signed Distance Field phi_ct (<0 inside lumen)
    ct_bin_raw = (f_grid >= 0.38) & (edt_to_centerline <= allowed_env_mm)
    min_seed_tube = edt_to_centerline <= max(1.10, 1.25 * grid_pitch)
    lumen_conn = ndimage.binary_propagation(
        tube_mask,
        mask=(ct_bin_raw | min_seed_tube),
        structure=ndimage.generate_binary_structure(3, 3),
    )
    ct_bin = ct_bin_raw & lumen_conn
    del ct_bin_raw, min_seed_tube

    if np.any(ct_bin):
        d_out = ndimage.distance_transform_edt(~ct_bin).astype(np.float32) * grid_pitch
        d_in = ndimage.distance_transform_edt(ct_bin).astype(np.float32) * grid_pitch
        phi_edt = np.where(ct_bin, -(d_in - 0.5 * grid_pitch), d_out - 0.5 * grid_pitch)
        del d_out, d_in
        f_clean = np.where(lumen_conn | (edt_to_centerline <= allowed_env_mm), f_grid, 0.0)
        subvox_shift = np.clip((f_clean - 0.46) * 1.15, -0.48, 0.48) * grid_pitch
        band_w = np.clip(1.0 - np.abs(phi_edt) / (1.45 * grid_pitch), 0.0, 1.0)
        phi_ct = (phi_edt - band_w * subvox_shift).astype(np.float32, copy=False)
        del phi_edt, f_clean, subvox_shift, band_w
    else:
        phi_ct = np.full((nz, ny, nx), 20.0, dtype=np.float32)
    del f_grid, lumen_conn, ct_bin

    xs = (b_min[0] + np.arange(nx) * grid_pitch).astype(np.float32)
    ys = (b_min[1] + np.arange(ny) * grid_pitch).astype(np.float32)
    zs = (b_min[2] + np.arange(nz) * grid_pitch).astype(np.float32)
    root_mm = alignment["root_mm"]

    # C1 Smooth-Min fusion with tapered navigable clearance so 5th-7th gen bronchioles never pinch shut
    # while central/lobar airways preserve 100% patient-specific mucosal geometry!
    r_nav = np.clip(0.76 * local_branch_r, max(1.02, 1.15 * grid_pitch), 2.35).astype(np.float32, copy=False)
    dy_up = np.maximum(0.0, float(root_mm[1]) - ys)[None, :, None]
    phi_nav = np.sqrt(edt_to_centerline * edt_to_centerline + dy_up * dy_up) - r_nav
    del edt_to_centerline, local_branch_r, r_nav, dy_up
    phi_lumen = _smin_sdf(phi_ct, phi_nav, k=0.80)
    del phi_ct, phi_nav

    # Extract native 2D continuous SDF cross-section of ONLY the Main Trachea over [anchor_y + 2.0, anchor_y + 6.5]
    # (NEVER forcing a hardcoded 5.2 mm collar so thin/flattened animal & ex-vivo tracheas have ZERO cuff step!)
    yi_s0 = int(np.clip(round((anchor[1] + 2.0 - b_min[1]) / grid_pitch), 2, ny - 4))
    yi_s1 = int(np.clip(round((anchor[1] + 6.5 - b_min[1]) / grid_pitch), yi_s0 + 1, ny - 2))
    rx_root_f = float((root_mm[0] - b_min[0]) / grid_pitch)
    rz_root_f = float((root_mm[2] - b_min[2]) / grid_pitch)
    rx_root = int(np.clip(round(rx_root_f), 2, nx - 3))
    rz_root = int(np.clip(round(rz_root_f), 2, nz - 3))

    r_xz = np.sqrt((xs[None, :] - float(root_mm[0])) ** 2 + (zs[:, None] - float(root_mm[2])) ** 2).astype(np.float32)
    max_tr_r = max(4.2, min(12.8, float(alignment["trachea_radius_mm"]) * 1.35))
    phi_2d_raw = np.median(phi_lumen[:, yi_s0:yi_s1, :], axis=1).astype(np.float32)
    tr_cand_2d = (phi_2d_raw < 0.0) & (r_xz <= max_tr_r)

    lbl_2d, n_2d = ndimage.label(tr_cand_2d)
    trachea_2d = np.zeros((nz, nx), dtype=bool)
    if n_2d > 0:
        best_cid = int(lbl_2d[rz_root, rx_root])
        if best_cid == 0:
            best_d2 = 1e18
            for cid in range(1, n_2d + 1):
                cz_arr, cx_arr = np.nonzero(lbl_2d == cid)
                d2 = (float(cz_arr.mean()) - rz_root_f) ** 2 + (float(cx_arr.mean()) - rx_root_f) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_cid = cid
        if best_cid > 0:
            trachea_2d = ndimage.binary_fill_holes(lbl_2d == best_cid)

    trachea_area_mm2 = float(np.count_nonzero(trachea_2d)) * (grid_pitch ** 2)
    if trachea_area_mm2 < 6.5:
        # Fallback matches the scan's OWN trachea radius (never inflating a small trachea!)
        trachea_r_fb = max(2.2, min(10.5, float(alignment["trachea_radius_mm"]) * 0.92))
        phi_tr_2d = (r_xz - trachea_r_fb).astype(np.float32)
        trachea_2d = phi_tr_2d < 0.0
        trachea_area_mm2 = float(np.count_nonzero(trachea_2d)) * (grid_pitch ** 2)
    else:
        d2_out = ndimage.distance_transform_edt(~trachea_2d).astype(np.float32) * grid_pitch
        d2_in = ndimage.distance_transform_edt(trachea_2d).astype(np.float32) * grid_pitch
        phi_2d_edt = np.where(trachea_2d, -(d2_in - 0.5 * grid_pitch), d2_out - 0.5 * grid_pitch)
        w2 = np.clip(1.0 - np.abs(phi_2d_edt) / (1.5 * grid_pitch), 0.0, 1.0)
        phi_tr_2d = (1.0 - w2) * phi_2d_edt + w2 * np.clip(phi_2d_raw, -1.5 * grid_pitch, 1.5 * grid_pitch)

    inlet_r_mm = max(2.2, min(12.5, math.sqrt(max(trachea_area_mm2, 1.0) / math.pi)))

    # Seamlessly blend/extrude continuous 2D tracheal SDF across [root_mm[1] - 4.0, anchor[1] + 4.4]
    # inside mouth cylinder so oblique slice caps vanish with ZERO step or pixel staircasing!
    tz_arr, tx_arr = np.nonzero(trachea_2d)
    cz_ref = float(tz_arr.mean()) if len(tz_arr) else rz_root_f
    cx_ref = float(tx_arr.mean()) if len(tx_arr) else rx_root_f
    clear_r = max(8.5, min(16.0, float(alignment["trachea_radius_mm"]) * 1.65 + 2.5))
    mouth_cyl_2d = r_xz <= clear_r

    y_blend_hi = float(anchor[1]) + 4.4
    y_blend_lo = float(anchor[1]) + 0.4
    for yi in np.flatnonzero(ys <= y_blend_hi):
        yv = float(ys[yi])
        if alignment["inlet_extension_mm"] > 0.5:
            denom = max(1.0, float(anchor[1] + 2.4 - root_mm[1]))
            t_lin = float(np.clip((yv - float(root_mm[1])) / denom, 0.0, 1.0))
            alpha = t_lin * t_lin * (3.0 - 2.0 * t_lin)
            dz_px = (1.0 - alpha) * (rz_root_f - cz_ref)
            dx_px = (1.0 - alpha) * (rx_root_f - cx_ref)
            prof_2d = (
                ndimage.shift(phi_tr_2d, shift=(dz_px, dx_px), order=1, mode="nearest")
                if (abs(dz_px) > 0.05 or abs(dx_px) > 0.05)
                else phi_tr_2d
            )
        else:
            prof_2d = phi_tr_2d

        if yv <= y_blend_lo:
            phi_lumen[:, yi, :][mouth_cyl_2d] = prof_2d[mouth_cyl_2d]
        else:
            w_native = float(np.clip((yv - y_blend_lo) / max(0.5, y_blend_hi - y_blend_lo), 0.0, 1.0))
            w_native = w_native * w_native * (3.0 - 2.0 * w_native)
            cur_sl = phi_lumen[:, yi, :]
            cur_sl[mouth_cyl_2d] = (1.0 - w_native) * prof_2d[mouth_cyl_2d] + w_native * cur_sl[mouth_cyl_2d]

    # Re-distance outer shell zone for exact uniform physical wall_thickness_mm while preserving sub-voxel mucosa
    _notify(progress_cb, 80, "正在从隐式连续距离场提取双流形碰撞网格与高保真黏膜表面…")
    inside_lum = phi_lumen < 0.0
    d_out_l = ndimage.distance_transform_edt(~inside_lum).astype(np.float32) * grid_pitch
    d_in_l = ndimage.distance_transform_edt(inside_lum).astype(np.float32) * grid_pitch
    phi_eik = np.where(inside_lum, -(d_in_l - 0.5 * grid_pitch), d_out_l - 0.5 * grid_pitch)
    del inside_lum, d_out_l, d_in_l
    w_sub = np.clip(1.0 - np.abs(phi_eik) / (1.25 * grid_pitch), 0.0, 1.0)
    phi_lumen = ((1.0 - w_sub) * phi_eik + w_sub * phi_lumen).astype(np.float32, copy=False)
    del phi_eik, w_sub
    phi_lumen = ndimage.gaussian_filter(phi_lumen, sigma=0.35)

    # Open portals in continuous SDF space:
    #   (1) Proximal tracheal entrance (y <= root_y)
    #   (2) Every terminal bronchiole outlet along its exact outward centerline tangent
    if alignment["inlet_extension_mm"] > 0.5:
        phi_tr_inlet = ndimage.shift(
            phi_tr_2d, shift=(rz_root_f - cz_ref, rx_root_f - cx_ref), order=1, mode="nearest"
        )
    else:
        phi_tr_inlet = phi_tr_2d
    phi_open = np.minimum(
        phi_lumen,
        np.maximum(phi_tr_inlet[:, None, :], (ys - (float(root_mm[1]) + 1.5))[None, :, None]),
    )

    from export_terminal_branch_trajectories import build_endpoint_tree
    adj_t, _, terminals, _ = build_endpoint_tree(curves_mm)
    for leaf in terminals:
        leaf_arr = np.asarray(leaf, dtype=float)
        c_idx = adj_t[leaf][0][1]
        c_pts = curves_mm[c_idx]
        oriented = c_pts if np.allclose(c_pts[-1], leaf_arr, atol=1e-4) else c_pts[::-1]
        dists = np.linalg.norm(oriented[-1] - oriented[:-1], axis=1)
        nz_idx = np.flatnonzero(dists > 1e-5)
        if not len(nz_idx):
            continue
        tangent = oriented[-1] - oriented[nz_idx[-1]]
        tangent /= np.linalg.norm(tangent)

        lv = np.clip(np.round((leaf_arr - b_min) / grid_pitch).astype(int), 1, [nx - 2, ny - 2, nz - 2])
        local_r_est = max(0.0, -float(phi_lumen[lv[2], lv[1], lv[0]]))
        local_r = max(1.12, min(5.5, local_r_est * 0.92))
        box_r = local_r + wall_thickness_mm + 3.5
        ix0 = max(2, int(math.floor((leaf_arr[0] - box_r - b_min[0]) / grid_pitch)))
        ix1 = min(nx - 2, int(math.ceil((leaf_arr[0] + box_r - b_min[0]) / grid_pitch)))
        iy0 = max(2, int(math.floor((leaf_arr[1] - box_r - b_min[1]) / grid_pitch)))
        iy1 = min(ny - 2, int(math.ceil((leaf_arr[1] + box_r - b_min[1]) / grid_pitch)))
        iz0 = max(2, int(math.floor((leaf_arr[2] - box_r - b_min[2]) / grid_pitch)))
        iz1 = min(nz - 2, int(math.ceil((leaf_arr[2] + box_r - b_min[2]) / grid_pitch)))
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            continue
        gz, gy, gx = np.meshgrid(zs[iz0:iz1], ys[iy0:iy1], xs[ix0:ix1], indexing="ij")
        rel_x = gx - float(leaf_arr[0])
        rel_y = gy - float(leaf_arr[1])
        rel_z = gz - float(leaf_arr[2])
        axial = rel_x * float(tangent[0]) + rel_y * float(tangent[1]) + rel_z * float(tangent[2])
        rad_perp = np.sqrt(np.maximum(0.0, (rel_x * rel_x + rel_y * rel_y + rel_z * rel_z) - axial * axial))
        phi_punch = np.maximum(
            rad_perp - float(local_r),
            np.maximum(-1.1 - axial, axial - float(wall_thickness_mm + 3.2)),
        )
        phi_open[iz0:iz1, iy0:iy1, ix0:ix1] = _smin_sdf(
            phi_open[iz0:iz1, iy0:iy1, ix0:ix1], phi_punch, k=0.28
        )

    # Construct C1-smooth hollow wall scalar field (>0 inside solid wall, 0.0 on exact surface):
    w_eff = max(float(wall_thickness_mm), 1.85 * grid_pitch)
    phi_shell = _smax_sdf(-phi_open, phi_lumen - w_eff, k=0.20)
    phi_inlet_cut = (float(root_mm[1]) - ys)[None, :, None]
    wall_scalar = (-_smax_sdf(phi_shell, phi_inlet_cut, k=0.35)).astype(np.float32, copy=False)
    del phi_shell

    wall_scalar[:2, :, :] = wall_scalar[-2:, :, :] = -4.0
    wall_scalar[:, :2, :] = wall_scalar[:, -2:, :] = -4.0
    wall_scalar[:, :, :2] = wall_scalar[:, :, -2:] = -4.0

    lbl_w, n_w = ndimage.label(wall_scalar > 0.0, structure=ndimage.generate_binary_structure(3, 3))
    if n_w > 1:
        sz_w = np.bincount(lbl_w.ravel())
        sz_w[0] = 0
        main_w = lbl_w == int(np.argmax(sz_w))
        wall_scalar = np.where(main_w | (wall_scalar <= 0.0), wall_scalar, -0.25)
    del lbl_w
    np.clip(wall_scalar, -4.0, 4.0, out=wall_scalar)

    raw_poly = _flying_edges_isosurface(wall_scalar, b_min, grid_pitch, iso_value=0.0)
    del wall_scalar
    smoothed_manifold = _smooth_and_orient_polydata(raw_poly, iterations=smooth_iterations)

    # 1) Visual mesh: cap strictly <= 140k faces (well under MuJoCo's 200k STL limit)
    vis_cap = min(max(20000, int(target_visual_faces)), 140000)
    visual_poly = smoothed_manifold
    if visual_poly.GetNumberOfCells() > vis_cap * 1.15 or visual_poly.GetNumberOfCells() > 180000:
        visual_poly = _decimate_quadric_visual(smoothed_manifold, vis_cap)

    # 2) Collision mesh: must have bad_edges == 0 AND <= 65k faces (for fast real-time flexcomp & <200k STL cap)
    col_cap = min(max(12000, int(target_collision_faces)), 48000)
    collision_poly = _decimate_manifold_strict(smoothed_manifold, col_cap)
    bad_edges = _count_bad_edges(collision_poly)
    if bad_edges != 0 or collision_poly.GetNumberOfCells() > 65000:
        for coarse_factor in (1.45, 1.75, 2.10, 2.50, 3.00, 3.60):
            c_pitch = grid_pitch * coarse_factor
            thick_c = max(w_eff, c_pitch * 1.85)
            c_lum = ndimage.zoom(phi_lumen, 1.0 / coarse_factor, order=1)
            c_open = ndimage.zoom(phi_open, 1.0 / coarse_factor, order=1)
            c_ys = (b_min[1] + np.arange(c_lum.shape[1]) * c_pitch).astype(np.float32)
            c_shell = _smax_sdf(-c_open, c_lum - thick_c, k=0.22)
            c_scalar = (-_smax_sdf(c_shell, (float(root_mm[1]) - c_ys)[None, :, None], k=0.35)).astype(np.float32)
            c_scalar[:2, :, :] = c_scalar[-2:, :, :] = -4.0
            c_scalar[:, :2, :] = c_scalar[:, -2:, :] = -4.0
            c_scalar[:, :, :2] = c_scalar[:, :, -2:] = -4.0
            cand_col = _smooth_and_orient_polydata(
                _flying_edges_isosurface(c_scalar, b_min, c_pitch, iso_value=0.0),
                iterations=max(8, smooth_iterations - 2),
            )
            cand_col = _decimate_manifold_strict(cand_col, col_cap)
            bad_edges = _count_bad_edges(cand_col)
            collision_poly = cand_col
            if bad_edges == 0 and collision_poly.GetNumberOfCells() <= 85000:
                break
    del phi_lumen, phi_open

    # Self-verify with BronchTwin's own LumenClearance!
    _notify(progress_cb, 90, "正在校验管腔净空场 (LumenClearance) 与闭合碰撞流形…")
    from lumen_clearance import LumenClearance
    lc = LumenClearance(collision_poly, curves_mm)
    probe_pt = curves_mm[0][min(len(curves_mm[0]) - 1, 2)]
    probe_res = lc.query(probe_pt)

    return {
        "visual_poly": visual_poly,
        "collision_poly": collision_poly,
        "visual_faces": int(visual_poly.GetNumberOfCells()),
        "collision_faces": int(collision_poly.GetNumberOfCells()),
        "collision_bad_edges": int(bad_edges),
        "lumen_verified": bool(probe_res["inside"]),
        "inlet_radius_mm": round(inlet_r_mm, 2),
    }


def _densify_polyline(pts: np.ndarray, step_mm: float) -> np.ndarray:
    out = [pts[0:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        d = float(np.linalg.norm(b - a))
        n = max(1, int(math.ceil(d / max(0.2, step_mm))))
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        out.append(a[None, :] + t * (b - a)[None, :])
    return np.vstack(out)


def _flying_edges_isosurface(
    field_zyx: np.ndarray,
    origin_xyz: np.ndarray,
    pitch_mm: float,
    *,
    iso_value: float = 0.46,
) -> vtk.vtkPolyData:
    nz, ny, nx = field_zyx.shape
    img = vtk.vtkImageData()
    img.SetDimensions(nx, ny, nz)
    img.SetOrigin(float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2]))
    img.SetSpacing(float(pitch_mm), float(pitch_mm), float(pitch_mm))
    vtk_arr = numpy_to_vtk(np.ascontiguousarray(field_zyx, dtype=np.float32).ravel(), deep=True, array_type=vtk.VTK_FLOAT)
    vtk_arr.SetName("wall_field")
    img.GetPointData().SetScalars(vtk_arr)

    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetValue(0, float(iso_value))
    fe.ComputeNormalsOff()
    fe.ComputeGradientsOff()
    fe.Update()

    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(fe.GetOutputPort())
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()

    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(tri.GetOutputPort())
    clean.Update()

    conn = vtk.vtkPolyDataConnectivityFilter()
    conn.SetInputConnection(clean.GetOutputPort())
    conn.SetExtractionModeToLargestRegion()
    conn.Update()

    out = vtk.vtkPolyData()
    out.DeepCopy(conn.GetOutput())
    return out


def _smooth_and_orient_polydata(poly: vtk.vtkPolyData, iterations: int = 18) -> vtk.vtkPolyData:
    sinc = vtk.vtkWindowedSincPolyDataFilter()
    sinc.SetInputData(poly)
    sinc.SetNumberOfIterations(max(4, int(iterations)))
    sinc.SetPassBand(0.085)
    sinc.BoundarySmoothingOff()
    sinc.FeatureEdgeSmoothingOff()
    sinc.NonManifoldSmoothingOn()
    sinc.NormalizeCoordinatesOn()
    sinc.Update()

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(sinc.GetOutputPort())
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.ComputePointNormalsOn()
    normals.Update()

    out = vtk.vtkPolyData()
    out.DeepCopy(normals.GetOutput())
    return out


def _count_bad_edges(poly: vtk.vtkPolyData) -> int:
    fe = vtk.vtkFeatureEdges()
    fe.SetInputData(poly)
    fe.FeatureEdgesOff()
    fe.ManifoldEdgesOff()
    fe.BoundaryEdgesOn()
    fe.NonManifoldEdgesOn()
    fe.Update()
    return int(fe.GetOutput().GetNumberOfCells())


def _decimate_topology_preserving(poly: vtk.vtkPolyData, target_faces: int) -> vtk.vtkPolyData:
    cur = poly.GetNumberOfCells()
    if cur <= target_faces:
        return poly
    reduction = max(0.05, min(0.88, 1.0 - float(target_faces) / float(cur)))
    dec = vtk.vtkDecimatePro()
    dec.SetInputData(poly)
    dec.SetTargetReduction(reduction)
    dec.PreserveTopologyOn()
    dec.SplittingOff()
    dec.BoundaryVertexDeletionOff()
    dec.Update()

    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(dec.GetOutputPort())
    clean.Update()

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(clean.GetOutputPort())
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.ComputePointNormalsOn()
    normals.Update()

    out = vtk.vtkPolyData()
    out.DeepCopy(normals.GetOutput())
    return out


def _decimate_manifold_strict(poly: vtk.vtkPolyData, target_faces: int) -> vtk.vtkPolyData:
    if poly.GetNumberOfCells() <= target_faces * 1.15:
        return poly
    cand = _decimate_topology_preserving(poly, target_faces)
    if _count_bad_edges(cand) == 0 and cand.GetNumberOfCells() >= 4000:
        return cand
    return poly


def _decimate_quadric_visual(poly: vtk.vtkPolyData, target_faces: int) -> vtk.vtkPolyData:
    """Fast multi-pass quadric decimation to guarantee visual mesh stays strictly below MuJoCo's 200k STL cap."""
    work = poly
    for _pass in range(4):
        cur = work.GetNumberOfCells()
        if cur <= target_faces * 1.12 and cur <= 165000:
            break
        reduction = max(0.08, min(0.90, 1.0 - float(target_faces) / float(cur)))
        dec = vtk.vtkQuadricDecimation()
        dec.SetInputData(work)
        dec.SetTargetReduction(reduction)
        dec.VolumePreservationOn()
        dec.Update()

        clean = vtk.vtkCleanPolyData()
        clean.SetInputConnection(dec.GetOutputPort())
        clean.Update()
        work = vtk.vtkPolyData()
        work.DeepCopy(clean.GetOutput())

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(work)
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.ComputePointNormalsOn()
    normals.Update()

    out = vtk.vtkPolyData()
    out.DeepCopy(normals.GetOutput())
    return out


def write_binary_stl(poly: vtk.vtkPolyData, path: str | Path) -> None:
    writer = vtk.vtkSTLWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(poly)
    writer.SetFileTypeToBinary()
    if writer.Write() != 1:
        raise IOError(f"写入 STL 文件失败: {path}")


# ---------------------------------------------------------------------------
# 5. Standard IGES Entity 106 Form 12 Exporter & MuJoCo XML Package Builder
# ---------------------------------------------------------------------------

def write_centerline_iges(curves: list[np.ndarray], output_path: str | Path) -> None:
    """Write 3D polyline curves as standard 80-column IGES Entity 106 Form 12 (MM units)."""
    s_lines = [f"{'BronchTwin CT Centerline Tree':<72s}S0000001"]
    ts = datetime.now().strftime("%y%m%d.%H%M%S")
    g_raw = (
        f"1H,,1H;,8Hpart.mco,10Hglobal.tmp,21HBronchTwin CT Builder,"
        f"24HMedical CAD Modelling sw,32,38,8,308,16,8Hpart.med,1,2,2HMM,3,0.5,"
        f"13H{ts},9.9999999E-09,1000,2HPN,14HBronchTwin Lab,1,0;"
    )
    g_lines = []
    for idx in range(0, len(g_raw), 72):
        chunk = g_raw[idx : idx + 72]
        g_lines.append(f"{chunk:<72s}G{len(g_lines) + 1:07d}")

    d_lines: list[str] = []
    p_lines: list[str] = []

    for c_idx, curve in enumerate(curves):
        pts = np.asarray(curve, dtype=float).reshape(-1, 3)
        if len(pts) < 2:
            continue
        de1 = 2 * c_idx + 1
        de2 = de1 + 1
        p_start = len(p_lines) + 1

        tokens = ["106", "2", str(len(pts))]
        for p in pts:
            tokens.extend((f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}"))
        payload = ",".join(tokens) + ";"

        cur_p_lines: list[str] = []
        line_buf = ""
        for part in payload.split(","):
            piece = part if not line_buf else ("," + part)
            if len(line_buf) + len(piece) <= 63:
                line_buf += piece
            else:
                cur_p_lines.append(line_buf + ",")
                line_buf = part
        if line_buf:
            cur_p_lines.append(line_buf)

        p_count = len(cur_p_lines)
        for lp in cur_p_lines:
            p_seq = len(p_lines) + 1
            p_lines.append(f"{lp:<64s} {de1:7d}P{p_seq:07d}")

        d_lines.append(
            f"{106:8d}{p_start:8d}{0:8d}{1:8d}{0:8d}{0:8d}{0:8d}{0:8d}00000000D{de1:07d}"
        )
        d_lines.append(
            f"{106:8d}{0:8d}{0:8d}{p_count:8d}{12:8d}{'':8s}{'':8s}{'BRANCHES':>8s}{0:8d}D{de2:07d}"
        )

    t_line = f"S{len(s_lines):7d}G{len(g_lines):7d}D{len(d_lines):7d}P{len(p_lines):7d}{'':40s}T0000001"
    all_lines = s_lines + g_lines + d_lines + p_lines + [t_line]
    Path(output_path).write_text("\n".join(all_lines) + "\n", encoding="utf-8")


def write_mujoco_package_xml(
    package_dir: Path,
    model_id: str,
    *,
    visual_stl_name: str = "visual_airway.stl",
    collision_stl_name: str = "collision_wall.stl",
    template_xml: Path = TEMPLATE_MUJOCO_XML,
) -> Path:
    """Create a self-contained MuJoCo XML referencing the CT airway & shared robot assets."""
    tree = ET.parse(template_xml)
    root = tree.getroot()
    root.set("model", f"bronchtwin_ct_{model_id}")

    rel_assets = Path(os.path.relpath(SHARED_ROBOT_ASSETS_DIR, package_dir)).as_posix()

    for mesh_el in root.findall(".//asset/mesh"):
        name = mesh_el.get("name", "")
        file_attr = mesh_el.get("file")
        if not file_attr:
            continue
        if name == "visual_mesh":
            mesh_el.set("file", visual_stl_name)
        else:
            basename = Path(file_attr).name
            mesh_el.set("file", f"{rel_assets}/{basename}")

    flex_el = root.find(".//flexcomp[@name='bronchial_wall_nonconvex']")
    if flex_el is None:
        raise RuntimeError("模板 XML 缺少 bronchial_wall_nonconvex flexcomp 节点。")
    flex_el.set("file", collision_stl_name)

    xml_out = package_dir / f"{model_id}.xml"
    ET.indent(tree, space="  ")
    tree.write(xml_out, encoding="utf-8", xml_declaration=True)
    return xml_out


# ---------------------------------------------------------------------------
# 6. Top-Level Orchestrator: CT Volume -> Simulation-Ready 3D Model Package
# ---------------------------------------------------------------------------

def reconstruct_ct_to_simulation_package(
    ct_source: str | Path | CTVolumeData,
    config: ReconstructionConfig | None = None,
    *,
    output_root: str | Path = CT_MODELS_DIR,
    progress_cb: ProgressCallback | None = None,
) -> ReconstructionResult:
    """Run the full CT -> 3D airway segmentation, centerline tree, STL & MuJoCo XML pipeline."""
    t0 = time.perf_counter()
    cfg = config or ReconstructionConfig()
    _notify(progress_cb, 4, "正在读取三维肺部 CT 影像体数据…")

    vol = ct_source if isinstance(ct_source, CTVolumeData) else load_ct_volume(ct_source)
    raw_name = cfg.model_name.strip() or Path(vol.path).stem.replace(".nii", "")
    if raw_name in ("0.625 x 0.625_201", "0625") or raw_name.startswith("0.625"):
        raw_name = f"{Path(vol.path).parent.name}_{raw_name}"
    model_id = _slugify(raw_name)
    package_dir = Path(output_root).resolve() / model_id
    package_dir.mkdir(parents=True, exist_ok=True)

    # Unified Single-Method Reconstruction Strategy:
    #   - Any raw CT (thin/thick clinical, live animal, intra-op metal, open-air inflated/deflated ex-vivo):
    #     3-Fold Ensemble ATM'26 3D nnU-Net + GPU Perona-Malik + Sub-Voxel Continuous SDF + Huber Coaxial Fit!
    #   - Optional external expert annotation mask when ``custom_mask_path`` is explicitly supplied.
    mode = (cfg.segmentation_mode or "universal").strip().lower()
    mask_to_use: str | None = None
    if cfg.custom_mask_path and Path(cfg.custom_mask_path).is_file():
        mask_to_use = str(Path(cfg.custom_mask_path).resolve())
    elif mode == "mask":
        if not vol.companion_airway_mask_path:
            raise ValueError("所选 CT 未附带外部气道标注掩膜。")
        mask_to_use = vol.companion_airway_mask_path

    anterior_vec_xyz = _estimate_anterior_vector_xyz(
        vol.hu_zyx, vol.direction_xyz, is_canonical_lps=vol.is_canonical_lps
    )
    semantic_iso: np.ndarray | None = None
    lumen_field_iso: np.ndarray | None = None
    is_ex_vivo = False

    if mask_to_use:
        _notify(progress_cb, 20, f"正在加载外部气道掩膜 ({Path(mask_to_use).name}) 并构建亚体素水平集场…")
        raw_mask = _load_mask_volume_zyx(mask_to_use, vol.shape_zyx)
        field_m, iso_pitch = _resample_isotropic_zyx(
            raw_mask.astype(np.float32), vol.spacing_zyx_mm, cfg.iso_pitch_mm, is_mask=False
        )
        lumen_field_iso = np.clip(field_m, 0.0, 1.0).astype(np.float32, copy=False)
        lumen_iso = lumen_field_iso >= 0.45
        lumen_iso = ndimage.binary_closing(lumen_iso, structure=ndimage.generate_binary_structure(3, 1), iterations=1)
        lbl, n_cc = ndimage.label(lumen_iso, structure=ndimage.generate_binary_structure(3, 3))
        if n_cc > 1:
            sz = np.bincount(lbl.ravel())
            sz[0] = 0
            lumen_iso = lbl == int(np.argmax(sz))
        lumen_iso = ndimage.binary_fill_holes(lumen_iso)
        if vol.is_canonical_lps:
            sup_guess = 1
        else:
            z_nz = np.flatnonzero(np.any(lumen_iso, axis=(1, 2)))
            z_mid = int(0.5 * (z_nz.min() + z_nz.max())) if len(z_nz) else lumen_iso.shape[0] // 2
            r_lo = float(ndimage.distance_transform_edt(lumen_iso[max(0, z_mid - 15) : z_mid]).max()) if z_mid > 2 else 0.0
            r_hi = float(ndimage.distance_transform_edt(lumen_iso[z_mid : min(lumen_iso.shape[0], z_mid + 15)]).max())
            sup_guess = 1 if float(np.count_nonzero(lumen_iso[z_mid:])) < float(np.count_nonzero(lumen_iso[:z_mid])) or r_hi >= r_lo else -1
        seg_used = f"airway_mask_sdf ({Path(mask_to_use).name})"
        seg_stats = {"scan_kind": "mask_guided", "superior_z_sign": sup_guess}
        eff_min_len = cfg.min_branch_length_mm
        eff_min_rad = cfg.min_lumen_radius_mm
    else:
        dl_succeeded = False
        if mode != "classic":
            try:
                dl_res = segment_airway_atm26_dl(
                    vol.hu_zyx,
                    vol.spacing_zyx_mm,
                    iso_pitch_mm=cfg.iso_pitch_mm,
                    progress_cb=progress_cb,
                )
                if dl_res.get("success"):
                    lumen_iso = dl_res["lumen_iso_zyx"]
                    lumen_field_iso = dl_res.get("lumen_field_iso_zyx")
                    semantic_iso = dl_res["semantic_iso_zyx"]
                    iso_pitch = float(dl_res["iso_pitch_mm"])
                    seg_stats = dl_res["stats"]
                    is_ex_vivo = "exvivo" in str(seg_stats.get("scan_kind", ""))
                    n_cls = len(seg_stats.get("semantic_classes", []))
                    n_folds = int(seg_stats.get("ensemble_folds", 3))
                    seg_used = (
                        f"atm26_{n_folds}fold_sdf "
                        f"(T1+T2, {n_cls} 肺段语义类, {seg_stats.get('device', 'gpu')})"
                    )
                    eff_min_len = cfg.min_branch_length_mm
                    eff_min_rad = cfg.min_lumen_radius_mm
                    dl_succeeded = True
            except Exception as dl_exc:
                _notify(progress_cb, 18, f"深度学习引擎自动切换至形态学应急重建 ({dl_exc})…")

        if not dl_succeeded:
            _notify(progress_cb, 14, "正在执行各向同性体素重采样与多尺度管腔分割…")
            raw_pitch = max(0.72, cfg.iso_pitch_mm)
            hu_iso, iso_pitch = _resample_isotropic_zyx(
                vol.hu_zyx, vol.spacing_zyx_mm, raw_pitch, is_mask=False
            )
            lumen_iso, seg_stats = segment_airway_lumen_isotropic(
                hu_iso,
                iso_pitch,
                hu_threshold=cfg.hu_threshold,
                progress_cb=progress_cb,
            )
            is_ex_vivo = seg_stats.get("scan_kind") == "ex_vivo_lung_ct"
            if vol.is_canonical_lps and not is_ex_vivo:
                seg_stats["superior_z_sign"] = 1
            seg_used = f"domain_adaptive_lumen ({seg_stats['scan_kind']}, <= {cfg.hu_threshold:.0f} HU)"
            seed_r_est = float(seg_stats.get("seed_radius_mm", 6.5))
            eff_min_len = max(cfg.min_branch_length_mm, 5.0 if seed_r_est < 5.0 else 5.5)
            eff_min_rad = max(cfg.min_lumen_radius_mm, 0.58 if seed_r_est < 5.0 else min(1.05, max(0.70, 0.20 * seed_r_est)))

    alignment = extract_and_align_centerline_tree(
        lumen_iso,
        iso_pitch,
        vol.direction_xyz,
        semantic_mask_zyx=semantic_iso,
        is_canonical_lps=vol.is_canonical_lps,
        is_ex_vivo=is_ex_vivo,
        min_branch_length_mm=eff_min_len,
        min_lumen_radius_mm=eff_min_rad,
        scale_factor=cfg.scale_factor,
        superior_z_sign=int(seg_stats.get("superior_z_sign", 1 if vol.is_canonical_lps else 0)),
        anterior_vec_xyz=anterior_vec_xyz,
        progress_cb=progress_cb,
    )

    meshes = build_simulation_meshes(
        lumen_iso,
        iso_pitch,
        vol.direction_xyz,
        alignment,
        lumen_field_zyx=lumen_field_iso,
        wall_thickness_mm=cfg.wall_thickness_mm,
        smooth_iterations=cfg.smooth_iterations,
        target_collision_faces=cfg.target_collision_faces,
        target_visual_faces=cfg.target_visual_faces,
        progress_cb=progress_cb,
    )

    _notify(progress_cb, 95, "正在导出 STL 网格、IGES 中心线与 MuJoCo 仿真模型包…")
    visual_stl = package_dir / "visual_airway.stl"
    collision_stl = package_dir / "collision_wall.stl"
    centerline_igs = package_dir / "centerline.igs"
    routes_json = package_dir / "centerline_routes.json"
    manifest_json = package_dir / "ct_model_manifest.json"

    write_binary_stl(meshes["visual_poly"], visual_stl)
    write_binary_stl(meshes["collision_poly"], collision_stl)
    write_centerline_iges(alignment["curves_mm"], centerline_igs)
    mujoco_xml = write_mujoco_package_xml(package_dir, model_id)

    routes_payload = {
        "model_id": model_id,
        "trachea_root_mm": alignment["root_mm"].tolist(),
        "carina_mm": alignment["carina_mm"].tolist(),
        "branch_count": len(alignment["curves_mm"]),
        "terminal_count": len(alignment["terminals_mm"]),
        "branch_sem_codes": alignment.get("branch_sem_codes", []),
        "terminals_mm": [t.tolist() for t in alignment["terminals_mm"]],
        "curves_mm": [c.tolist() for c in alignment["curves_mm"]],
    }
    routes_json.write_text(json.dumps(routes_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    sample_terms = [np.round(t, 3).tolist() for t in alignment["terminals_mm"][:12]]
    result = ReconstructionResult(
        model_id=model_id,
        model_name=raw_name,
        package_dir=str(package_dir),
        mujoco_xml_path=str(mujoco_xml),
        visual_stl_path=str(visual_stl),
        collision_stl_path=str(collision_stl),
        centerline_igs_path=str(centerline_igs),
        routes_json_path=str(routes_json),
        manifest_path=str(manifest_json),
        source_ct_path=vol.path,
        segmentation_used=seg_used,
        trachea_root_mm=np.round(alignment["root_mm"], 4).tolist(),
        carina_mm=np.round(alignment["carina_mm"], 4).tolist(),
        branch_count=len(alignment["curves_mm"]),
        terminal_count=len(alignment["terminals_mm"]),
        visual_faces=meshes["visual_faces"],
        collision_faces=meshes["collision_faces"],
        collision_bad_edges=meshes["collision_bad_edges"],
        lumen_verified=meshes["lumen_verified"],
        elapsed_s=elapsed,
        sample_terminals_mm=sample_terms,
    )

    manifest_data = {
        **asdict(result),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "ct_dimensions_zyx": list(vol.shape_zyx),
        "ct_spacing_xyz_mm": [round(x, 4) for x in vol.spacing_xyz_mm],
        "config": asdict(cfg),
        "segmentation_stats": seg_stats,
        "inlet_radius_mm": meshes["inlet_radius_mm"],
    }
    manifest_json.write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2), encoding="utf-8")
    _notify(progress_cb, 100, f"三维仿真模型构建完成（{result.branch_count} 条支气管分支，{result.terminal_count} 个末梢靶点）。")
    return result
