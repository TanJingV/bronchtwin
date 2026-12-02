"""Real-time 3D bronchial tree anatomical segment classifier for BronchTwin.

Maps a 3D robot tip coordinate ``(x, y, z)`` in lung-model millimetres onto its
clinical bronchial branch name and generation level (``L0``–``L6``), e.g.
``主气管 · L0``, ``右主支气管 · L1``, ``右中间支气管 · L2``, ``右下叶背段 · RB6 · L4``.
"""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

try:
    from .ct_dl_segmentation import ATM26_SEGMENT_NAMES_ZH_EN
except ImportError:
    try:
        from ct_dl_segmentation import ATM26_SEGMENT_NAMES_ZH_EN
    except ImportError:
        ATM26_SEGMENT_NAMES_ZH_EN = {}


class BronchialAnatomyClassifier:
    """Fast KD-tree + topological ancestor classifier over the 115 IGES centerlines."""

    def __init__(self, iges_path: str | None = None):
        self.ready = False
        self._kdtree: cKDTree | None = None
        self._point_seg_ids: np.ndarray | None = None
        self._point_coords: np.ndarray | None = None
        self._ancestors: dict[int, set[int]] = {}
        self._generation: dict[int, int] = {}
        self._branch_sem_codes: list[str] = []
        self._carina_mm = np.array([13.4, -7.0, 42.4], dtype=float)
        self._is_legacy_115 = False
        if iges_path and os.path.isfile(iges_path):
            self._load(iges_path)

    def _load(self, iges_path: str) -> None:
        try:
            import pyiges
            iges = pyiges.read(iges_path)
            segs: list[np.ndarray] = []
            for entity in iges:
                params = entity.parameters[0]
                num_pts = int(params[2])
                if num_pts <= 0:
                    continue
                vals = [float(v.strip()) for v in params[3 : 3 + 3 * num_pts]]
                pts = np.asarray(vals, dtype=float).reshape(num_pts, 3)
                segs.append(pts)
            if not segs:
                return

            n_segs = len(segs)
            adj: dict[int, list[int]] = {i: [] for i in range(n_segs)}
            for i in range(n_segs):
                ci = segs[i]
                for j in range(i + 1, n_segs):
                    cj = segs[j]
                    d = min(
                        float(np.linalg.norm(ci[0] - cj[0])),
                        float(np.linalg.norm(ci[0] - cj[-1])),
                        float(np.linalg.norm(ci[-1] - cj[0])),
                        float(np.linalg.norm(ci[-1] - cj[-1])),
                    )
                    if d < 1.8:
                        adj[i].append(j)
                        adj[j].append(i)

            # Root segment is the trachea shaft (minimum Y coordinate near -94.8 mm)
            root_idx = min(range(n_segs), key=lambda k: float(np.min(segs[k][:, 1])))
            r_pts = segs[root_idx]
            self._carina_mm = r_pts[0].copy() if r_pts[0, 1] > r_pts[-1, 1] else r_pts[-1].copy()

            gen = {root_idx: 0}
            anc: dict[int, set[int]] = {root_idx: {root_idx}}
            q = deque([root_idx])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if v not in gen:
                        gen[v] = gen[u] + 1
                        anc[v] = anc[u] | {v}
                        q.append(v)

            all_pts = []
            seg_ids = []
            for idx, pts in enumerate(segs):
                # Densify polylines (~1mm spacing) so short n=2 branches match accurately
                dense = [pts[0:1]]
                for k in range(len(pts) - 1):
                    p0, p1 = pts[k], pts[k + 1]
                    seg_len = float(np.linalg.norm(p1 - p0))
                    steps = max(1, int(np.ceil(seg_len / 1.0)))
                    t_vals = np.linspace(0.0, 1.0, steps + 1)[1:, None]
                    dense.append(p0[None, :] + t_vals * (p1 - p0)[None, :])
                d_pts = np.vstack(dense)
                all_pts.append(d_pts)
                seg_ids.extend([idx] * len(d_pts))
                if idx not in gen:
                    gen[idx] = 3
                    anc[idx] = {idx}

            self._point_coords = np.vstack(all_pts)
            self._point_seg_ids = np.asarray(seg_ids, dtype=np.int32)
            self._kdtree = cKDTree(self._point_coords)
            self._generation = gen
            self._ancestors = anc
            self._is_legacy_115 = (n_segs == 115 and root_idx == 9)
            routes_file = Path(iges_path).with_name("centerline_routes.json")
            if routes_file.is_file():
                try:
                    rdata = json.loads(routes_file.read_text(encoding="utf-8"))
                    if isinstance(rdata.get("carina_mm"), list) and len(rdata["carina_mm"]) == 3:
                        self._carina_mm = np.asarray(rdata["carina_mm"], dtype=float)
                    codes = rdata.get("branch_sem_codes")
                    if isinstance(codes, list) and len(codes) == n_segs:
                        self._branch_sem_codes = [str(c or "") for c in codes]
                except Exception:
                    pass
            self.ready = True
        except Exception:
            self.ready = False

    def classify(self, pos_mm, *, lang: str = "zh") -> str:
        """Return localized medical airway name + generation for ``pos_mm``."""
        en = str(lang).lower().startswith("en")
        if pos_mm is None:
            return "Unlocalized · —" if en else "待定位 · —"
        try:
            pt = np.asarray(pos_mm, dtype=float).reshape(3)
        except Exception:
            return "Unlocalized · —" if en else "待定位 · —"
        if not np.all(np.isfinite(pt)):
            return "Unlocalized · —" if en else "待定位 · —"

        if not self.ready or self._kdtree is None or self._point_seg_ids is None:
            return self._fallback_geometric(pt, en=en)

        dist, pt_idx = self._kdtree.query(pt, k=1)
        dist = float(dist)
        if pt[1] < -96.5 and dist > 8.0:
            return "Tracheal Inlet · L0" if en else "主气管入口 · L0"
        if dist > 28.0:
            return "Extra-luminal" if en else "气道腔外"

        seg_id = int(self._point_seg_ids[int(pt_idx)])
        g = int(self._generation.get(seg_id, 0))
        anc = self._ancestors.get(seg_id, {seg_id})

        # Carina bifurcation zone & Generation 0 Trachea
        if float(np.linalg.norm(pt - self._carina_mm)) < 7.5:
            return "Carina · L0" if en else "气管隆突 · L0"
        if g == 0 or (self._is_legacy_115 and seg_id == 9):
            return "Trachea · L0" if en else "主气管 · L0"

        if not self._is_legacy_115:
            if 0 <= seg_id < len(self._branch_sem_codes):
                sem_code = self._branch_sem_codes[seg_id]
                if sem_code and sem_code != "trachea" and sem_code in ATM26_SEGMENT_NAMES_ZH_EN:
                    zh_name, en_name = ATM26_SEGMENT_NAMES_ZH_EN[sem_code]
                    return f"{en_name} · L{g}" if en else f"{zh_name} · L{g}"
            return self._classify_topological_ct(pt, g, en=en)

        # Right bronchial tree (subtree of segment 8: short 22mm RMB -> RUL + BI -> RML + RLL)
        if 8 in anc:
            if seg_id == 8:
                return "R. Main Bronchus · L1" if en else "右主支气管 · L1"
            if 21 in anc:
                if seg_id == 21:
                    return "R. Upper Lobe · L2" if en else "右上叶支气管 · L2"
                if 20 in anc:
                    return f"RUL Apical (RB1) · L{g}" if en else f"右上叶尖段 · RB1 · L{g}"
                if 43 in anc:
                    return f"RUL Posterior (RB2) · L{g}" if en else f"右上叶后段 · RB2 · L{g}"
                if 57 in anc:
                    return f"RUL Anterior (RB3) · L{g}" if en else f"右上叶前段 · RB3 · L{g}"
                return f"R. Upper Lobe · L{g}" if en else f"右上叶支气管 · L{g}"
            if seg_id == 7:
                return "Bronchus Intermedius · L2" if en else "右中间支气管 · L2"
            if 30 in anc:
                if seg_id == 30:
                    return "R. Middle Lobe · L3" if en else "右中叶支气管 · L3"
                if 59 in anc:
                    return f"RML Lateral (RB4) · L{g}" if en else f"右中叶外侧段 · RB4 · L{g}"
                if 31 in anc:
                    return f"RML Medial (RB5) · L{g}" if en else f"右中叶内侧段 · RB5 · L{g}"
                return f"R. Middle Lobe · L{g}" if en else f"右中叶支气管 · L{g}"
            if 6 in anc:
                if seg_id == 6:
                    return "R. Lower Lobe · L3" if en else "右下叶支气管 · L3"
                if 36 in anc:
                    return f"RLL Superior (RB6) · L{g}" if en else f"右下叶背段 · RB6 · L{g}"
                if 5 in anc:
                    if seg_id == 5:
                        return f"RLL Basal Trunk · L{g}" if en else f"右下叶基底干 · L{g}"
                    if 56 in anc:
                        return f"RLL Med. Basal (RB7) · L{g}" if en else f"右下叶内基底段 · RB7 · L{g}"
                    if 52 in anc:
                        return f"RLL Ant. Basal (RB8) · L{g}" if en else f"右下叶前基底段 · RB8 · L{g}"
                    if 63 in anc:
                        return f"RLL Lat. Basal (RB9) · L{g}" if en else f"右下叶外基底段 · RB9 · L{g}"
                    return f"RLL Post. Basal (RB10) · L{g}" if en else f"右下叶后基底段 · RB10 · L{g}"
                return f"R. Lower Lobe · L{g}" if en else f"右下叶支气管 · L{g}"
            return f"Right Bronchus · L{g}" if en else f"右支气管 · L{g}"

        # Left bronchial tree (subtree of segment 10: long 61mm LMB -> LUL/Lingula + LLL)
        if 10 in anc:
            if seg_id == 10:
                return "L. Main Bronchus · L1" if en else "左主支气管 · L1"
            if 22 in anc:
                if seg_id == 22:
                    return "L. Upper Lobe · L2" if en else "左上叶支气管 · L2"
                if 39 in anc:
                    if seg_id == 39:
                        return "Lingular Bronchus · L3" if en else "左舌叶支气管 · L3"
                    if 81 in anc or 98 in anc:
                        return f"Sup. Lingular (LB4) · L{g}" if en else f"上舌段支气管 · LB4 · L{g}"
                    return f"Inf. Lingular (LB5) · L{g}" if en else f"下舌段支气管 · LB5 · L{g}"
                if 23 in anc:
                    if seg_id == 23:
                        return "LUL Proper · L3" if en else "左上叶固有段 · L3"
                    if 41 in anc:
                        return f"LUL Apicopost. (LB1+2) · L{g}" if en else f"左上叶尖后段 · LB1+2 · L{g}"
                    return f"LUL Anterior (LB3) · L{g}" if en else f"左上叶前段 · LB3 · L{g}"
                return f"L. Upper Lobe · L{g}" if en else f"左上叶支气管 · L{g}"
            if 11 in anc:
                if seg_id == 11:
                    return "L. Lower Lobe · L2" if en else "左下叶支气管 · L2"
                if 61 in anc:
                    return f"LLL Superior (LB6) · L{g}" if en else f"左下叶背段 · LB6 · L{g}"
                if 12 in anc:
                    if seg_id == 12:
                        return f"LLL Basal Trunk · L{g}" if en else f"左下叶基底干 · L{g}"
                    if 73 in anc:
                        return f"LLL Lat. Basal (LB9) · L{g}" if en else f"左下叶外基底段 · LB9 · L{g}"
                    if 27 in anc:
                        return f"LLL Post. Basal (LB10) · L{g}" if en else f"左下叶后基底段 · LB10 · L{g}"
                    return f"LLL Anteromed. (LB8) · L{g}" if en else f"左下叶前内基底段 · LB8 · L{g}"
                return f"L. Lower Lobe · L{g}" if en else f"左下叶支气管 · L{g}"
            return f"Left Bronchus · L{g}" if en else f"左支气管 · L{g}"

        return self._fallback_geometric(pt, en=en)

    def _classify_topological_ct(self, pt: np.ndarray, g: int, *, en: bool = False) -> str:
        """Topological + carina-referenced classification for custom CT airway trees."""
        cx, cy, cz = (float(v) for v in self._carina_mm)
        dx = float(pt[0]) - cx
        dy = float(pt[1]) - cy
        dz = float(pt[2]) - cz
        if dx >= 0.0:
            if g == 1:
                return "R. Main Bronchus · L1" if en else "右主支气管 · L1"
            if dy < 24.0:
                return f"R. Upper Lobe · L{g}" if en else f"右上叶支气管 · L{g}"
            if dy < 52.0 and g == 2:
                return "Bronchus Intermedius · L2" if en else "右中间支气管 · L2"
            if dz >= 20.0 and dy < 80.0:
                return f"R. Middle Lobe · L{g}" if en else f"右中叶支气管 · L{g}"
            return f"R. Lower Lobe · L{g}" if en else f"右下叶支气管 · L{g}"
        if g == 1:
            return "L. Main Bronchus · L1" if en else "左主支气管 · L1"
        if dy < 42.0:
            if dz >= 18.0 and g >= 3:
                return f"Lingular Bronchus · L{g}" if en else f"左舌叶支气管 · L{g}"
            return f"L. Upper Lobe · L{g}" if en else f"左上叶支气管 · L{g}"
        return f"L. Lower Lobe · L{g}" if en else f"左下叶支气管 · L{g}"

    @staticmethod
    def _fallback_geometric(pt: np.ndarray, *, en: bool = False) -> str:
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
        if y < -12.0:
            return "Trachea · L0" if en else "主气管 · L0"
        if abs(x - 13.4) < 12.0 and y < 4.0:
            return "Carina · L0" if en else "气管隆突 · L0"
        if x >= 8.0:
            if y < 16.0 and x < 34.0:
                return "R. Main Bronchus · L1" if en else "右主支气管 · L1"
            if y < 15.0:
                return "R. Upper Lobe · L2" if en else "右上叶支气管 · L2"
            if y < 44.0 and z < 70.0:
                return "Bronchus Intermedius · L2" if en else "右中间支气管 · L2"
            if z >= 70.0 and y < 65.0:
                return "R. Middle Lobe · L3" if en else "右中叶支气管 · L3"
            return "R. Lower Lobe · L3" if en else "右下叶支气管 · L3"
        if y < 36.0 and x > -33.0:
            return "L. Main Bronchus · L1" if en else "左主支气管 · L1"
        if y < 38.0:
            return "L. Upper Lobe · L2" if en else "左上叶支气管 · L2"
        return "L. Lower Lobe · L2" if en else "左下叶支气管 · L2"
