"""Interactive Lung CT -> 3D Simulation Airway Reconstruction Dialog for BronchTwin.

Provides:
  - Project CT catalog browser (migrated local DICOM scans + downloaded public NIfTI/NRRD scans)
  - Direct import of arbitrary external DICOM folders or NIfTI/NRRD/MHD volumes
  - Live axial CT lung-window slice viewer with real-time cyan HU airway threshold overlay
  - Non-blocking background QThread reconstruction with progress feedback
  - One-click activation of any reconstructed 3D airway model into PyVista, MuJoCo & Blender
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

from ct_reconstruction import (
    CT_MODELS_DIR,
    CT_SCANS_DIR,
    TEMPLATE_MUJOCO_XML,
    CTVolumeData,
    ReconstructionConfig,
    ReconstructionResult,
    list_generated_ct_models,
    load_ct_volume,
    reconstruct_ct_to_simulation_package,
    scan_project_ct_catalog,
)
from navigation_workspace_ui import CommitSpinBox
from workbench_components import BrandMark
from workbench_i18n import get_preferences
from workbench_style import get_theme_tokens


class _ReconstructionWorker(QtCore.QObject):
    progress = QtCore.pyqtSignal(int, str)
    succeeded = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, volume: CTVolumeData, config: ReconstructionConfig):
        super().__init__()
        self.volume = volume
        self.config = config

    @QtCore.pyqtSlot()
    def run(self):
        try:
            res = reconstruct_ct_to_simulation_package(
                self.volume,
                self.config,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
            )
            self.succeeded.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class CTModelingDialog(QtWidgets.QDialog):
    """Clinical workstation dialog for Lung CT -> 3D Simulation Model reconstruction & switching."""

    model_activated = QtCore.pyqtSignal(str)  # emits absolute mujoco_xml_path

    def __init__(self, parent=None, *, current_xml_path: str | None = None):
        super().__init__(parent)
        self.prefs = get_preferences()
        self.current_xml_path = current_xml_path or str(TEMPLATE_MUJOCO_XML)
        self.selected_xml_path: str | None = None
        self._loaded_volume: CTVolumeData | None = None
        self._custom_mask_path: str | None = None
        self._worker_thread: QtCore.QThread | None = None
        self._worker: _ReconstructionWorker | None = None

        self.setObjectName("ctModelingDialog")
        self.setModal(True)
        self.resize(1080, 700)
        self.setMinimumSize(920, 610)

        self._build_ui()
        self.refresh_catalog()
        self.refresh_generated_models(select_xml=self.current_xml_path)
        self.apply_language()

    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Header Bar ──────────────────────────────────────────────
        header = QtWidgets.QFrame(self)
        header.setObjectName("toolbarCard")
        header.setStyleSheet(
            "QFrame#toolbarCard { border-radius: 0px; border-left: none; border-right: none; border-top: none; }"
        )
        hl = QtWidgets.QHBoxLayout(header)
        hl.setContentsMargins(20, 13, 20, 13)
        hl.setSpacing(12)
        self._brand = BrandMark(header)
        hl.addWidget(self._brand)
        tbox = QtWidgets.QVBoxLayout()
        tbox.setSpacing(2)
        self.hdr_title = QtWidgets.QLabel()
        self.hdr_title.setObjectName("sectionTitle")
        self.hdr_sub = QtWidgets.QLabel()
        self.hdr_sub.setObjectName("parameterHint")
        tbox.addWidget(self.hdr_title)
        tbox.addWidget(self.hdr_sub)
        hl.addLayout(tbox, 1)
        self.catalog_badge = QtWidgets.QLabel()
        self.catalog_badge.setObjectName("statusPill")
        self.catalog_badge.setProperty("state", "accent")
        hl.addWidget(self.catalog_badge)
        root.addWidget(header)

        # ── Two-Column Body ─────────────────────────────────────────
        body = QtWidgets.QWidget(self)
        bl = QtWidgets.QHBoxLayout(body)
        bl.setContentsMargins(16, 14, 16, 14)
        bl.setSpacing(14)

        # Left Column: CT Scan Selector + Axial Lung-Window Slice Preview
        left_card = QtWidgets.QFrame(body)
        left_card.setObjectName("glassCard")
        ll = QtWidgets.QVBoxLayout(left_card)
        ll.setContentsMargins(14, 12, 14, 12)
        ll.setSpacing(10)

        src_hdr = QtWidgets.QHBoxLayout()
        self.src_title = QtWidgets.QLabel()
        self.src_title.setObjectName("sectionTitle")
        src_hdr.addWidget(self.src_title, 1)
        self.import_dcm_btn = QtWidgets.QPushButton()
        self.import_dcm_btn.setObjectName("chipButton")
        self.import_dcm_btn.clicked.connect(self._import_external_dicom)
        self.import_vol_btn = QtWidgets.QPushButton()
        self.import_vol_btn.setObjectName("chipButton")
        self.import_vol_btn.clicked.connect(self._import_external_volume)
        src_hdr.addWidget(self.import_dcm_btn)
        src_hdr.addWidget(self.import_vol_btn)
        ll.addLayout(src_hdr)

        self.ct_combo = QtWidgets.QComboBox()
        self.ct_combo.setMinimumHeight(30)
        self.ct_combo.currentIndexChanged.connect(self._on_ct_selection_changed)
        ll.addWidget(self.ct_combo)

        # Optical dark slice viewport
        vp_frame = QtWidgets.QFrame()
        vp_frame.setObjectName("cameraFrame")
        vp_layout = QtWidgets.QVBoxLayout(vp_frame)
        vp_layout.setContentsMargins(6, 6, 6, 6)
        vp_layout.setSpacing(4)
        self.slice_label = QtWidgets.QLabel()
        self.slice_label.setAlignment(Qt.AlignCenter)
        self.slice_label.setMinimumSize(360, 340)
        self.slice_label.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.slice_label.setStyleSheet("color: #94A3B8; font-size: 13px; background: #0D1219;")
        vp_layout.addWidget(self.slice_label, 1)

        slider_row = QtWidgets.QHBoxLayout()
        slider_row.setContentsMargins(6, 2, 6, 2)
        slider_row.setSpacing(8)
        self.slice_idx_lbl = QtWidgets.QLabel("Z: — / —")
        self.slice_idx_lbl.setStyleSheet("color: #CBD5E1; font-family: Consolas; font-size: 12px;")
        self.slice_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.slice_slider.setRange(0, 0)
        self.slice_slider.valueChanged.connect(self._render_slice_preview)
        self.overlay_cb = QtWidgets.QCheckBox()
        self.overlay_cb.setChecked(True)
        self.overlay_cb.setStyleSheet("color: #7DD3FC; font-size: 12px; font-weight: 600;")
        self.overlay_cb.toggled.connect(self._render_slice_preview)
        slider_row.addWidget(self.slice_idx_lbl)
        slider_row.addWidget(self.slice_slider, 1)
        slider_row.addWidget(self.overlay_cb)
        vp_layout.addLayout(slider_row)
        ll.addWidget(vp_frame, 1)

        self.ct_meta_lbl = QtWidgets.QLabel("—")
        self.ct_meta_lbl.setObjectName("parameterValue")
        self.ct_meta_lbl.setWordWrap(True)
        ll.addWidget(self.ct_meta_lbl)

        bl.addWidget(left_card, 11)

        # Right Column: Reconstruction Parameters + Generated Models Library
        right_col = QtWidgets.QVBoxLayout()
        right_col.setSpacing(12)

        # Card 1: Reconstruction Parameters
        param_card = QtWidgets.QFrame(body)
        param_card.setObjectName("glassCard")
        pl = QtWidgets.QVBoxLayout(param_card)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.setSpacing(9)

        self.param_title = QtWidgets.QLabel()
        self.param_title.setObjectName("sectionTitle")
        pl.addWidget(self.param_title)

        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(7)

        self.name_lbl = QtWidgets.QLabel()
        self.name_lbl.setObjectName("fieldLabel")
        self.name_edit = QtWidgets.QLineEdit()
        form.addWidget(self.name_lbl, 0, 0)
        form.addWidget(self.name_edit, 0, 1, 1, 3)

        self.engine_lbl = QtWidgets.QLabel()
        self.engine_lbl.setObjectName("fieldLabel")
        eng_row = QtWidgets.QHBoxLayout()
        eng_row.setContentsMargins(0, 0, 0, 0)
        eng_row.setSpacing(6)
        self.engine_badge = QtWidgets.QLabel()
        self.engine_badge.setObjectName("statusPill")
        self.engine_badge.setProperty("state", "accent")
        self.engine_badge.setWordWrap(False)
        self.mask_chip_btn = QtWidgets.QPushButton()
        self.mask_chip_btn.setObjectName("chipButton")
        self.mask_chip_btn.clicked.connect(self._choose_or_clear_custom_mask)
        eng_row.addWidget(self.engine_badge, 1)
        eng_row.addWidget(self.mask_chip_btn, 0)
        form.addWidget(self.engine_lbl, 1, 0)
        form.addLayout(eng_row, 1, 1, 1, 3)

        self.pitch_lbl = QtWidgets.QLabel()
        self.pitch_lbl.setObjectName("fieldLabel")
        self.pitch_spin = CommitSpinBox()
        self.pitch_spin.setRange(0.50, 1.50)
        self.pitch_spin.setDecimals(2)
        self.pitch_spin.setSingleStep(0.05)
        self.pitch_spin.setValue(0.68)
        self.pitch_spin.setSuffix(" mm")

        self.wall_lbl = QtWidgets.QLabel()
        self.wall_lbl.setObjectName("fieldLabel")
        self.wall_spin = CommitSpinBox()
        self.wall_spin.setRange(1.20, 3.00)
        self.wall_spin.setDecimals(2)
        self.wall_spin.setSingleStep(0.10)
        self.wall_spin.setValue(1.65)
        self.wall_spin.setSuffix(" mm")

        self.scale_lbl = QtWidgets.QLabel()
        self.scale_lbl.setObjectName("fieldLabel")
        self.scale_spin = CommitSpinBox()
        self.scale_spin.setRange(0.50, 2.00)
        self.scale_spin.setDecimals(2)
        self.scale_spin.setSingleStep(0.05)
        self.scale_spin.setValue(1.00)
        self.scale_spin.setSuffix(" ×")

        form.addWidget(self.pitch_lbl, 2, 0)
        form.addWidget(self.pitch_spin, 2, 1)
        form.addWidget(self.wall_lbl, 2, 2)
        form.addWidget(self.wall_spin, 2, 3)
        form.addWidget(self.scale_lbl, 3, 0)
        form.addWidget(self.scale_spin, 3, 1)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        pl.addLayout(form)

        # Progress bar + Rebuild button
        prog_row = QtWidgets.QHBoxLayout()
        prog_row.setSpacing(10)
        prog_col = QtWidgets.QVBoxLayout()
        prog_col.setSpacing(4)
        self.progress_lbl = QtWidgets.QLabel()
        self.progress_lbl.setObjectName("quietStatus")
        self.progress_lbl.setWordWrap(True)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        prog_col.addWidget(self.progress_lbl)
        prog_col.addWidget(self.progress_bar)
        prog_row.addLayout(prog_col, 1)

        self.build_btn = QtWidgets.QPushButton()
        self.build_btn.setObjectName("primaryButton")
        self.build_btn.setMinimumWidth(176)
        self.build_btn.setMinimumHeight(36)
        self.build_btn.clicked.connect(self._start_reconstruction)
        prog_row.addWidget(self.build_btn, 0, Qt.AlignVCenter)
        pl.addLayout(prog_row)

        right_col.addWidget(param_card)

        # Card 2: Generated 3D Simulation Models Switcher
        lib_card = QtWidgets.QFrame(body)
        lib_card.setObjectName("glassCard")
        lib_l = QtWidgets.QVBoxLayout(lib_card)
        lib_l.setContentsMargins(14, 12, 14, 12)
        lib_l.setSpacing(8)

        lib_hdr = QtWidgets.QHBoxLayout()
        self.lib_title = QtWidgets.QLabel()
        self.lib_title.setObjectName("sectionTitle")
        lib_hdr.addWidget(self.lib_title, 1)
        self.open_dir_btn = QtWidgets.QPushButton()
        self.open_dir_btn.setObjectName("chipButton")
        self.open_dir_btn.clicked.connect(self._open_selected_model_folder)
        lib_hdr.addWidget(self.open_dir_btn)
        lib_l.addLayout(lib_hdr)

        self.models_list = QtWidgets.QListWidget()
        self.models_list.setObjectName("settingsNav")
        self.models_list.setMinimumHeight(150)
        self.models_list.itemSelectionChanged.connect(self._on_model_item_selected)
        self.models_list.itemDoubleClicked.connect(lambda _it: self._activate_selected_model())
        lib_l.addWidget(self.models_list, 1)

        self.model_detail_lbl = QtWidgets.QLabel("—")
        self.model_detail_lbl.setObjectName("parameterHint")
        self.model_detail_lbl.setWordWrap(True)
        lib_l.addWidget(self.model_detail_lbl)

        right_col.addWidget(lib_card, 1)
        bl.addLayout(right_col, 12)
        root.addWidget(body, 1)

        # ── Footer Bar ──────────────────────────────────────────────
        footer = QtWidgets.QFrame(self)
        footer.setObjectName("toolbarCard")
        footer.setStyleSheet(
            "QFrame#toolbarCard { border-radius: 0px; border-left: none; border-right: none; border-bottom: none; }"
        )
        fl = QtWidgets.QHBoxLayout(footer)
        fl.setContentsMargins(20, 11, 20, 11)
        fl.setSpacing(10)
        self.foot_hint = QtWidgets.QLabel()
        self.foot_hint.setObjectName("parameterHint")
        fl.addWidget(self.foot_hint, 1)
        self.close_btn = QtWidgets.QPushButton()
        self.close_btn.clicked.connect(self.reject)
        self.activate_btn = QtWidgets.QPushButton()
        self.activate_btn.setObjectName("primaryButton")
        self.activate_btn.setMinimumWidth(196)
        self.activate_btn.clicked.connect(self._activate_selected_model)
        fl.addWidget(self.close_btn)
        fl.addWidget(self.activate_btn)
        root.addWidget(footer)

    # ── Localization ────────────────────────────────────────────────

    def apply_language(self):
        en = self.prefs.language == "en"
        t = get_theme_tokens(self.prefs.theme)
        self._brand.set_accent(t["accent"])
        self.setWindowTitle(
            "BronchTwin · Lung CT to 3D Simulation Model Builder"
            if en else "BronchTwin · 肺部 CT 三维仿真建模与中心线规划工作站"
        )
        self.hdr_title.setText("Lung CT → 3D Airway Model & Centerline Builder" if en else "肺部 CT 扫描 → 3D 气道仿真模型与中心线重建")
        self.hdr_sub.setText(
            "Unified 3-Fold ATM'26 3D nnU-Net + sub-voxel continuous SDF meshing & Huber coaxial main-trachea registration"
            if en else "统一集成 3-Fold ATM'26 3D nnU-Net + 各向异性保边恢复 + 亚体素连续 SDF 无接缝重建与 Huber 同轴配准"
        )
        self.src_title.setText("1. Select Lung CT Dataset" if en else "1. 选择肺部 CT 扫描数据源")
        self.import_dcm_btn.setText("Import DICOM Dir…" if en else "导入 DICOM 目录…")
        self.import_vol_btn.setText("Import NIfTI/NRRD…" if en else "导入 NIfTI/NRRD…")
        self.overlay_cb.setText("Airway Lumen Overlay" if en else "叠加气道管腔预览")
        self.param_title.setText("2. Unified High-Fidelity 3D Reconstruction" if en else "2. 全自动高保真三维仿真重建配置")
        self.name_lbl.setText("Model Name" if en else "输出模型名称")
        self.engine_lbl.setText("Engine" if en else "重建核心引擎")
        self._refresh_engine_badge_text()
        self.pitch_lbl.setText("Voxel Pitch" if en else "重建体素精度")
        self.wall_lbl.setText("Wall Thick." if en else "仿真管壁厚度")
        self.scale_lbl.setText("Scale" if en else "解剖尺寸缩放")
        self.build_btn.setText("Reconstruct 3D Model" if en else "生成 3D 仿真模型")
        if self._worker_thread is None:
            self.progress_lbl.setText("Ready — select a CT scan and click Reconstruct" if en else "就绪 · 选择上方 CT 序列后点击右侧按钮即可生成")
        self.lib_title.setText("3. Simulation-Ready 3D Airway Models" if en else "3. 可用于仿真与规划导航的 3D 气道模型库")
        self.open_dir_btn.setText("Open Folder" if en else "打开模型目录")
        self.foot_hint.setText(
            "Activated models load directly into 3D Anatomy, Virtual Scope, Path Planner & MuJoCo/Blender."
            if en else "激活模型后将自动同步至左侧 3D 解剖视窗、虚拟内窥镜、中心线路径规划器与 MuJoCo/Blender 仿真环境。"
        )
        self.close_btn.setText("Close" if en else "关闭")
        self.activate_btn.setText("Load into Workbench & Sim" if en else "加载到当前工作台与仿真")

    # ── CT Catalog & Live Axial Slice Preview ───────────────────────

    def refresh_catalog(self, select_path: str | None = None):
        entries = scan_project_ct_catalog(CT_SCANS_DIR)
        en = self.prefs.language == "en"
        self.catalog_badge.setText(
            f"{len(entries)} CT Series Ready" if en else f"已索引 {len(entries)} 组肺部 CT 数据"
        )
        self.ct_combo.blockSignals(True)
        self.ct_combo.clear()
        target_idx = 0
        for i, item in enumerate(entries):
            self.ct_combo.addItem(item["label"], item)
            if select_path and os.path.normcase(item["path"]) == os.path.normcase(select_path):
                target_idx = i
        self.ct_combo.blockSignals(False)
        if entries:
            self.ct_combo.setCurrentIndex(target_idx)
            self._on_ct_selection_changed(target_idx)

    def _import_external_dicom(self):
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择肺部 CT DICOM 序列文件夹", str(CT_SCANS_DIR)
        )
        if not chosen:
            return
        src = Path(chosen).resolve()
        dst = CT_SCANS_DIR / "local" / f"imported_{src.name}"
        if not str(src).lower().startswith(str(CT_SCANS_DIR.resolve()).lower()):
            try:
                if not dst.exists():
                    shutil.copytree(src, dst)
                src = dst
            except Exception:
                pass
        self.refresh_catalog(select_path=str(src))

    def _import_external_volume(self):
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择肺部 CT 体数据文件",
            str(CT_SCANS_DIR),
            "Medical CT Volumes (*.nii *.nii.gz *.nrrd *.mhd *.dcm);;All Files (*)",
        )
        if not chosen:
            return
        src = Path(chosen).resolve()
        if not str(src).lower().startswith(str(CT_SCANS_DIR.resolve()).lower()):
            try:
                dst_dir = CT_SCANS_DIR / "local" / f"imported_{src.stem.replace('.nii', '')}"
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
                src = dst
            except Exception:
                pass
        self.refresh_catalog(select_path=str(src))

    def _on_ct_selection_changed(self, index: int):
        item = self.ct_combo.itemData(index)
        if not item:
            return
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            vol = load_ct_volume(item["path"])
            self._loaded_volume = vol
            nz, ny, nx = vol.shape_zyx
            sx, sy, sz = vol.spacing_xyz_mm
            mask_tag = "含气道掩膜" if vol.companion_airway_mask_path else "纯原始 CT 体数据"
            self.ct_meta_lbl.setText(
                f"体素矩阵: {nx}×{ny}×{nz}  |  物理间距: {sx:.3f}×{sy:.3f}×{sz:.3f} mm  |  "
                f"HU: [{vol.hu_zyx.min():.0f}, {vol.hu_zyx.max():.0f}]  |  {mask_tag}"
            )
            default_name = f"CT_{item['id']}"[:64]
            self.name_edit.setText(default_name)
            self.slice_slider.blockSignals(True)
            self.slice_slider.setRange(0, max(0, nz - 1))
            self.slice_slider.setValue(int(nz * 0.65))
            self.slice_slider.blockSignals(False)
            self._render_slice_preview()
        except Exception as exc:
            self._loaded_volume = None
            self.slice_label.setPixmap(QtGui.QPixmap())
            self.slice_label.setText(f"读取 CT 预览失败:\n{exc}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _refresh_engine_badge_text(self):
        en = self.prefs.language == "en"
        if self._custom_mask_path:
            mname = Path(self._custom_mask_path).name
            self.engine_badge.setText(f"External Mask SDF: {mname}" if en else f"外部标注掩膜 + 隐式 SDF 重建：{mname}")
            self.mask_chip_btn.setText("Reset Auto" if en else "恢复全自动")
        else:
            self.engine_badge.setText(
                "ATM'26 3D nnU-Net + Implicit SDF"
                if en else "ATM'26 3D nnU-Net + 亚体素隐式 SDF"
            )
            self.mask_chip_btn.setText("Custom Mask…" if en else "外部掩膜…")

    def _choose_or_clear_custom_mask(self):
        if self._custom_mask_path:
            self._custom_mask_path = None
            self._refresh_engine_badge_text()
            return
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择外部三维气道掩膜文件",
            str(CT_SCANS_DIR),
            "3D Label Masks (*.nii *.nii.gz *.nrrd *.mhd);;All Files (*)",
        )
        if chosen:
            self._custom_mask_path = str(Path(chosen).resolve())
            self._refresh_engine_badge_text()

    def _render_slice_preview(self):
        vol = self._loaded_volume
        if vol is None:
            return
        nz, ny, nx = vol.shape_zyx
        z = int(np.clip(self.slice_slider.value(), 0, nz - 1))
        self.slice_idx_lbl.setText(f"Z: {z + 1:3d} / {nz}")
        sl = vol.hu_zyx[z]

        # Standard clinical lung window: WL = -600 HU, WW = 1500 HU -> [-1350, +150]
        gray = np.clip((sl - (-1350.0)) / 1500.0 * 255.0, 0.0, 255.0).astype(np.uint8)
        rgb = np.stack([gray, gray, gray], axis=-1)

        if self.overlay_cb.isChecked():
            from scipy import ndimage as _ndi
            chest_wall = sl > -520.0
            if int(np.count_nonzero(chest_wall)) > 200:
                closed_body = _ndi.binary_fill_holes(_ndi.binary_closing(chest_wall, iterations=2))
                inside_body = closed_body & (~chest_wall)
                air_cand = inside_body & (sl <= -935.0) & (sl >= -1023.5)
            else:
                tissue_yx = sl > -820.0
                if np.any(tissue_yx):
                    closed_spec = _ndi.binary_fill_holes(_ndi.binary_closing(tissue_yx, iterations=2))
                    air_cand = closed_spec & (sl <= -925.0) & (sl >= -1023.5)
                else:
                    air_cand = (sl <= -940.0) & (sl >= -1023.5)
            rgb[air_cand, 0] = (rgb[air_cand, 0].astype(np.uint16) // 3).astype(np.uint8)
            rgb[air_cand, 1] = np.minimum(255, rgb[air_cand, 1].astype(np.uint16) + 185).astype(np.uint8)
            rgb[air_cand, 2] = np.minimum(255, rgb[air_cand, 2].astype(np.uint16) + 220).astype(np.uint8)

        rgb = np.ascontiguousarray(rgb)
        qimg = QtGui.QImage(rgb.data, nx, ny, nx * 3, QtGui.QImage.Format_RGB888).copy()
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            max(220, self.slice_label.width() - 8),
            max(220, self.slice_label.height() - 8),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.slice_label.setPixmap(pix)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._loaded_volume is not None:
            self._render_slice_preview()

    # ── Background Reconstruction Thread ────────────────────────────

    def _start_reconstruction(self):
        if self._worker_thread is not None:
            return
        if self._loaded_volume is None:
            QtWidgets.QMessageBox.warning(self, "CT 建模", "请先选择一组有效的肺部 CT 数据。")
            return

        cfg = ReconstructionConfig(
            model_name=self.name_edit.text().strip(),
            segmentation_mode="universal",
            custom_mask_path=self._custom_mask_path,
            iso_pitch_mm=float(self.pitch_spin.value()),
            wall_thickness_mm=float(self.wall_spin.value()),
            scale_factor=float(self.scale_spin.value()),
        )

        self.build_btn.setEnabled(False)
        self.activate_btn.setEnabled(False)
        self.ct_combo.setEnabled(False)
        self.progress_bar.setValue(2)
        self.progress_lbl.setText("正在启动三维重建工作线程…")

        thread = QtCore.QThread(self)
        worker = _ReconstructionWorker(self._loaded_volume, cfg)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_worker_progress)
        worker.succeeded.connect(self._on_worker_succeeded)
        worker.failed.connect(self._on_worker_failed)
        worker.succeeded.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._cleanup_worker)
        self._worker_thread = thread
        self._worker = worker
        thread.start()

    @QtCore.pyqtSlot(int, str)
    def _on_worker_progress(self, pct: int, msg: str):
        self.progress_bar.setValue(pct)
        self.progress_lbl.setText(msg)

    @QtCore.pyqtSlot(object)
    def _on_worker_succeeded(self, res: ReconstructionResult):
        self.progress_bar.setValue(100)
        self.progress_lbl.setText(
            f"✓ 重建完成 ({res.elapsed_s:.1f}s)：{res.branch_count} 条支气管分支，{res.terminal_count} 个末梢靶点，"
            f"碰撞网格 {res.collision_faces} 面（坏边={res.collision_bad_edges}）"
        )
        self.refresh_generated_models(select_xml=res.mujoco_xml_path)
        QtWidgets.QMessageBox.information(
            self,
            "CT 三维模型重建成功",
            f"模型名称：{res.model_name}\n"
            f"分割方式：{res.segmentation_used}\n"
            f"支气管拓扑：{res.branch_count} 条中心线分支 / {res.terminal_count} 个可规划末梢靶点\n"
            f"视觉网格：{res.visual_faces:,} 三角面\n"
            f"物理碰撞网格：{res.collision_faces:,} 三角面（非流形/边界坏边: {res.collision_bad_edges}）\n"
            f"管腔净空校验：{'通过 ✓' if res.lumen_verified else '需检查'}\n\n"
            f"点击右下角「加载到当前工作台与仿真」即可直接在仿真与路径规划中使用！",
        )

    @QtCore.pyqtSlot(str)
    def _on_worker_failed(self, err_msg: str):
        self.progress_lbl.setText(f"重建失败：{err_msg}")
        QtWidgets.QMessageBox.critical(self, "CT 三维模型重建失败", err_msg)

    def _cleanup_worker(self):
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._worker_thread is not None:
            self._worker_thread.deleteLater()
            self._worker_thread = None
        self.build_btn.setEnabled(True)
        self.activate_btn.setEnabled(True)
        self.ct_combo.setEnabled(True)

    # ── Generated Models Library & Activation ───────────────────────

    def refresh_generated_models(self, select_xml: str | None = None):
        self.models_list.clear()
        en = self.prefs.language == "en"

        # Item 0: Built-in default validated model
        builtin_xml = str(TEMPLATE_MUJOCO_XML.resolve())
        builtin_item = QtWidgets.QListWidgetItem(
            "★ Built-in Standard Airway (bronchtwin.xml · 115 branches)"
            if en else "★ 平台内置标准支气管模型 (bronchtwin.xml · 115 条分支 / 65 末梢)"
        )
        builtin_item.setData(Qt.UserRole, {
            "mujoco_xml_path": builtin_xml,
            "is_builtin": True,
            "summary": "内置经验证标准双肺支气管模型（支气管.stl + 老模型中心线.igs）",
            "package_dir": str(TEMPLATE_MUJOCO_XML.parent),
        })
        self.models_list.addItem(builtin_item)

        selected_row = 0
        for idx, m in enumerate(list_generated_ct_models(CT_MODELS_DIR), start=1):
            xml_p = m["mujoco_xml_path"]
            title = (
                f"[CT] {m.get('model_name', m.get('model_id'))}  ·  "
                f"{m.get('branch_count', '?')} 分支 / {m.get('terminal_count', '?')} 靶点  ·  "
                f"{m.get('collision_faces', 0):,} 面"
            )
            it = QtWidgets.QListWidgetItem(title)
            it.setData(Qt.UserRole, m)
            self.models_list.addItem(it)
            if select_xml and os.path.normcase(xml_p) == os.path.normcase(select_xml):
                selected_row = idx

        self.models_list.setCurrentRow(selected_row)

    def _on_model_item_selected(self):
        it = self.models_list.currentItem()
        if it is None:
            return
        data = it.data(Qt.UserRole) or {}
        if data.get("is_builtin"):
            self.model_detail_lbl.setText(data.get("summary", ""))
        else:
            xml_name = Path(data.get("mujoco_xml_path", "")).name
            src_name = Path(data.get("source_ct_path", "")).name
            self.model_detail_lbl.setText(
                f"XML: {xml_name}  |  来源 CT: {src_name}  |  "
                f"气管入口: {data.get('trachea_root_mm')} mm  |  闭合流形坏边: {data.get('collision_bad_edges', 0)}"
            )

    def _open_selected_model_folder(self):
        it = self.models_list.currentItem()
        if it is None:
            return
        data = it.data(Qt.UserRole) or {}
        folder = data.get("package_dir") or str(CT_MODELS_DIR)
        if os.path.isdir(folder):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder))

    def _activate_selected_model(self):
        if self._worker_thread is not None:
            return
        it = self.models_list.currentItem()
        if it is None:
            return
        data = it.data(Qt.UserRole) or {}
        xml_path = data.get("mujoco_xml_path")
        if xml_path and os.path.isfile(xml_path):
            self.selected_xml_path = xml_path
            self.model_activated.emit(xml_path)
            self.accept()
