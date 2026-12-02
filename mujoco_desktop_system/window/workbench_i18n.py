"""Bilingual (ZH/EN) dictionary and persistent UI preferences for BronchTwin.

Preferences are stored in ``config/ui_preferences.json`` at the repository root.
Language, theme, and typography density can be hot-switched at runtime without
restarting the application or interrupting the physics / Blender pipeline.
"""
from __future__ import annotations

import json
from pathlib import Path

from PyQt5 import QtCore

REPO_ROOT = Path(__file__).resolve().parents[2]
PREFERENCES_PATH = REPO_ROOT / "config" / "ui_preferences.json"

DEFAULT_PREFERENCES = {
    "language": "zh",
    "theme": "clinical",
    "font_scale": "standard",
    "show_world_axes": True,
    "show_scope_hud": True,
    "plot_history_len": 300,
    "default_trio_ip": "192.168.0.250",
    "default_ndi_port": "COM6",
    "recording_dir": "data/mujoco_recordings",
}

STRINGS: dict[str, dict[str, str]] = {
    "zh": {
        # Window & Top Bar
        "app_title": "BronchTwin · 支气管连续体机器人工作台",
        "brand_badge": "WORKBENCH",
        "sim_running": "MuJoCo 仿真中",
        "sim_standby": "仿真待机",
        "real_mode": "实机模式",
        "breath_on": "呼吸: 开",
        "breath_off": "呼吸: 关",
        "sim_reset": "仿真复位",
        "ct_builder_btn": "CT 三维建模",
        "ct_builder_tip": "从肺部 CT 扫描（DICOM / NIfTI / NRRD）生成可仿真与规划导航的 3D 气道模型",
        "ct_from_scan_btn": "CT 生成 3D 模型…",
        "settings_tooltip": "系统设置（语言 / 外观 / 视口 / 默认设备）",
        "lang_badge": "中",
        # Tabs
        "tab_calibration": "标定",
        "tab_control": "控制",
        "tab_navigation": "自动导航",
        "tab_sync": "实机同步",
        "tab_bend": "弯曲校准",
        # 3D Viewport HUD
        "vp_title": "3D 解剖与路径",
        "vp_branch_default": "支气管视图",
        "vp_branch_tracking": "路径跟踪中",
        "vp_layer_lung": "肺壁",
        "vp_layer_path": "路径",
        "vp_layer_marks": "标记点",
        "vp_reset_tip": "重置 3D 视角",
        "hud_prox": "近端",
        "hud_dist": "远端",
        "hud_contact": "接触",
        # Calibration Page
        "step_1": "NDI 定位连接",
        "step_2": "三点刚体配准",
        "step_3": "终点与路径规划",
        "sim_env_title": "仿真环境与呼吸",
        "breath_enable": "启用肺部呼吸运动",
        "expand_params": "呼吸参数",
        "collapse_params": "收起参数",
        "ndi_port": "NDI 串口",
        "ndi_connect": "连接 NDI",
        "ndi_disconnect": "断开 NDI",
        "reg_title": "空间配准点对采集",
        "reg_unit": "Kabsch SVD · mm",
        "model_pts_title": "3D 模型虚拟标记点",
        "select_model_pts": "选择模型点",
        "em_pts_title": "NDI 电磁实测标记点",
        "em_pts_hint": "探头触碰后逐点记录",
        "rec_p1": "录 P1",
        "rec_p2": "录 P2",
        "rec_p3": "录 P3",
        "actual_pt": "实际点",
        "virtual_pt": "虚拟点",
        "run_reg": "执行刚体配准",
        "plan_title": "目标终点与支气管中心线规划",
        "plan_desc": "在左侧 3D 模型选定目标终点后生成支气管中心线航点",
        "select_endpoint": "选择导航终点",
        "run_pathplan": "生成规划路径",
        # Control Page
        "img_source": "图像来源",
        "seg_start": "开始分割",
        "seg_stop": "U-Net 分割中",
        "record_data": "记录数据",
        "record_active": "录制中",
        "virt_view": "虚拟视角 · VTK",
        "real_view": "实际视角 · 实机相机",
        "sim_cam_off": "MuJoCo 仿真模式\n真实内窥镜数据流已停用",
        "sim_standby_title": "MuJoCo 仿真模式",
        "sim_standby_sub": "真实内窥镜数据流已停用",
        "cam_not_started": "摄像头未启动",
        "motor_title": "电机位移",
        "motor_sub_mm": "目标 · mm",
        "motor_sub_ctrl": "目标 · 控制器单位",
        "motor_axis_hint": "左轴 Motor 1–6 · 右轴 Feed",
        "motor_fit": "适配曲线",
        "motor_prox_group": "近端段 · WIRE 1–3",
        "motor_dist_group": "远端段 · WIRE 4–6",
        "motor_feed_group": "进给 · 右轴",
        "motor_time_axis": "时间 (s)",
        "ctrl_params_toggle": "控制与仿真参数",
        "ctrl_params_sub": "控制方式 · 被动段柔顺性 · 图像辅助显示",
        "ctrl_mode": "手动控制输入方式",
        "ctrl_mode_ui": "双罗盘 UI 控制",
        "ctrl_mode_pad": "XInput 手柄",
        "gamepad_connect": "检测并连接手柄",
        "passive_group": "被动段柔顺性",
        "stiffness": "弯曲刚度",
        "stiffness_hint": "调小更易弯曲",
        "damping": "运动阻尼",
        "damping_hint": "调大可抑制摆动",
        "restore_defaults": "恢复默认",
        "img_aux_group": "图像辅助叠加",
        "cb_mask_debug": "Mask 调试",
        "cb_all_centroids": "所有红点",
        "cb_virtual_mask": "虚拟 Mask",
        # Navigation Page
        "nav_title": "自动导航",
        "nav_subtitle": "路径跟踪与运动控制",
        "nav_overview": "自动导航任务状态",
        "nav_speed": "实测进给速度",
        "nav_cte": "路径偏差 (CTE)",
        "nav_elapsed": "累计用时",
        "nav_open_target": "打开目标观察",
        "nav_close_target": "关闭观察",
        "nav_params": "运动控制参数",
        "nav_params_desc": "运行中可修改；按 Enter 或移开焦点提交数值。",
        "nav_controls": "导航操作",
        "nav_allow": "安全使能：允许自动导航执行",
        "nav_start": "▶ 启动导航",
        "nav_pause": "‖ 暂停",
        "nav_resume": "继续导航",
        "nav_stop": "■ 停止",
        "nav_capture": "VLA 示教数据采集",
        "nav_vla_hint": "点击胶囊切换录制通道",
        "nav_capture_expand": "采集目录与高级设置",
        "nav_save_dir": "保存目录",
        "nav_choose_dir": "选择目录…",
        "nav_vla_enable": "启用 VLA 采集",
        "nav_ep_start": "开始 Episode",
        "nav_ep_stop": "结束",
        # Sync Page
        "sync_title": "实机同步",
        "sync_subtitle": "连接机器人 · 跟随仿真 · 状态监测",
        "sync_pipeline": "HIL 数字孪生同步链路",
        "sync_conn_card": "控制器连接",
        "sync_ctrl_addr": "控制器地址",
        "sync_connect": "连接",
        "sync_disconnect": "断开",
        "sync_state_card": "实机跟随开关",
        "sync_start": "开启实机同步（六弯轴回零 · 导轨保持）",
        "sync_stop": "停止实机同步",
        "sync_global_stop": "停止实机同步",
        "sync_global_stop_bend": "停止弯曲标定",
        "sync_visual_card": "内窥镜视觉纠偏",
        "sync_visual_desc": "可选功能 · 展开后选择相机、查看画面及管理路线。",
        "sync_visual_expand": "展开视觉纠偏",
        "sync_advanced": "标定与七轴诊断",
        "sync_tab_cal": "当前标定",
        "sync_tab_diag": "七轴诊断",
        "sync_tab_new": "新建标定",
        # Bend Calibration Page
        "bend_title": "自由空间自动弯曲校准",
        "bend_subtitle": "选择精度，一键完成采集、校准与复测 · 目标阈值 RMS ≤ 3.00°",
        "bend_instruction": "请将两段置于自由空间。点击后实机会弯曲，导轨保持不动。",
        "bend_start": "开始自动校准",
        "bend_stop": "停止校准",
        "bend_stopping": "正在停止…",
        "bend_metric_base": "基准 RMS",
        "bend_metric_curr": "复测 RMS",
        "bend_metric_gain": "误差改善",
        "bend_settings": "校准参数设置",
        "bend_details": "详细结果与历史",
        "bend_history": "历史记录",
        "bend_folder": "数据目录",
        "bend_return": "仅弯曲回零",
        "bend_cov_title": "双段方向覆盖雷达",
        "bend_err_title": "各方向幅度误差对比 (°)",
        # Startup Dialog
        "startup_window_title": "BronchTwin · 选择运行环境",
        "startup_kicker": "BRONCHTWIN LAUNCHER",
        "startup_title": "支气管镜控制中心",
        "startup_subtitle": "请选择本次运行环境。仿真模式联动 MuJoCo 与原生 Blender；真实环境直连 NDI、MC 控制器与实体相机。",
        "startup_real_card": "真实环境\n\n连接 NDI 跟踪器、MC 控制器与实体内窥镜相机。",
        "startup_sim_card": "MuJoCo 仿真\n\n启用物理仿真与原生 Blender 场景，并支持实机跟随。",
        "startup_model": "仿真模型",
        "startup_exit": "退出",
        "startup_enter": "进入工作台",
        # Settings Dialog
        "set_window_title": "BronchTwin · 系统设置",
        "set_title": "系统设置",
        "set_subtitle": "语言切换、外观主题、视口显示与默认设备配置（即时生效）",
        "set_nav_general": "语言与外观",
        "set_nav_viewport": "视口与图表",
        "set_nav_hardware": "默认设备与路径",
        "set_lang_title": "界面语言 / Interface Language",
        "set_lang_desc": "无需重启软件，点击即可实时切换中英文工作台与专业术语",
        "set_theme_title": "工作台配色风格",
        "set_theme_clinical": "医疗精密白\nZeiss / Ion 临床风",
        "set_theme_titanium": "阳极氧化钛灰\nBraun / Leica 工程风",
        "set_scale_title": "界面字号密度",
        "set_scale_desc": "适配 1366p / 1080p / 2K 实验室显示器",
        "set_scale_compact": "紧凑",
        "set_scale_standard": "标准",
        "set_scale_large": "大号",
        "set_axes_title": "3D 视口显示世界坐标轴 (X/Y/Z)",
        "set_axes_desc": "在左侧解剖视图左下角保留 PyVista 原生世界坐标轴",
        "set_hud_title": "显示 3D 视口信息角标与弯角/接触力状态",
        "set_hud_desc": "在左侧 3D 视口显示图层控制及右下角弯角/接触力读数",
        "set_plot_len_title": "电机曲线历史点数",
        "set_plot_len_desc": "控制电机位移曲线保留的采样长度",
        "set_ip_label": "默认 Trio 控制器 IP",
        "set_com_label": "默认 NDI 串口",
        "set_dir_label": "录像与数据保存目录",
        "set_browse": "浏览…",
        "set_pref_path": "配置文件将自动保存至：",
        "set_reset": "恢复默认设置",
        "set_done": "完成",
        # Global status
        "status_ready": "系统就绪 · 双窗口架构（Qt 工作台 + 原生 Blender）",
    },
    "en": {
        # Window & Top Bar
        "app_title": "BronchTwin · Continuum Bronchoscope Workbench",
        "brand_badge": "WORKBENCH",
        "sim_running": "MuJoCo Live",
        "sim_standby": "Sim Standby",
        "real_mode": "Hardware Mode",
        "breath_on": "Breath: ON",
        "breath_off": "Breath: OFF",
        "sim_reset": "Reset Sim",
        "ct_builder_btn": "CT 3D Model",
        "ct_builder_tip": "Reconstruct simulation-ready 3D airway & centerline models from Lung CT scans",
        "ct_from_scan_btn": "Build from CT…",
        "settings_tooltip": "System Settings (Language / Theme / Viewport / Hardware)",
        "lang_badge": "EN",
        # Tabs
        "tab_calibration": "Calibration",
        "tab_control": "Control",
        "tab_navigation": "Auto Nav",
        "tab_sync": "Real Sync",
        "tab_bend": "Bend Cal",
        # 3D Viewport HUD
        "vp_title": "3D Anatomy & Path",
        "vp_branch_default": "Airway Tree",
        "vp_branch_tracking": "Tracking Path",
        "vp_layer_lung": "Lung",
        "vp_layer_path": "Path",
        "vp_layer_marks": "Markers",
        "vp_reset_tip": "Reset 3D Camera",
        "hud_prox": "Prox",
        "hud_dist": "Dist",
        "hud_contact": "Contact",
        # Calibration Page
        "step_1": "NDI Link",
        "step_2": "Rigid Registration",
        "step_3": "Target & Path Plan",
        "sim_env_title": "Simulation & Breathing",
        "breath_enable": "Enable Respiratory Motion",
        "expand_params": "Breathing Params",
        "collapse_params": "Hide Params",
        "ndi_port": "NDI Port",
        "ndi_connect": "Connect NDI",
        "ndi_disconnect": "Disconnect NDI",
        "reg_title": "Spatial Registration Landmarks",
        "reg_unit": "Kabsch SVD · mm",
        "model_pts_title": "3D Model Landmarks",
        "select_model_pts": "Pick Model Points",
        "em_pts_title": "NDI EM Landmarks",
        "em_pts_hint": "Capture per point",
        "rec_p1": "Cap P1",
        "rec_p2": "Cap P2",
        "rec_p3": "Cap P3",
        "actual_pt": "Actual",
        "virtual_pt": "Virtual",
        "run_reg": "Compute Registration",
        "plan_title": "Target Selection & Centerline Planning",
        "plan_desc": "Pick a distal airway target in the 3D view, then generate centerline waypoints",
        "select_endpoint": "Select Target",
        "run_pathplan": "Plan Path",
        # Control Page
        "img_source": "Camera Source",
        "seg_start": "Start Seg",
        "seg_stop": "U-Net Active",
        "record_data": "Record Data",
        "record_active": "Recording",
        "virt_view": "Virtual Scope · VTK",
        "real_view": "Live Scope · Camera",
        "sim_cam_off": "MuJoCo Simulation Mode\nPhysical endoscope stream disabled",
        "sim_standby_title": "MuJoCo Simulation Mode",
        "sim_standby_sub": "Physical endoscope stream disabled",
        "cam_not_started": "Camera Idle",
        "motor_title": "Motor Displacement",
        "motor_sub_mm": "Target · mm",
        "motor_sub_ctrl": "Target · ctrl units",
        "motor_axis_hint": "Left: Motor 1–6 · Right: Feed",
        "motor_fit": "Auto Fit",
        "motor_prox_group": "PROXIMAL · WIRE 1–3",
        "motor_dist_group": "DISTAL · WIRE 4–6",
        "motor_feed_group": "FEED · RIGHT",
        "motor_time_axis": "Time (s)",
        "ctrl_params_toggle": "Control && Simulation Parameters",
        "ctrl_params_sub": "Input Mode · Passive Compliance · Overlays",
        "ctrl_mode": "Manual Input Mode",
        "ctrl_mode_ui": "Dual-Compass UI",
        "ctrl_mode_pad": "XInput Gamepad",
        "gamepad_connect": "Detect Gamepad",
        "passive_group": "Passive Compliance",
        "stiffness": "Bend Stiffness",
        "stiffness_hint": "Lower bends easier",
        "damping": "Motion Damping",
        "damping_hint": "Higher damps sway",
        "restore_defaults": "Restore Defaults",
        "img_aux_group": "Image Overlay Options",
        "cb_mask_debug": "Mask Debug",
        "cb_all_centroids": "All Centroids",
        "cb_virtual_mask": "Virtual Mask",
        # Navigation Page
        "nav_title": "Autonomous Navigation",
        "nav_subtitle": "Centerline Tracking & Motion Control",
        "nav_overview": "Autonomous Navigation Status",
        "nav_speed": "Feed Speed",
        "nav_cte": "Path Error (CTE)",
        "nav_elapsed": "Elapsed Time",
        "nav_open_target": "Open Target View",
        "nav_close_target": "Close View",
        "nav_params": "Motion Control Parameters",
        "nav_params_desc": "Editable during flight; press Enter or unfocus to commit.",
        "nav_controls": "Navigation Control",
        "nav_allow": "Safety Arm: Allow Autonomous Navigation",
        "nav_start": "▶ Start Nav",
        "nav_pause": "‖ Pause",
        "nav_resume": "Resume",
        "nav_stop": "■ Stop",
        "nav_capture": "VLA Dataset Capture",
        "nav_vla_hint": "Click chips to toggle channels",
        "nav_capture_expand": "Output Path & Capture Settings",
        "nav_save_dir": "Output Directory",
        "nav_choose_dir": "Browse…",
        "nav_vla_enable": "Enable VLA Recording",
        "nav_ep_start": "Start Episode",
        "nav_ep_stop": "End",
        # Sync Page
        "sync_title": "Real-Robot Sync",
        "sync_subtitle": "Hardware Link · Simulation Follow · 7-Axis Diagnostics",
        "sync_pipeline": "HIL Digital-Twin Sync Pipeline",
        "sync_conn_card": "Controller Connection",
        "sync_ctrl_addr": "Controller IP",
        "sync_connect": "Connect",
        "sync_disconnect": "Disconnect",
        "sync_state_card": "Real-Robot Follow Switch",
        "sync_start": "Enable Real Sync (Zero Bends · Hold Rail)",
        "sync_stop": "Stop Real Sync",
        "sync_global_stop": "Stop Real Sync",
        "sync_global_stop_bend": "Stop Bend Cal",
        "sync_visual_card": "Endoscope Visual Servoing",
        "sync_visual_desc": "Optional · Expand to configure camera, preview, and routes.",
        "sync_visual_expand": "Expand Visual Servo",
        "sync_advanced": "Calibration & 7-Axis Diagnostics",
        "sync_tab_cal": "Active Profile",
        "sync_tab_diag": "7-Axis Diagnostics",
        "sync_tab_new": "New Profile",
        # Bend Calibration Page
        "bend_title": "Free-Space Auto Bend Calibration",
        "bend_subtitle": "Select angular density for capture, fit, and verification · Target RMS ≤ 3.00°",
        "bend_instruction": "Keep both sections in free space. Bending runs automatically while the rail stays stationary.",
        "bend_start": "Start Auto Calibration",
        "bend_stop": "Stop Calibration",
        "bend_stopping": "Stopping…",
        "bend_metric_base": "Baseline RMS",
        "bend_metric_curr": "Verify RMS",
        "bend_metric_gain": "Improvement",
        "bend_settings": "Calibration Settings",
        "bend_details": "Detailed Results & History",
        "bend_history": "Open History",
        "bend_folder": "Open Folder",
        "bend_return": "Zero Bends Only",
        "bend_cov_title": "Dual-Section Coverage Radar",
        "bend_err_title": "Directional Magnitude Error (°)",
        # Startup Dialog
        "startup_window_title": "BronchTwin · Select Operating Mode",
        "startup_kicker": "BRONCHTWIN LAUNCHER",
        "startup_title": "BronchTwin Control Center",
        "startup_subtitle": "Select an operating environment. Simulation pairs MuJoCo with native Blender; Hardware connects NDI, Trio controller, and live scope.",
        "startup_real_card": "Hardware Mode\n\nConnect NDI tracker, Trio motion controller, and live endoscope.",
        "startup_sim_card": "MuJoCo Simulation\n\nRun physics simulation with native Blender and optional hardware follow.",
        "startup_model": "Simulation Model",
        "startup_exit": "Exit",
        "startup_enter": "Launch Workbench",
        # Settings Dialog
        "set_window_title": "BronchTwin · System Settings",
        "set_title": "System Settings",
        "set_subtitle": "Language, visual theme, viewport overlays, and default hardware settings (instant apply)",
        "set_nav_general": "Language & Theme",
        "set_nav_viewport": "Viewport & Plot",
        "set_nav_hardware": "Hardware & Paths",
        "set_lang_title": "Interface Language / 界面语言",
        "set_lang_desc": "Instant hot-switch between Simplified Chinese and English without restarting",
        "set_theme_title": "Workbench Color Theme",
        "set_theme_clinical": "Clinical Precision Light\nZeiss / Ion Aesthetic",
        "set_theme_titanium": "Anodized Titanium Gray\nBraun / Leica Aesthetic",
        "set_scale_title": "Typography Density",
        "set_scale_desc": "Optimized for 1366p, 1080p, and 2K clinical displays",
        "set_scale_compact": "Compact",
        "set_scale_standard": "Standard",
        "set_scale_large": "Large",
        "set_axes_title": "Show 3D World Coordinate Axes (X/Y/Z)",
        "set_axes_desc": "Keep PyVista native world axes triad in bottom-left of 3D viewport",
        "set_hud_title": "Show 3D Viewport Corner HUD (Angles & Contact)",
        "set_hud_desc": "Display layer controls and proximal/distal angles & contact force pill",
        "set_plot_len_title": "Motor Plot History Buffer",
        "set_plot_len_desc": "Number of time-series samples retained on the motor displacement chart",
        "set_ip_label": "Default Trio Controller IP",
        "set_com_label": "Default NDI Serial Port",
        "set_dir_label": "Recording & Dataset Directory",
        "set_browse": "Browse…",
        "set_pref_path": "Preferences saved automatically to:",
        "set_reset": "Restore Defaults",
        "set_done": "Done",
        # Global status
        "status_ready": "System Ready · Dual-Window Mode (Qt Workbench + Native Blender)",
    },
}


class WorkbenchPreferences(QtCore.QObject):
    """Singleton-like observable preference store for the Qt workbench."""

    changed = QtCore.pyqtSignal(dict)
    language_changed = QtCore.pyqtSignal(str)
    theme_changed = QtCore.pyqtSignal(str, str)

    def __init__(self, path: Path = PREFERENCES_PATH):
        super().__init__()
        self.path = Path(path)
        self.data = dict(DEFAULT_PREFERENCES)
        self.load()

    def load(self) -> dict:
        self.data = dict(DEFAULT_PREFERENCES)
        try:
            if self.path.is_file():
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    for key, default in DEFAULT_PREFERENCES.items():
                        if key in loaded and isinstance(loaded[key], type(default)):
                            self.data[key] = loaded[key]
        except Exception:
            pass
        if self.data["language"] not in STRINGS:
            self.data["language"] = "zh"
        if self.data["theme"] not in ("clinical", "titanium"):
            self.data["theme"] = "clinical"
        if self.data["font_scale"] not in ("compact", "standard", "large"):
            self.data["font_scale"] = "standard"
        return dict(self.data)

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    @property
    def language(self) -> str:
        return self.data["language"]

    @property
    def theme(self) -> str:
        return self.data["theme"]

    @property
    def font_scale(self) -> str:
        return self.data["font_scale"]

    def tr(self, key: str, fallback: str | None = None) -> str:
        lang_map = STRINGS.get(self.language, STRINGS["zh"])
        if key in lang_map:
            return lang_map[key]
        if key in STRINGS["zh"]:
            return STRINGS["zh"][key]
        return fallback if fallback is not None else key

    def update(self, *, persist: bool = True, **kwargs) -> None:
        old_lang = self.data["language"]
        old_theme = self.data["theme"]
        old_scale = self.data["font_scale"]
        changed = False
        for key, value in kwargs.items():
            if key in self.data and self.data[key] != value:
                self.data[key] = value
                changed = True
        if not changed:
            return
        if persist:
            self.save()
        if self.data["theme"] != old_theme or self.data["font_scale"] != old_scale:
            self.theme_changed.emit(self.data["theme"], self.data["font_scale"])
        if self.data["language"] != old_lang:
            self.language_changed.emit(self.data["language"])
        self.changed.emit(dict(self.data))

    def reset_defaults(self, *, persist: bool = True) -> None:
        self.update(persist=persist, **DEFAULT_PREFERENCES)


_PREFS: WorkbenchPreferences | None = None


def get_preferences() -> WorkbenchPreferences:
    global _PREFS
    if _PREFS is None:
        _PREFS = WorkbenchPreferences()
    return _PREFS


def tr(key: str, fallback: str | None = None) -> str:
    return get_preferences().tr(key, fallback)
