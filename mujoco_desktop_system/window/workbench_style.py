"""1:1 Clinical Precision & Anodized Titanium QSS design system (v2 exact match).

Two curated light hardware themes matching bronchtwin_ui_redesign_v2.html:
  - ``clinical`` : Medical Ceramic White + Precision Cobalt Blue (#135BEC)
  - ``titanium`` : Anodized Titanium Gray + Steel Cyan (#0E7490)
"""
from __future__ import annotations

from pathlib import Path
import os
from PyQt5.QtCore import QEvent, QObject, QPointF, QSize, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QGuiApplication, QIcon, QImage, QPainter, QPainterPath, QPalette, QPen, QPixmap

THEMES: dict[str, dict[str, str]] = {
    "clinical": {
        "bg": "#ECEFF4",
        "chrome": "#F8FAFC",
        "surface": "#FFFFFF",
        "well": "#F4F6FA",
        "hover": "#EBF0F7",
        "pressed": "#DCE6F4",
        "border": "#D7DFEA",
        "border_hi": "#BCC8D9",
        "text": "#121D2B",
        "text_2": "#4D5E73",
        "text_3": "#8393A7",
        "accent": "#135BEC",
        "accent_hover": "#0F4BC7",
        "accent_press": "#0C3EA6",
        "accent_soft": "#EBF2FF",
        "accent_line": "#A9C6FF",
        "teal": "#0D9488",
        "teal_soft": "#E6F7F5",
        "teal_line": "#99E2D8",
        "ok": "#059669",
        "ok_soft": "#E8F8F2",
        "ok_line": "#A7E7CE",
        "warn": "#D97706",
        "warn_soft": "#FEF6E7",
        "warn_line": "#FCD694",
        "err": "#DC2626",
        "err_soft": "#FEF2F2",
        "err_line": "#FECACA",
        "seg_track": "#E3E8F0",
        "vp_bg": "#0D1219",
        "vp_border": "#243041",
    },
    "titanium": {
        "bg": "#E2E5EA",
        "chrome": "#ECEEF2",
        "surface": "#F7F8FA",
        "well": "#EBEEF3",
        "hover": "#E1E5EC",
        "pressed": "#D4DAE4",
        "border": "#C9D0DB",
        "border_hi": "#AEB7C5",
        "text": "#161A20",
        "text_2": "#4B5361",
        "text_3": "#7A8394",
        "accent": "#0E7490",
        "accent_hover": "#0B5F76",
        "accent_press": "#084D60",
        "accent_soft": "#E3F3F7",
        "accent_line": "#97D2E1",
        "teal": "#EA580C",
        "teal_soft": "#FFF1E6",
        "teal_line": "#FDBA8C",
        "ok": "#15803D",
        "ok_soft": "#E7F7ED",
        "ok_line": "#A7DFBC",
        "warn": "#C2410C",
        "warn_soft": "#FFF2EB",
        "warn_line": "#FDB896",
        "err": "#C81E1E",
        "err_soft": "#FDECEC",
        "err_line": "#F9BABA",
        "seg_track": "#D6DAE2",
        "vp_bg": "#101318",
        "vp_border": "#2B313C",
    },
}

FONT_SCALES = {
    "compact": 14,
    "standard": 15,
    "large": 16,
}

_CURRENT_UI_SCALE: float = 1.0
_ARROW_ICON_CACHE: dict[str, dict[str, str]] = {}
_APP_ICON_CACHE: tuple[int, QIcon] | None = None
_WIN32_HICON_CACHE: tuple[int, int] | None = None
_ICON_FILTER_REF = None
APP_USER_MODEL_ID = "BronchTwin.Workbench.App"
_AUMID_SET = False


def app_icon_ico_path() -> Path:
    """Return canonical path to the multi-size Windows .ico asset."""
    return Path(__file__).resolve().parents[1] / "desktop_launcher" / "app.ico"


def set_windows_app_user_model_id() -> None:
    """Ensure Windows Taskbar groups Python GUI windows under BronchTwin instead of python.exe."""
    global _AUMID_SET
    if _AUMID_SET or os.name != "nt":
        return
    _AUMID_SET = True
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except Exception:
        pass


def get_application_icon() -> QIcon:
    """Return multi-DPI QIcon (16px..256px) for window title bars, dialogs, and taskbars."""
    global _APP_ICON_CACHE
    app = QGuiApplication.instance()
    app_key = id(app) if app is not None else 0
    if _APP_ICON_CACHE is not None and _APP_ICON_CACHE[0] == app_key and not _APP_ICON_CACHE[1].isNull():
        return _APP_ICON_CACHE[1]

    ico = app_icon_ico_path()
    icon = QIcon(str(ico)) if ico.is_file() else QIcon()
    try:
        from mujoco_desktop_system.desktop_launcher.make_icon import ICON_SIZES, render_bronchtwin_icon_qimage
        for sz in ICON_SIZES:
            qimg = render_bronchtwin_icon_qimage(sz)
            icon.addPixmap(QPixmap.fromImage(qimg))
    except Exception:
        pass

    if app is not None and not icon.isNull():
        _APP_ICON_CACHE = (app_key, icon)
    return icon


def _set_win32_window_relaunch_properties(hwnd: int, ico_path: Path) -> None:
    """Set Windows 10/11 IPropertyStore RelaunchIconResource & AppUserModel.ID on HWND."""
    import ctypes
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class PROPERTYKEY(ctypes.Structure):
        _fields_ = [("fmtid", GUID), ("pid", wintypes.DWORD)]

    class PROPVARIANT(ctypes.Structure):
        _fields_ = [
            ("vt", wintypes.USHORT),
            ("wReserved1", wintypes.WORD),
            ("wReserved2", wintypes.WORD),
            ("wReserved3", wintypes.WORD),
            ("pwszVal", wintypes.LPWSTR),
            ("_pad", ctypes.c_void_p),
        ]

    # {886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99} -> IID_IPropertyStore
    iid_store = GUID(
        0x886D8EEB, 0x8CF2, 0x4446,
        (ctypes.c_ubyte * 8)(0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99),
    )
    # {9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3} -> System.AppUserModel.*
    fmt_appmodel = GUID(
        0x9F4C2855, 0x9F79, 0x4B39,
        (ctypes.c_ubyte * 8)(0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3),
    )
    pkey_id = PROPERTYKEY(fmt_appmodel, 5)             # System.AppUserModel.ID
    pkey_icon = PROPERTYKEY(fmt_appmodel, 3)           # System.AppUserModel.RelaunchIconResource
    pkey_display = PROPERTYKEY(fmt_appmodel, 4)        # System.AppUserModel.RelaunchDisplayNameResource
    pkey_cmd = PROPERTYKEY(fmt_appmodel, 2)            # System.AppUserModel.RelaunchCommand

    shell32 = ctypes.windll.shell32
    fn_get_store = shell32.SHGetPropertyStoreForWindow
    fn_get_store.argtypes = [wintypes.HWND, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    fn_get_store.restype = ctypes.c_long

    store_ptr = ctypes.c_void_p()
    hr = fn_get_store(wintypes.HWND(hwnd), ctypes.byref(iid_store), ctypes.byref(store_ptr))
    if hr != 0 or not store_ptr.value:
        return

    vtable = ctypes.cast(
        ctypes.cast(store_ptr, ctypes.POINTER(ctypes.c_void_p))[0],
        ctypes.POINTER(ctypes.c_void_p),
    )
    SetValueProto = ctypes.WINFUNCTYPE(
        ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(PROPERTYKEY), ctypes.POINTER(PROPVARIANT)
    )
    CommitProto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)
    ReleaseProto = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)

    set_val = SetValueProto(vtable[6])
    commit = CommitProto(vtable[7])
    release = ReleaseProto(vtable[2])

    try:
        exe_candidate = ico_path.parents[2] / "BronchTwin.exe"
        icon_res = f"{ico_path.resolve()},0"
        relaunch_cmd = f'"{exe_candidate.resolve()}"' if exe_candidate.is_file() else f'"{ico_path.resolve()}"'

        for key, text in (
            (pkey_id, APP_USER_MODEL_ID),
            (pkey_icon, icon_res),
            (pkey_display, "BronchTwin"),
            (pkey_cmd, relaunch_cmd),
        ):
            pv = PROPVARIANT()
            pv.vt = 31  # VT_LPWSTR
            pv.pwszVal = text
            set_val(store_ptr, ctypes.byref(key), ctypes.byref(pv))
        commit(store_ptr)
    finally:
        release(store_ptr)


def apply_native_window_icon(widget) -> None:
    """Apply multi-size QIcon, Win32 WM_SETICON, Class HICON, and Windows 11 Taskbar PropertyStore."""
    global _WIN32_HICON_CACHE
    if widget is None:
        return
    try:
        if not widget.isWindow():
            return
    except RuntimeError:
        return

    set_windows_app_user_model_id()
    if widget.windowIcon().isNull():
        icon = get_application_icon()
        if not icon.isNull():
            widget.setWindowIcon(icon)
    if (
        os.name != "nt"
        or os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen"
        or not widget.testAttribute(Qt.WA_WState_Created)
    ):
        return
    ico = app_icon_ico_path()
    if not ico.is_file():
        return
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        if _WIN32_HICON_CACHE is None:
            cx_sm = max(16, int(user32.GetSystemMetrics(49)))  # SM_CXSMICON
            cy_sm = max(16, int(user32.GetSystemMetrics(50)))  # SM_CYSMICON
            cx_lg = max(32, int(user32.GetSystemMetrics(11)))  # SM_CXICON
            cy_lg = max(32, int(user32.GetSystemMetrics(12)))  # SM_CYICON
            user32.LoadImageW.argtypes = [
                wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                ctypes.c_int, ctypes.c_int, wintypes.UINT,
            ]
            user32.LoadImageW.restype = wintypes.HANDLE
            h_small = user32.LoadImageW(None, str(ico.resolve()), 1, cx_sm, cy_sm, 0x00000010)
            h_big = user32.LoadImageW(None, str(ico.resolve()), 1, cx_lg, cy_lg, 0x00000010)
            _WIN32_HICON_CACHE = (int(h_small or 0), int(h_big or 0))

        hwnd = int(widget.winId())
        if not hwnd:
            return
        _set_win32_window_relaunch_properties(hwnd, ico)

        h_small, h_big = _WIN32_HICON_CACHE
        user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.SendMessageW.restype = wintypes.LPARAM
        set_class_long = getattr(user32, "SetClassLongPtrW", None)
        if set_class_long is not None:
            set_class_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
            set_class_long.restype = ctypes.c_size_t
            if h_big:
                set_class_long(wintypes.HWND(hwnd), -14, h_big)    # GCLP_HICON
            if h_small:
                set_class_long(wintypes.HWND(hwnd), -34, h_small)  # GCLP_HICONSM
        if h_big:
            user32.SendMessageW(wintypes.HWND(hwnd), 0x0080, 1, h_big)
        if h_small:
            user32.SendMessageW(wintypes.HWND(hwnd), 0x0080, 0, h_small)
    except Exception:
        pass


class _WindowIconEventFilter(QObject):
    """Ensure every top-level Qt window retains its native Win32/Taskbar icon after QPA show/resize."""

    def eventFilter(self, obj, event):
        etype = event.type()
        if etype in (QEvent.Show, QEvent.WindowIconChange, QEvent.ApplicationWindowIconChange) and hasattr(obj, "isWindow"):
            try:
                if obj.isWindow():
                    apply_native_window_icon(obj)
                    if etype == QEvent.Show:
                        QTimer.singleShot(0, lambda w=obj: apply_native_window_icon(w))
                        QTimer.singleShot(120, lambda w=obj: apply_native_window_icon(w))
            except RuntimeError:
                pass
        return False


def _draw_chevron_png(path: Path, direction: str, color_hex: str) -> str:
    """Render a crisp 32x20 high-DPI antialiased chevron PNG for SpinBox / ComboBox."""
    w, h = 32, 20
    img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(color_hex), 3.1, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    ch = QPainterPath()
    if direction == "up":
        ch.moveTo(QPointF(9.0, 13.5))
        ch.lineTo(QPointF(16.0, 6.5))
        ch.lineTo(QPointF(23.0, 13.5))
    else:
        ch.moveTo(QPointF(9.0, 6.5))
        ch.lineTo(QPointF(16.0, 13.5))
        ch.lineTo(QPointF(23.0, 6.5))
    p.drawPath(ch)
    p.end()
    img.save(str(path), "PNG")
    return path.as_posix()


def ensure_control_arrow_icons(theme: str = "clinical") -> dict[str, str]:
    """Generate and cache crisp PNG arrow icons so SpinBox/ComboBox arrows are always visible."""
    key = theme if theme in THEMES else "clinical"
    cached = _ARROW_ICON_CACHE.get(key)
    if cached and all(Path(p).is_file() for p in cached.values()):
        return cached
    t = THEMES[key]
    icon_dir = Path(__file__).resolve().parents[2] / "config" / "ui_icons"
    icon_dir.mkdir(parents=True, exist_ok=True)
    icons = {
        "up": _draw_chevron_png(icon_dir / f"spin_up_{key}.png", "up", t["text_2"]),
        "down": _draw_chevron_png(icon_dir / f"spin_down_{key}.png", "down", t["text_2"]),
        "up_hover": _draw_chevron_png(icon_dir / f"spin_up_hover_{key}.png", "up", t["accent"]),
        "down_hover": _draw_chevron_png(icon_dir / f"spin_down_hover_{key}.png", "down", t["accent"]),
        "up_dis": _draw_chevron_png(icon_dir / f"spin_up_dis_{key}.png", "up", t["text_3"]),
        "down_dis": _draw_chevron_png(icon_dir / f"spin_down_dis_{key}.png", "down", t["text_3"]),
    }
    _ARROW_ICON_CACHE[key] = icons
    return icons


def build_spin_combo_subcontrols_qss(theme: str, ui_scale: float = 1.0, prefix: str = "") -> str:
    """Explicit QSpinBox / QDoubleSpinBox / QComboBox button & arrow subcontrols."""
    t = get_theme_tokens(theme)
    icons = ensure_control_arrow_icons(theme)
    s = max(0.88, min(1.60, float(ui_scale)))

    def sc(v: float, lo: int = 1) -> int:
        return max(lo, int(round(v * s)))

    rad = sc(6, 5)
    btn_w = sc(22, 20)
    drop_w = sc(25, 22)
    aw = sc(11, 10)
    ah = sc(7, 6)
    p = prefix
    return f"""
    {p}QSpinBox, {p}QDoubleSpinBox, {p}QDateTimeEdit {{
        padding-right: {btn_w + sc(6, 5)}px;
    }}
    {p}QComboBox {{
        padding-right: {drop_w + sc(6, 5)}px;
    }}
    {p}QSpinBox::up-button, {p}QDoubleSpinBox::up-button, {p}QDateTimeEdit::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: {btn_w}px;
        border: none;
        border-left: 1px solid {t['border']};
        border-bottom: 1px solid {t['border']};
        border-top-right-radius: {rad}px;
        background: {t['well']};
        margin: 1px 1px 0px 0px;
    }}
    {p}QSpinBox::down-button, {p}QDoubleSpinBox::down-button, {p}QDateTimeEdit::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: {btn_w}px;
        border: none;
        border-left: 1px solid {t['border']};
        border-bottom-right-radius: {rad}px;
        background: {t['well']};
        margin: 0px 1px 1px 0px;
    }}
    {p}QSpinBox::up-button:hover, {p}QDoubleSpinBox::up-button:hover,
    {p}QSpinBox::down-button:hover, {p}QDoubleSpinBox::down-button:hover {{
        background: {t['accent_soft']};
    }}
    {p}QSpinBox::up-button:pressed, {p}QDoubleSpinBox::up-button:pressed,
    {p}QSpinBox::down-button:pressed, {p}QDoubleSpinBox::down-button:pressed {{
        background: {t['pressed']};
    }}
    {p}QSpinBox::up-arrow, {p}QDoubleSpinBox::up-arrow, {p}QDateTimeEdit::up-arrow {{
        image: url("{icons['up']}");
        width: {aw}px;
        height: {ah}px;
    }}
    {p}QSpinBox::up-arrow:hover, {p}QDoubleSpinBox::up-arrow:hover {{
        image: url("{icons['up_hover']}");
    }}
    {p}QSpinBox::up-arrow:disabled, {p}QSpinBox::up-arrow:off,
    {p}QDoubleSpinBox::up-arrow:disabled, {p}QDoubleSpinBox::up-arrow:off {{
        image: url("{icons['up_dis']}");
    }}
    {p}QSpinBox::down-arrow, {p}QDoubleSpinBox::down-arrow, {p}QDateTimeEdit::down-arrow {{
        image: url("{icons['down']}");
        width: {aw}px;
        height: {ah}px;
    }}
    {p}QSpinBox::down-arrow:hover, {p}QDoubleSpinBox::down-arrow:hover {{
        image: url("{icons['down_hover']}");
    }}
    {p}QSpinBox::down-arrow:disabled, {p}QSpinBox::down-arrow:off,
    {p}QDoubleSpinBox::down-arrow:disabled, {p}QDoubleSpinBox::down-arrow:off {{
        image: url("{icons['down_dis']}");
    }}
    {p}QComboBox::drop-down {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: {drop_w}px;
        border: none;
        border-left: 1px solid {t['border']};
        border-top-right-radius: {rad}px;
        border-bottom-right-radius: {rad}px;
        background: {t['well']};
        margin: 1px 1px 1px 0px;
    }}
    {p}QComboBox::drop-down:hover {{
        background: {t['accent_soft']};
    }}
    {p}QComboBox::down-arrow {{
        image: url("{icons['down']}");
        width: {aw + 1}px;
        height: {ah + 1}px;
    }}
    {p}QComboBox::down-arrow:hover {{
        image: url("{icons['down_hover']}");
    }}
    {p}QComboBox::down-arrow:disabled {{
        image: url("{icons['down_dis']}");
    }}
    """


def get_ui_scale() -> float:
    return _CURRENT_UI_SCALE


def compute_ui_scale(width: int, height: int) -> float:
    """Compute smooth responsive UI scale factor relative to the 1600x1000 reference."""
    if width <= 0 or height <= 0:
        return 1.0
    geom = min(width / 1600.0, height / 1000.0)
    damped = geom ** 0.85
    quantized = round(damped * 25.0) / 25.0
    return max(0.92, min(1.56, quantized))


def get_theme_tokens(theme: str = "clinical") -> dict[str, str]:
    return THEMES.get(theme, THEMES["clinical"])


def build_workbench_qss(
    theme: str = "clinical",
    font_scale: str = "standard",
    ui_scale: float = 1.0,
) -> str:
    t = get_theme_tokens(theme)
    s = max(0.88, min(1.65, float(ui_scale)))

    def sc(v: float, lo: int = 1) -> int:
        return max(lo, int(round(v * s)))

    base = max(14, int(round(FONT_SCALES.get(font_scale, 15) * s)))
    small = max(12, base - sc(2, 2))
    label_px = max(13, base - 1)
    section_px = base + sc(1, 1)
    title_px = base + sc(4, 3)
    hero_px = base + sc(11, 9)
    btn_h = sc(24, 22)
    btn_py = sc(5, 4)
    btn_px = sc(13, 10)
    rad_sm = sc(6, 5)
    rad_md = sc(9, 8)
    rad_lg = sc(11, 10)
    chk_sz = sc(16, 15)
    sb_w = sc(8, 7)
    prog_h = sc(8, 7)
    groove_h = sc(5, 4)
    handle_w = sc(15, 14)
    status_h = sc(40, 36)
    return f"""
    QWidget {{
        font-family: "Microsoft YaHei UI", "Segoe UI";
        font-size: {base}px;
        color: {t['text']};
        selection-background-color: {t['accent']};
        selection-color: #FFFFFF;
    }}
    QMainWindow, QDialog {{ background: {t['bg']}; }}
    QLabel {{ background: transparent; }}
    QLabel:disabled {{ color: {t['text_3']}; }}

    /* ── Typography hierarchy ──────────────────────────────────── */
    QLabel#heroKicker {{
        font-size: {sc(11, 10)}px;
        font-weight: 800;
        color: {t['accent']};
        letter-spacing: 1px;
    }}
    QLabel#heroTitle {{ font-size: {hero_px}px; font-weight: 700; color: {t['text']}; }}
    QLabel#heroSubtitle {{ font-size: {label_px}px; color: {t['text_2']}; }}
    QLabel#pageTitle {{ font-size: {title_px}px; font-weight: 700; color: {t['text']}; }}
    QLabel#sectionTitle, QLabel#viewportTitle {{
        font-size: {section_px}px; font-weight: 700; color: {t['text']};
    }}
    QLabel#fieldLabel {{ font-size: {label_px}px; font-weight: 700; color: {t['text_2']}; }}
    QLabel#fieldUnit {{ font-size: {small}px; color: {t['text_3']}; }}
    QLabel#parameterValue {{
        font-family: "Consolas", "Microsoft YaHei UI";
        font-size: {label_px}px;
        font-weight: 600;
        color: {t['text']};
    }}
    QLabel#pointTag {{
        font-family: "Consolas", "Microsoft YaHei UI";
        font-size: {label_px}px;
        font-weight: 700;
        color: {t['accent']};
    }}
    QLabel#parameterHint {{ font-size: {small}px; color: {t['text_3']}; }}
    QLabel#quietStatus {{
        font-size: {small}px; color: {t['text_2']};
        padding: 2px 0; background: transparent;
    }}
    QLabel#statusPill {{
        padding: {sc(4, 3)}px {sc(10, 8)}px;
        border: 1px solid {t['border']};
        border-radius: {sc(12, 10)}px;
        background: {t['well']};
        color: {t['text_2']};
        font-size: {small}px;
        font-weight: 700;
    }}
    QLabel#statusPill[state="ok"] {{
        background: {t['ok_soft']};
        border-color: {t['ok_line']};
        color: {t['ok']};
    }}
    QLabel#statusPill[state="accent"] {{
        background: {t['accent_soft']};
        border-color: {t['accent_line']};
        color: {t['accent']};
    }}
    QLabel#statusPill[state="warn"] {{
        background: {t['warn_soft']};
        border-color: {t['warn_line']};
        color: {t['warn']};
    }}
    QLabel#statusPill[state="err"] {{
        background: {t['err_soft']};
        border-color: {t['err_line']};
        color: {t['err']};
    }}

    /* ── Top Instrument Bar & Centered Segmented Pill Track ───── */
    QToolBar#instrumentTopBar {{
        background: {t['surface']};
        border: none;
        border-bottom: 1px solid {t['border']};
        padding: {sc(5, 4)}px {sc(12, 10)}px;
        spacing: 0px;
    }}
    QFrame#hwLinkStrip {{
        background: {t['well']};
        border: 1px solid {t['border']};
        border-radius: {rad_sm}px;
    }}
    QLabel#hwLinkText {{
        font-family: "Consolas", "Microsoft YaHei UI";
        font-size: {sc(11, 11)}px;
        color: {t['text_2']};
    }}
    QFrame#segmentedTrack {{
        background: {t['seg_track']};
        border: 1px solid {t['border']};
        border-radius: {rad_md}px;
    }}
    QPushButton#segNavBtn {{
        min-height: {btn_h}px;
        padding: {sc(4, 3)}px {sc(12, 10)}px;
        border: 1px solid transparent;
        border-radius: {rad_sm}px;
        background: transparent;
        color: {t['text_2']};
        font-size: {label_px}px;
        font-weight: 600;
    }}
    QPushButton#segNavBtn:hover {{
        color: {t['text']};
        background: rgba(255, 255, 255, 110);
    }}
    QPushButton#segNavBtn:checked {{
        background: {t['surface']};
        color: {t['accent']};
        border: 1px solid {t['border']};
        font-weight: 700;
    }}
    QPushButton#settingsButton {{
        min-height: {sc(26, 24)}px;
        padding: {sc(3, 2)}px {sc(9, 8)}px;
        border: 1px solid {t['border_hi']};
        border-radius: {sc(7, 6)}px;
        background: {t['surface']};
        color: {t['text']};
        font-size: {small}px;
        font-weight: 700;
    }}
    QPushButton#settingsButton:hover {{
        background: {t['accent_soft']};
        border-color: {t['accent']};
        color: {t['accent']};
    }}

    /* ── 3D Optical Viewport Outer Shell & Inner Bezel ─────────── */
    QWidget#anatomyShell {{
        background: {t['bg']};
    }}
    QFrame#anatomyFrame {{
        background: #FFFFFF;
        border: 1px solid {t['border_hi']};
        border-radius: {rad_lg}px;
    }}

    /* ── Elevated Cards & Recessed Wells ───────────────────────── */
    QFrame#glassCard, QFrame#toolbarCard, QFrame#viewportCard,
    QFrame#parameterCard, QFrame#stepCard {{
        background: {t['surface']};
        border: 1px solid {t['border']};
        border-radius: {rad_md}px;
    }}
    QFrame#recessedWell {{
        background: {t['well']};
        border: 1px solid {t['border']};
        border-radius: {sc(7, 6)}px;
    }}
    QFrame#cameraFrame {{
        background: #0B0F17;
        border: 1px solid #1E293B;
        border-radius: {sc(8, 7)}px;
    }}
    QFrame#tableDivider {{
        background: {t['border']};
        max-height: 1px;
        min-height: 1px;
        border: none;
    }}

    /* ── Tab Widget Pane (tabBar hidden; top segmented track drives it) ── */
    QTabWidget#workbenchPages::pane {{
        border: none;
        background: {t['bg']};
        margin: 0px;
        padding: 0px;
    }}

    /* ── Push Buttons ──────────────────────────────────────────── */
    QPushButton {{
        min-height: {btn_h}px;
        padding: {btn_py}px {btn_px}px;
        border: 1px solid {t['border_hi']};
        border-radius: {rad_sm}px;
        background: {t['surface']};
        color: {t['text']};
        font-size: {label_px}px;
        font-weight: 600;
    }}
    QPushButton:hover {{ background: {t['hover']}; border-color: {t['accent']}; }}
    QPushButton:pressed {{ background: {t['pressed']}; border-color: {t['accent']}; }}
    QPushButton:focus {{ border-color: {t['accent']}; outline: none; }}
    QPushButton:checked {{
        background: {t['accent_soft']};
        color: {t['accent']};
        border-color: {t['accent_line']};
    }}
    QPushButton:checked:hover {{
        background: {t['accent_soft']};
        border-color: {t['accent']};
    }}
    QPushButton#primaryButton {{
        background: {t['accent']};
        border-color: {t['accent']};
        color: #FFFFFF;
    }}
    QPushButton#primaryButton:hover {{
        background: {t['accent_hover']};
        border-color: {t['accent_hover']};
    }}
    QPushButton#primaryButton:pressed {{
        background: {t['accent_press']};
        border-color: {t['accent_press']};
    }}
    QPushButton#dangerButton {{
        color: {t['err']};
        background: {t['err_soft']};
        border-color: {t['err_line']};
    }}
    QPushButton#dangerButton:hover {{
        background: {t['err']};
        border-color: {t['err']};
        color: #FFFFFF;
    }}
    QPushButton#dangerButton:pressed {{ background: #B91C1C; color: #FFFFFF; }}
    QPushButton:disabled, QPushButton#primaryButton:disabled, QPushButton#dangerButton:disabled {{
        background: {t['well']};
        color: {t['text_3']};
        border-color: {t['border']};
    }}
    QPushButton#chipButton {{
        min-height: {sc(20, 18)}px;
        padding: {sc(4, 3)}px {sc(10, 8)}px;
        border: 1px solid {t['border_hi']};
        border-radius: {rad_sm}px;
        background: {t['surface']};
        color: {t['text_2']};
        font-size: {small}px;
        font-weight: 600;
    }}
    QPushButton#chipButton:hover {{
        border-color: {t['accent']};
        color: {t['text']};
    }}
    QPushButton#chipButton:checked {{
        background: {t['accent_soft']};
        border-color: {t['accent_line']};
        color: {t['accent']};
        font-weight: 700;
    }}
    QPushButton#recChipButton {{
        min-height: {btn_h}px;
        padding: {sc(4, 3)}px {sc(11, 9)}px;
        border: 1px solid {t['border_hi']};
        border-radius: {rad_sm}px;
        background: {t['surface']};
        color: {t['text']};
        font-size: {label_px}px;
        font-weight: 600;
    }}
    QPushButton#recChipButton:checked {{
        background: {t['err_soft']};
        border-color: {t['err']};
        color: {t['err']};
        font-weight: 700;
    }}
    QPushButton#modeCard {{
        text-align: left;
        min-height: {sc(112, 100)}px;
        padding: {sc(16, 14)}px {sc(18, 16)}px;
        border: 1px solid {t['border_hi']};
        border-radius: {sc(10, 9)}px;
        background: {t['well']};
        color: {t['text']};
        font-size: {base + 1}px;
    }}
    QPushButton#modeCard:hover {{
        background: {t['surface']};
        border-color: {t['accent_line']};
    }}
    QPushButton#modeCard:focus {{ outline: none; }}
    QPushButton#modeCard:checked {{
        background: {t['accent_soft']};
        color: {t['accent']};
        border: 2px solid {t['accent']};
    }}
    QPushButton#choiceCard {{
        text-align: left;
        min-height: {sc(52, 48)}px;
        padding: {sc(10, 8)}px {sc(14, 12)}px;
        border: 1px solid {t['border_hi']};
        border-radius: {rad_md}px;
        background: {t['surface']};
        color: {t['text']};
        font-size: {label_px}px;
    }}
    QPushButton#choiceCard:hover {{
        background: {t['hover']};
        border-color: {t['accent_line']};
    }}
    QPushButton#choiceCard:focus {{ outline: none; }}
    QPushButton#choiceCard:checked {{
        background: {t['accent_soft']};
        color: {t['accent']};
        border: 2px solid {t['accent']};
    }}
    QListWidget#settingsNav {{
        background: {t['well']};
        border: 1px solid {t['border']};
        border-radius: {rad_md}px;
        padding: {sc(6, 5)}px;
        outline: none;
    }}
    QListWidget#settingsNav::item {{
        color: {t['text_2']};
        padding: {sc(9, 8)}px {sc(12, 10)}px;
        border-radius: {sc(7, 6)}px;
        margin: 1px 0;
        font-weight: 600;
    }}
    QListWidget#settingsNav::item:hover {{
        background: {t['hover']};
        color: {t['text']};
    }}
    QListWidget#settingsNav::item:selected {{
        background: {t['accent_soft']};
        color: {t['accent']};
        font-weight: 700;
    }}

    /* ── Tool Buttons & Collapsible Disclosures ────────────────── */
    QToolButton {{
        min-height: {sc(22, 20)}px;
        padding: {sc(5, 4)}px {sc(8, 7)}px;
        border: 1px solid transparent;
        border-radius: {rad_sm}px;
        background: transparent;
        color: {t['text_2']};
    }}
    QToolButton:hover, QToolButton:focus {{
        background: {t['hover']};
        border-color: {t['border_hi']};
        color: {t['text']};
    }}
    QToolButton:checked, QToolButton:pressed {{
        background: {t['accent_soft']};
        color: {t['accent']};
    }}
    QToolButton:disabled {{ color: {t['text_3']}; }}
    QToolButton#controlSettingsToggle {{
        text-align: left;
        min-height: {sc(26, 24)}px;
        padding: {sc(6, 5)}px {sc(12, 10)}px;
        border: 1px solid {t['border']};
        border-radius: {sc(8, 7)}px;
        color: {t['text']};
        background: {t['well']};
        font-size: {label_px}px;
        font-weight: 700;
    }}
    QToolButton#controlSettingsToggle:hover, QToolButton#controlSettingsToggle:focus {{
        border-color: {t['accent_line']};
        background: {t['accent_soft']};
        color: {t['accent']};
    }}

    /* ── Inputs ────────────────────────────────────────────────── */
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QDateTimeEdit {{
        min-height: {btn_h}px;
        padding: {sc(4, 3)}px {sc(9, 8)}px;
        border: 1px solid {t['border_hi']};
        border-radius: {rad_sm}px;
        background: {t['surface']};
        color: {t['text']};
        font-size: {label_px}px;
    }}
    QComboBox, QSpinBox, QDoubleSpinBox, QDateTimeEdit {{ padding-right: {sc(24, 22)}px; }}
    QSpinBox, QDoubleSpinBox {{
        font-family: "Consolas", "Microsoft YaHei UI";
        font-size: {label_px}px;
        font-weight: 600;
    }}
    QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
        border-color: {t['accent']};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
    QDateTimeEdit:focus, QTextEdit:focus, QPlainTextEdit:focus {{
        border-color: {t['accent']};
        background: {t['surface']};
    }}
    QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
    QDateTimeEdit:disabled {{
        background: {t['well']};
        color: {t['text_3']};
        border-color: {t['border']};
    }}
    QLineEdit[readOnly="true"] {{ background: {t['well']}; color: {t['text_2']}; }}
    {build_spin_combo_subcontrols_qss(theme, s)}
    QComboBox QAbstractItemView {{
        background: {t['surface']};
        border: 1px solid {t['border_hi']};
        padding: {sc(4, 3)}px;
        selection-background-color: {t['accent']};
        selection-color: #FFFFFF;
        outline: none;
    }}
    QCheckBox, QRadioButton {{ spacing: {sc(7, 6)}px; color: {t['text']}; padding: 2px 0; font-size: {label_px}px; }}
    QCheckBox::indicator, QRadioButton::indicator {{ width: {chk_sz}px; height: {chk_sz}px; }}
    QCheckBox:focus, QRadioButton:focus {{ color: {t['accent']}; }}
    QCheckBox:disabled, QRadioButton:disabled {{ color: {t['text_3']}; }}

    /* ── Group Boxes ───────────────────────────────────────────── */
    QGroupBox {{
        font-size: {label_px}px;
        font-weight: 700;
        border: 1px solid {t['border']};
        border-radius: {sc(8, 7)}px;
        margin-top: {sc(10, 8)}px;
        padding: {sc(14, 12)}px {sc(12, 10)}px {sc(10, 8)}px;
        background: {t['well']};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: {sc(12, 10)}px;
        padding: 0 6px;
        color: {t['text_2']};
    }}

    /* ── Scrollbars ────────────────────────────────────────────── */
    QScrollArea {{ border: none; background: transparent; }}
    QScrollBar:vertical {{ width: {sb_w}px; background: transparent; margin: 0; }}
    QScrollBar:horizontal {{ height: {sb_w}px; background: transparent; margin: 0; }}
    QScrollBar::handle:vertical {{
        min-height: 32px; background: {t['border_hi']}; border-radius: {sb_w // 2}px; margin: 1px;
    }}
    QScrollBar::handle:horizontal {{
        min-width: 32px; background: {t['border_hi']}; border-radius: {sb_w // 2}px; margin: 1px;
    }}
    QScrollBar::handle:hover {{ background: {t['text_3']}; }}
    QScrollBar::handle:pressed {{ background: {t['accent']}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

    /* ── Tables / Trees / Text ─────────────────────────────────── */
    QTableView, QTreeView, QListView, QTextEdit, QPlainTextEdit {{
        border: 1px solid {t['border']};
        border-radius: {sc(7, 6)}px;
        background: {t['surface']};
        alternate-background-color: {t['well']};
        gridline-color: {t['border']};
        selection-background-color: {t['accent_soft']};
        selection-color: {t['accent']};
        font-size: {small}px;
    }}
    QTextEdit, QPlainTextEdit {{ padding: {sc(8, 6)}px; }}
    QHeaderView::section {{
        background: {t['well']};
        color: {t['text_2']};
        border: none;
        border-right: 1px solid {t['border']};
        border-bottom: 1px solid {t['border']};
        padding: {sc(6, 5)}px {sc(8, 7)}px;
        font-size: {small}px;
        font-weight: 700;
    }}
    QTableView::item {{ padding: {sc(4, 3)}px; }}

    /* ── Progress & Sliders ────────────────────────────────────── */
    QProgressBar {{
        min-height: {prog_h}px;
        max-height: {prog_h}px;
        border: none;
        border-radius: {prog_h // 2}px;
        background: {t['seg_track']};
        text-align: center;
        color: transparent;
    }}
    QProgressBar::chunk {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {t['accent']}, stop:1 {t['teal']});
        border-radius: {prog_h // 2}px;
    }}
    QSlider::groove:horizontal {{ height: {groove_h}px; background: {t['seg_track']}; border-radius: {groove_h // 2}px; }}
    QSlider::sub-page:horizontal {{ background: {t['accent']}; border-radius: {groove_h // 2}px; }}
    QSlider::handle:horizontal {{
        width: {handle_w}px; margin: -{max(4, (handle_w - groove_h) // 2)}px 0;
        border: 2px solid {t['accent']}; border-radius: {handle_w // 2}px; background: {t['surface']};
    }}
    QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ background: {t['accent_soft']}; }}
    QSlider::sub-page:horizontal:disabled {{ background: {t['border_hi']}; }}
    QSlider::handle:horizontal:disabled {{ background: {t['well']}; border-color: {t['border_hi']}; }}

    /* ── Menus / StatusBar / Splitter / ToolTip ────────────────── */
    QMenuBar {{ background: {t['surface']}; border-bottom: 1px solid {t['border']}; }}
    QMenuBar::item {{ padding: 6px 11px; background: transparent; }}
    QMenuBar::item:selected {{ background: {t['accent_soft']}; color: {t['accent']}; }}
    QMenu {{ background: {t['surface']}; border: 1px solid {t['border_hi']}; padding: 4px; border-radius: 6px; }}
    QMenu::item {{ min-height: 22px; padding: 6px 24px; border-radius: 4px; }}
    QMenu::item:selected {{ background: {t['accent']}; color: #FFFFFF; }}
    QMenu::item:disabled {{ color: {t['text_3']}; }}
    QMenu::separator {{ height: 1px; background: {t['border']}; margin: 4px 8px; }}
    QStatusBar {{
        background: {t['surface']};
        color: {t['text_2']};
        border-top: 1px solid {t['border']};
        min-height: {status_h}px;
        padding: 2px {sc(8, 6)}px;
    }}
    QStatusBar QPushButton {{
        min-height: {sc(22, 20)}px;
        padding: {sc(4, 3)}px {sc(12, 10)}px;
    }}
    QStatusBar::item {{ border: none; }}
    QSplitter::handle {{ background: {t['border']}; }}
    QSplitter::handle:hover {{ background: {t['accent']}; }}
    QToolTip {{
        background: {t['text']}; color: #FFFFFF; border: 1px solid {t['text']};
        padding: 6px 9px; font-size: {small}px; border-radius: 5px;
    }}
    """


WORKBENCH_QSS = build_workbench_qss("clinical", "standard", 1.0)


def apply_workbench_style(
    app,
    *,
    theme: str | None = None,
    font_scale: str | None = None,
    ui_scale: float | None = None,
):
    """Apply industrial precision theme and responsive typography to the Qt application."""
    global _CURRENT_UI_SCALE
    if ui_scale is not None:
        _CURRENT_UI_SCALE = max(0.88, min(1.65, float(ui_scale)))
    s = _CURRENT_UI_SCALE
    if theme is None or font_scale is None:
        try:
            from workbench_i18n import get_preferences
            prefs = get_preferences()
            theme = theme or prefs.theme
            font_scale = font_scale or prefs.font_scale
        except Exception:
            theme = theme or "clinical"
            font_scale = font_scale or "standard"
    t = get_theme_tokens(theme)
    px = max(14, int(round(FONT_SCALES.get(font_scale, 15) * s)))
    global _ICON_FILTER_REF
    set_windows_app_user_model_id()
    if not app.property("_bronchtwin_icon_init"):
        app_icon = get_application_icon()
        if not app_icon.isNull():
            app.setWindowIcon(app_icon)
        app.setProperty("_bronchtwin_icon_init", True)
    if _ICON_FILTER_REF is None:
        _ICON_FILTER_REF = _WindowIconEventFilter(app)
        app.installEventFilter(_ICON_FILTER_REF)
    if app.style() is None or app.style().objectName().lower() != "fusion":
        app.setStyle("Fusion")
    cur_font = app.font()
    if cur_font.family() != "Microsoft YaHei UI" or cur_font.pixelSize() != px:
        font = QFont("Microsoft YaHei UI")
        font.setPixelSize(px)
        app.setFont(font)
    if not app.property("_bronchtwin_palette_init"):
        palette = app.style().standardPalette()
        for role, color in (
            (QPalette.Window, t["bg"]),
            (QPalette.WindowText, t["text"]),
            (QPalette.Base, t["surface"]),
            (QPalette.AlternateBase, t["well"]),
            (QPalette.Text, t["text"]),
            (QPalette.Button, t["surface"]),
            (QPalette.ButtonText, t["text"]),
            (QPalette.Highlight, t["accent"]),
            (QPalette.HighlightedText, "#FFFFFF"),
            (QPalette.Link, t["accent"]),
            (QPalette.ToolTipBase, t["text"]),
            (QPalette.ToolTipText, "#FFFFFF"),
        ):
            palette.setColor(role, QColor(color))
        if hasattr(QPalette, "PlaceholderText"):
            palette.setColor(QPalette.PlaceholderText, QColor(t["text_3"]))
        for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
            palette.setColor(QPalette.Disabled, role, QColor(t["text_3"]))
        app.setPalette(palette)
        app.setProperty("_bronchtwin_palette_init", True)
    if app.styleSheet():
        app.setStyleSheet("")
    app.setStyleSheet(build_workbench_qss(theme, font_scale, s))
