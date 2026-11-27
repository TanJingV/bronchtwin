"""Sync-page presentation, matching the clinical precision workbench design system."""
from __future__ import annotations

from PyQt5 import QtWidgets

from navigation_workspace_ui import build_navigation_qss
from workbench_i18n import get_preferences
from workbench_style import get_theme_tokens, get_ui_scale


def build_sync_qss(theme: str = "clinical", ui_scale: float | None = None) -> str:
    t = get_theme_tokens(theme)
    s = get_ui_scale() if ui_scale is None else max(0.90, min(1.60, float(ui_scale)))

    def sc(v: float, lo: int = 1) -> int:
        return max(lo, int(round(v * s)))

    return build_navigation_qss(theme, "#syncWorkspace", ui_scale=s) + f"""
QWidget#syncWorkspace QComboBox, QWidget#syncWorkspace QSpinBox {{
    background: {t['surface']}; border: 1px solid {t['border_hi']}; border-radius: {sc(6, 5)}px;
    min-height: {sc(24, 22)}px; padding: {sc(5, 4)}px {sc(28, 25)}px {sc(5, 4)}px {sc(9, 8)}px; selection-background-color: {t['accent']};
    selection-color: white; font-size: {sc(13, 12)}px;
}}
QWidget#syncWorkspace QComboBox:disabled, QWidget#syncWorkspace QSpinBox:disabled {{
    background: {t['well']}; color: {t['text_3']};
}}
QWidget#syncWorkspace QLabel#syncPreview {{
    background: {t['vp_bg']}; color: #94A3B8; border: 1px solid {t['vp_border']}; border-radius: {sc(8, 7)}px;
}}
QWidget#syncWorkspace QPushButton#navPrimary[active="true"] {{
    background: {t['err_soft']}; color: {t['err']}; border-color: {t['err_line']};
}}
QWidget#syncWorkspace QPushButton#navPrimary[active="true"]:hover {{
    background: {t['err']}; color: #FFFFFF; border-color: {t['err']};
}}
QWidget#syncWorkspace QTabWidget::pane {{
    background: {t['surface']}; border: 1px solid {t['border']}; border-radius: {sc(8, 7)}px;
}}
QWidget#syncWorkspace QTabBar::tab {{
    min-width: 0; padding: {sc(7, 6)}px {sc(12, 10)}px; margin: 2px 3px 3px 0;
    border: 1px solid transparent; border-radius: {sc(6, 5)}px;
    color: {t['text_2']}; background: {t['seg_track']}; font-size: {sc(13, 12)}px;
}}
QWidget#syncWorkspace QTabBar::tab:selected {{
    background: {t['surface']}; color: {t['accent']};
    border-color: {t['accent_line']}; font-weight: 700;
}}
QWidget#syncWorkspace QTableWidget {{
    background: {t['surface']}; alternate-background-color: {t['well']};
    border: 1px solid {t['border']}; gridline-color: {t['border']};
    selection-background-color: {t['accent_soft']}; selection-color: {t['accent']};
    font-family: "Consolas", "Microsoft YaHei UI"; font-size: {sc(12, 11)}px;
}}
QWidget#syncWorkspace QHeaderView::section {{
    background: {t['well']}; color: {t['text_2']}; border: none;
    border-bottom: 1px solid {t['border']}; padding: {sc(7, 6)}px {sc(8, 7)}px;
    font-weight: 700; font-size: {sc(12, 11)}px;
}}
"""


STYLE = build_sync_qss("clinical")


def finish_sync_workspace(tab, owner):
    """Allow prose and diagnostic controls to shrink with the side panel."""
    for widget in tab.findChildren(QtWidgets.QLabel):
        if widget in (owner.visual_teacher_preview, owner.visual_real_preview):
            widget.setObjectName("syncPreview")
            continue
        if widget.objectName() in ("navTitle", "navBadge", "navSectionTitle"):
            widget.setWordWrap(False)
            widget.setSizePolicy(QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Preferred)
            continue
        widget.setWordWrap(True)
        widget.setMinimumWidth(0)
        parent = widget.parentWidget()
        in_form = parent is not None and isinstance(parent.layout(), QtWidgets.QFormLayout)
        widget.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred if in_form else QtWidgets.QSizePolicy.Ignored,
            QtWidgets.QSizePolicy.Preferred,
        )
    owner.sync_advanced.setMinimumWidth(0)
    owner.sync_advanced.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
    owner.sync_advanced.tabBar().setExpanding(False)
    owner.sync_advanced.tabBar().setUsesScrollButtons(True)
    for table in (owner.sync_values, owner.sync_limits):
        table.setMinimumWidth(0)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setMinimumSectionSize(95)
        table.verticalHeader().setDefaultSectionSize(34)
    owner.sync_workspace_root = tab
    tab.setObjectName("syncWorkspace")
    tab.setStyleSheet(build_sync_qss(get_preferences().theme))
