"""Sync-page presentation, using the navigation/control workspace visual language."""
from PyQt5 import QtWidgets
from navigation_workspace_ui import STYLE


STYLE = STYLE.replace('#navigationWorkspace', '#syncWorkspace') + """
QWidget#syncWorkspace QComboBox, QWidget#syncWorkspace QSpinBox {
 background: white; border: 1px solid #D8D8DE; border-radius: 9px;
 min-height: 30px; padding: 5px 10px; selection-background-color: #0071E3;
}
QWidget#syncWorkspace QComboBox:disabled, QWidget#syncWorkspace QSpinBox:disabled {
 background: #F5F5F7; color: #8E8E93;
}
QWidget#syncWorkspace QLabel#syncPreview {
 background: #ECECF0; color: #56565C; border: 1px solid #E5E5EA; border-radius: 9px;
}
QWidget#syncWorkspace QPushButton#navPrimary[active="true"] {
 background: #FFF1F0; color: #C41D1D; border-color: #FFCCC7;
}
QWidget#syncWorkspace QPushButton#navPrimary[active="true"]:hover { background: #FFE4E1; }
QWidget#syncWorkspace QTabWidget::pane {
 background: white; border: 1px solid #E5E5EA; border-radius: 10px;
}
QWidget#syncWorkspace QTabBar::tab {
 min-width: 0; padding: 8px 10px; margin: 2px; border-radius: 7px;
 color: #56565C; background: #F5F5F7;
}
QWidget#syncWorkspace QTabBar::tab:selected { background: #E8F2FF; color: #0066CC; }
QWidget#syncWorkspace QTableWidget {
 background: white; alternate-background-color: #F5F5F7;
 border: 1px solid #E5E5EA; gridline-color: #E5E5EA;
 selection-background-color: #E8F2FF; selection-color: #1D1D1F;
}
QWidget#syncWorkspace QHeaderView::section {
 background: #F5F5F7; color: #56565C; border: none;
 border-bottom: 1px solid #E5E5EA; padding: 8px;
}
"""


def finish_sync_workspace(tab, owner):
    """Allow prose and diagnostic controls to shrink with the side panel."""
    for widget in tab.findChildren(QtWidgets.QLabel):
        if widget in (owner.visual_teacher_preview, owner.visual_real_preview):
            widget.setObjectName('syncPreview')
            continue
        widget.setWordWrap(True)
        widget.setMinimumWidth(0)
        # QFormLayout sizes its label column from sizeHint; Ignored collapses it.
        in_form = isinstance(widget.parentWidget().layout(), QtWidgets.QFormLayout)
        widget.setSizePolicy(QtWidgets.QSizePolicy.Preferred if in_form else QtWidgets.QSizePolicy.Ignored,
                             QtWidgets.QSizePolicy.Preferred)
    owner.sync_advanced.setMinimumWidth(0)
    owner.sync_advanced.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
    owner.sync_advanced.tabBar().setExpanding(False)
    owner.sync_advanced.tabBar().setUsesScrollButtons(True)
    for table in (owner.sync_values, owner.sync_limits):
        table.setMinimumWidth(0)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setMinimumSectionSize(110)
        table.verticalHeader().setDefaultSectionSize(36)
    tab.setObjectName('syncWorkspace')
    tab.setStyleSheet(STYLE)
