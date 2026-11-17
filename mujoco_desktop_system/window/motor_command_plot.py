"""Motor target readouts and a shared-time, independently scaled dual-Y chart."""
from collections import deque
import time

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout,
)

NAMES = tuple(f"Motor {i + 1}" for i in range(6)) + ("Feed",)
COLORS = ('#2266C5', '#008894', '#BA6419', '#8B56AE', '#347D44', '#C34460', '#263C55')


def _curve_pen(color, *, dashed=False):
    pen = pg.mkPen(color, width=2, style=Qt.DashLine if dashed else Qt.SolidLine)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


class MotorReadout(QFrame):
    def __init__(self, index, parent=None):
        super().__init__(parent)
        self.setObjectName('feedReadout' if index == 6 else 'motorReadout')
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 9, 10, 9)
        layout.setSpacing(5)
        heading = QHBoxLayout()
        heading.setSpacing(5)
        swatch = QFrame()
        swatch.setFixedSize(14, 3)
        swatch.setStyleSheet(f'background: {COLORS[index]}; border: none;')
        heading.addWidget(swatch)
        name = QLabel(NAMES[index])
        name.setObjectName('motorName')
        heading.addWidget(name)
        heading.addStretch(1)
        layout.addLayout(heading)
        self.value = QLabel('—')
        self.value.setObjectName('motorValue')
        self.value.setAccessibleName(f'{NAMES[index]} target displacement')
        layout.addWidget(self.value)
        self.unit = QLabel('mm' if index < 6 else 'mm · right axis')
        self.unit.setObjectName('motorUnit')
        layout.addWidget(self.unit)
        self.axis_description = 'Left axis' if index < 6 else 'Right axis'

    def update_value(self, value, unit):
        if np.isfinite(value):
            # Avoid a distracting negative zero. Keep precision in the tooltip.
            display_value = 0. if abs(value) < .0005 else value
            text = f'{display_value:.3f}' if abs(value) < 10000 else f'{value:.2e}'
            self.value.setText(text)
            self.setToolTip(f'{self.axis_description} · active target: {value:.6f} {unit}')
        else:
            self.value.setText('—')
            self.setToolTip('No command available')
        short_unit = 'mm' if unit == 'mm' else 'ctrl units'
        self.unit.setText(short_unit + (' · right axis' if self.axis_description == 'Right axis' else ''))


class MotorReadoutStrip(QFrame):
    """Keep six bending channels grouped when the control pane is narrowed."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('motorReadouts')
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(5)
        self.cards = [MotorReadout(i, self) for i in range(7)]
        self.columns = None
        self.reflow(7)

    def minimumSizeHint(self):
        # Report the compact layout's width, not the previous row's width;
        # otherwise Qt clamps a resize before reflow can reach its breakpoint.
        sizes = [card.minimumSizeHint() for card in self.cards]
        width = sum(max(sizes[i].width(), sizes[i + 3].width()) for i in range(3))
        width += 2 * self.grid.spacing()
        return QSize(max(width, sizes[6].width()), super().minimumSizeHint().height())

    def reflow(self, columns):
        if columns == self.columns:
            return
        self.columns = columns
        while self.grid.count():
            self.grid.takeAt(0)
        for column in range(7):
            self.grid.setColumnStretch(column, 0)
        for row in range(3):
            self.grid.setRowStretch(row, 0)
        for i, card in enumerate(self.cards[:6]):
            self.grid.addWidget(card, 0 if columns == 7 else i // 3, i if columns == 7 else i % 3)
        if columns == 7:
            self.grid.addWidget(self.cards[6], 0, 6)
        elif columns == 4:
            self.grid.addWidget(self.cards[6], 0, 3, 2, 1)
        else:
            self.grid.addWidget(self.cards[6], 2, 0, 1, 3)
        for column in range(columns):
            self.grid.setColumnStretch(column, 1)

    def resizeEvent(self, event):
        self.reflow(7 if event.size().width() >= 790 else 4 if event.size().width() >= 480 else 3)
        super().resizeEvent(event)


def build_motor_command_plot(owner, layout):
    panel = owner.motor_panel = QFrame()
    panel.setObjectName('motorPanel')
    panel.setStyleSheet('''
        QFrame#motorPanel { background: #FFFFFF; border: 1px solid #DCE2E9; border-radius: 12px; }
        QFrame#motorReadouts { background: transparent; border: none; }
        QFrame#motorReadout { background: #F4F6F9; border: none; border-radius: 6px; }
        QFrame#feedReadout { background: #E8EEF5; border: none; border-radius: 6px; }
        QLabel { background: transparent; border: none; font-family: "Segoe UI"; color: #263C55; }
        QLabel#motorTitle { font-size: 16px; font-weight: 600; }
        QLabel#motorSubtitle { font-size: 12px; color: #58677A; }
        QLabel#motorName { font-size: 12px; font-weight: 600; }
        QLabel#motorValue { font-family: "Consolas"; font-size: 21px; font-weight: 600; }
        QLabel#motorUnit { font-size: 11px; color: #526276; }
        QPushButton#motorFit { min-height: 24px; padding: 3px 11px; border-radius: 6px;
            border: 1px solid #CFD8E3; background: #FFFFFF; color: #334A65; font-size: 12px; }
        QPushButton#motorFit:hover { background: #EEF3F8; border-color: #9BAEC4; }
        QPushButton#motorFit:pressed { background: #DFE8F2; }
        QPushButton#motorFit:focus { border: 2px solid #2266C5; }
    ''')
    contents = QVBoxLayout(panel)
    contents.setContentsMargins(14, 12, 14, 10)
    contents.setSpacing(12)
    header = QHBoxLayout()
    titles = QVBoxLayout()
    titles.setSpacing(2)
    title = QLabel('Motor commands')
    title.setObjectName('motorTitle')
    titles.addWidget(title)
    subtitle = QLabel('Active target displacement')
    subtitle.setObjectName('motorSubtitle')
    titles.addWidget(subtitle)
    header.addLayout(titles)
    header.addStretch(1)
    fit = owner.motor_fit_button = QPushButton('Fit view')
    fit.setObjectName('motorFit')
    fit.setToolTip('Fit both displacement axes and the visible time history')
    header.addWidget(fit)
    contents.addLayout(header)
    strip = owner.motor_readout_strip = MotorReadoutStrip(panel)
    contents.addWidget(strip)
    owner.axis_pos_labels = [card.value for card in strip.cards]

    graph = owner.graph_widget = pg.PlotWidget()
    graph.setBackground('w')
    graph.setAntialiasing(True)
    graph.setMinimumHeight(250)
    graph.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    graph.showGrid(x=False, y=True, alpha=.16)
    graph.showAxis('right')
    plot = graph.getPlotItem()
    plot.hideButtons()
    for name in ('left', 'right', 'bottom'):
        axis = graph.getAxis(name)
        axis.enableAutoSIPrefix(False)
        axis.setPen(pg.mkPen('#CBD4DF'))
        axis.setTextPen(pg.mkPen('#526276'))
        axis.setTickFont(QFont('Segoe UI', 9))
    graph.setLabel('bottom', 'Elapsed time (s)', **{'color': '#526276', 'font-family': 'Segoe UI', 'font-size': '11px'})
    graph.getAxis('left').setWidth(62)
    graph.getAxis('right').setWidth(62)
    main_view = plot.vb
    feed_view = owner.feed_view = pg.ViewBox()
    plot.scene().addItem(feed_view)
    graph.getAxis('right').linkToView(feed_view)
    feed_view.setXLink(main_view)
    feed_view.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)

    def align_views():
        feed_view.setGeometry(main_view.sceneBoundingRect())
        feed_view.linkedViewChanged(main_view, feed_view.XAxis)

    owner._align_motor_views = align_views
    main_view.sigResized.connect(align_views)
    align_views()
    # Each curve overrides the view's render hints: enable AA on both layers.
    # This only smooths raster edges; the sampled command values stay untouched.
    owner.curves = [graph.plot(name=name, pen=_curve_pen(color), antialias=True)
                    for name, color in zip(NAMES[:6], COLORS[:6])]
    feed_curve = pg.PlotCurveItem(name=NAMES[6], pen=_curve_pen(COLORS[6], dashed=True), antialias=True)
    feed_view.addItem(feed_curve)
    owner.curves.append(feed_curve)
    graph.setToolTip('Motor targets: left axis. Feed target: right axis. Both axes share elapsed time.')
    contents.addWidget(graph, 1)

    def fit_view():
        main_view.enableAutoRange(x=True, y=True)
        feed_view.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)

    fit.clicked.connect(fit_view)
    owner.axis_histories = [deque(maxlen=owner.axis_history_len) for _ in NAMES]
    owner.axis_times = deque(maxlen=owner.axis_history_len)
    owner.axis_plot_origin = None
    owner.axis_plot_units = None
    layout.addWidget(panel, 2)
    update_motor_command_plot(owner, [np.nan] * 7,
                              units='mm' if getattr(owner, 'initial_environment', '') == 'simulation' else 'controller units')


def update_motor_command_plot(owner, values, *, units, now=None):
    """Sample elapsed wall time; unavailable commands remain gaps, never zeros."""
    values = np.asarray(values, dtype=float)
    if values.shape != (7,):
        raise ValueError('Expected six bending commands and one feed command')
    units = 'controller units' if units == '控制器单位' else units
    if owner.axis_plot_units != units:
        owner.axis_plot_units = units
        owner.axis_plot_origin = None
        owner.axis_times.clear()
        for history in owner.axis_histories:
            history.clear()
        label_unit = 'mm' if units == 'mm' else 'ctrl units'
        style = {'color': '#526276', 'font-family': 'Segoe UI', 'font-size': '11px'}
        owner.graph_widget.setLabel('left', f'Motor ({label_unit})', **style)
        owner.graph_widget.setLabel('right', f'Feed ({label_unit})', **style)
        owner.motor_fit_button.click()
    stamp = time.monotonic() if now is None else float(now)
    if owner.axis_plot_origin is None:
        owner.axis_plot_origin = stamp
    owner.axis_times.append(stamp - owner.axis_plot_origin)
    for value, card, history, curve in zip(
            values, owner.motor_readout_strip.cards, owner.axis_histories, owner.curves):
        card.update_value(float(value), units)
        history.append(float(value))
        curve.setData(list(owner.axis_times), list(history), connect='finite')
