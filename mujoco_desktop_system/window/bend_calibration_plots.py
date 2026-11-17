"""Lightweight Qt plots for calibration coverage and measured heading errors."""
import math
from PyQt5 import QtCore, QtGui, QtWidgets

INK='#23364a'
MUTED='#728397'
BLUE='#236ac3'
TEAL='#0e927e'
GRAY='#a8b6c8'


def direction_id(label):
    if label.startswith('axis'):
        axis=int(label[4]);positive=label.endswith('+1')
        return axis//2, (0 if positive else 180) if axis%2==0 else (90 if positive else 270)
    if label.startswith('diag'):
        return int(label[4]),float(label.split('_')[1])
    return None


def text(painter, rect, value, color=INK, size=10, bold=False, alignment=QtCore.Qt.AlignCenter):
    painter.setPen(QtGui.QColor(color))
    font=painter.font();font.setPointSize(size);font.setBold(bold);painter.setFont(font)
    painter.drawText(rect,alignment,value)


class CalibrationPlot(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True);self.hits=[]
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Fixed)

    def painter(self):
        p=QtGui.QPainter(self);p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtGui.QColor('#dfe7ef'));p.setBrush(QtGui.QColor('#ffffff'))
        p.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(1,1,-1,-1),10,10)
        self.hits=[]
        return p

    def mouseMoveEvent(self,event):
        for rect,tip in self.hits:
            if rect.contains(event.pos()):
                QtWidgets.QToolTip.showText(event.globalPos(),tip,self);return
        QtWidgets.QToolTip.hideText()

    def leaveEvent(self,event):
        QtWidgets.QToolTip.hideText()
        super().leaveEvent(event)


class DirectionCoverage(CalibrationPlot):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(224)
        self.count=8;self.completed=set();self.latest=None;self.phase='待开始'

    def reset(self,count,phase='待开始'):
        self.count=count;self.completed=set();self.latest=None;self.phase=phase;self.update()

    def record(self,label):
        self.latest=direction_id(label)
        if self.latest:self.completed.add(self.latest)
        self.update()

    def paintEvent(self,event):
        p=self.painter();width=self.width()
        text(p,QtCore.QRectF(16,10,width-32,22),'方向覆盖',size=10,bold=True,alignment=QtCore.Qt.AlignLeft|QtCore.Qt.AlignVCenter)
        text(p,QtCore.QRectF(100,10,width-116,22),self.phase,MUTED,9,alignment=QtCore.Qt.AlignRight|QtCore.Qt.AlignVCenter)
        for section in range(2):
            cx=width*(.25+.5*section);cy=125.;radius=min(65.,width/4-29)
            p.setPen(QtGui.QPen(QtGui.QColor('#e8eef4'),1));p.setBrush(QtCore.Qt.NoBrush)
            for r in (.55*radius,radius):p.drawEllipse(QtCore.QPointF(cx,cy),r,r)
            p.drawLine(QtCore.QPointF(cx-radius-8,cy),QtCore.QPointF(cx+radius+8,cy))
            p.drawLine(QtCore.QPointF(cx,cy-radius-8),QtCore.QPointF(cx,cy+radius+8))
            for index in range(self.count):
                angle=index*360/self.count;rad=math.radians(angle)
                x=cx+radius*math.cos(rad);y=cy-radius*math.sin(rad);key=(section,angle)
                done=key in self.completed;color=TEAL if done else '#dce5ef'
                p.setPen(QtCore.Qt.NoPen);p.setBrush(QtGui.QColor(color))
                p.drawEllipse(QtCore.QPointF(x,y),4.5,4.5)
                if key==self.latest:
                    p.setBrush(QtCore.Qt.NoBrush);p.setPen(QtGui.QPen(QtGui.QColor(BLUE),2))
                    p.drawEllipse(QtCore.QPointF(x,y),8,8)
                tip=f'{"近端" if section==0 else "远端"} {angle:g}° · '+('已采集' if done else '待采集')
                self.hits.append((QtCore.QRectF(x-9,y-9,18,18),tip))
            done=sum(s==section for s,a in self.completed)
            text(p,QtCore.QRectF(cx-50,cy-29,100,22),'近端段' if section==0 else '远端段',MUTED,9)
            text(p,QtCore.QRectF(cx-50,cy-7,100,30),f'{done} / {self.count}',INK,17,True)
            text(p,QtCore.QRectF(cx-22,cy-radius-26,44,20),'+Y',MUTED,8)
            text(p,QtCore.QRectF(cx+radius+7,cy-10,24,20),'+X',MUTED,8)
        text(p,QtCore.QRectF(12,199,width-24,18),'灰色 待采集    绿色 已采集    蓝圈 最新采集',MUTED,8)
        p.end()


class ErrorComparison(CalibrationPlot):
    """Two section charts, ordered by raw compass angle; missing data is blank."""
    def __init__(self):
        super().__init__()
        self.setFixedHeight(242)
        self.count=8;self.baseline=None;self.latest=None;self.target=3.;self.caption='等待采集'

    def set_reports(self,count,baseline=None,latest=None,target=3.,caption='等待采集'):
        self.count=count;self.baseline=baseline;self.latest=latest;self.target=target;self.caption=caption;self.update()

    def paintEvent(self,event):
        p=self.painter();width=self.width()
        text(p,QtCore.QRectF(16,10,width-32,22),'幅度误差对比 · °',size=10,bold=True,alignment=QtCore.Qt.AlignLeft|QtCore.Qt.AlignVCenter)
        text(p,QtCore.QRectF(16,35,width-32,19),'灰色 基准    绿色 '+self.caption+'    虚线 目标',MUTED,8,alignment=QtCore.Qt.AlignLeft|QtCore.Qt.AlignVCenter)
        if not self.baseline:
            text(p,QtCore.QRectF(16,85,width-32,100),'完成基准采集后显示各方向误差',MUTED,10);p.end();return
        values=[]
        for report in (self.baseline,self.latest):
            values.append({direction_id(row['label']):row['heading_magnitude_error_deg'] for row in (report or {}).get('rows',[]) if direction_id(row['label'])})
        maximum=max(self.target,*values[0].values(),*values[1].values(),1.)
        ceiling=math.ceil(maximum*1.15)
        left=47.;right=width-18.;step=(right-left)/self.count
        for section in range(2):
            top=67+section*86;bottom=top+53
            text(p,QtCore.QRectF(10,top-8,32,20),'近端' if section==0 else '远端',MUTED,8)
            text(p,QtCore.QRectF(10,top+13,32,18),str(ceiling),MUTED,8)
            p.setPen(QtGui.QPen(QtGui.QColor('#e8eef4'),1))
            p.drawLine(QtCore.QPointF(left,bottom),QtCore.QPointF(right,bottom))
            y=bottom-53*self.target/ceiling
            p.setPen(QtGui.QPen(QtGui.QColor('#d19743'),1,QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(left,y),QtCore.QPointF(right,y))
            for index in range(self.count):
                angle=index*360/self.count;key=(section,angle);cx=left+(index+.5)*step
                bar=min(12,step*.28)
                for j,color in enumerate((GRAY,TEAL)):
                    if key not in values[j]:continue
                    v=values[j][key];h=53*v/ceiling
                    rect=QtCore.QRectF(cx+(j-1)*bar,bottom-h,bar-1,max(h,1))
                    p.setPen(QtCore.Qt.NoPen);p.setBrush(QtGui.QColor(color));p.drawRect(rect)
                label=f'{angle:g}°'
                if self.count<=8 or index%2==0:
                    text(p,QtCore.QRectF(cx-step/2,bottom+2,step,18),label,MUTED,8)
                before=values[0].get(key);after=values[1].get(key)
                tip=('近端' if section==0 else '远端')+' '+label
                tip+='\n基准：'+(f'{before:.2f}°' if before is not None else '未采集')
                tip+='\n'+self.caption+'：'+(f'{after:.2f}°' if after is not None else '未采集')
                self.hits.append((QtCore.QRectF(cx-step/2,top-4,step,76),tip))
        text(p,QtCore.QRectF(10,222,width-20,16),'横轴为罗盘输入方位；悬停查看数值',MUTED,8)
        p.end()
