"""One-button 4/8/16-direction calibration with measured feedback plots."""
import json
from pathlib import Path
import sys
from PyQt5 import QtCore, QtGui, QtWidgets
from bend_calibration_workflow import ROOT, create_session, read, validate_profile, METRIC
from measure_compass_bend_match import commands
from bend_calibration_plots import DirectionCoverage, ErrorComparison


def direction_label(label):
    if label=='zero':return '初始回中'
    if label.startswith('return'):return '弯曲回中'
    if label.startswith('axis'):
        axis=int(label[4]);sign='+' if '+1' in label else '−'
        return ('近端' if axis<2 else '远端')+' · '+sign+('X' if axis%2==0 else 'Y')
    if label.startswith('diag'):
        return ('近端' if label[4]=='0' else '远端')+' · '+label.split('_')[1]+'°'
    return {'mixed0':'近端 45° 检查','mixed1':'远端 315° 检查','mixed2':'双段组合 +','mixed3':'双段组合 −'}.get(label,label)


class BendCalibrationPanel(QtWidgets.QWidget):
    def __init__(self, host):
        super().__init__(host)
        self.host=host;self.session=None;self.buffer=''
        self.motion_requested=False;self.stopping=False;self.process_failure=None
        self.active_stage=None;self.round_prefix=''
        self.baseline_report=None;self.latest_report=None
        self.process=QtCore.QProcess(self)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._output)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)
        self.pulse=QtCore.QTimer(self);self.pulse.setInterval(500);self.pulse.timeout.connect(self._heartbeat)
        host.installEventFilter(self)
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(20,20,20,20);layout.setSpacing(10)
        title=QtWidgets.QLabel('弯曲校准');title.setStyleSheet('font-size:22px;font-weight:600;');layout.addWidget(title)
        subtitle=QtWidgets.QLabel('选择精度，一键完成采集、校准与复测')
        subtitle.setStyleSheet('color:#657586;');layout.addWidget(subtitle)
        self.mode_group=QtWidgets.QButtonGroup(self);self.mode_buttons={}
        modes=QtWidgets.QHBoxLayout();modes.setSpacing(8);layout.addLayout(modes)
        for count,name in ((4,'快速'),(8,'标准'),(16,'精细')):
            button=QtWidgets.QPushButton(f'{count} 方向 · {name}\n每段 {360/count:g}° 间隔')
            button.setCheckable(True);button.setMinimumHeight(66)
            button.setStyleSheet('QPushButton{background:#f4f7fb;color:#53677d;border:1px solid #dfe7ef;border-radius:8px;padding:8px 4px;} QPushButton:checked{background:#eaf3ff;color:#176bba;border:2px solid #478bd7;font-weight:600;} QPushButton:disabled{color:#94a3b4;}')
            self.mode_group.addButton(button,count);self.mode_buttons[count]=button;modes.addWidget(button)
            button.clicked.connect(lambda checked,n=count:self._mode_changed(n))
        self.mode_buttons[8].setChecked(True)
        self.mode_hint=QtWidgets.QLabel();self.mode_hint.setStyleSheet('color:#728397;font-size:11px;');self.mode_hint.setWordWrap(True);layout.addWidget(self.mode_hint)
        instruction=QtWidgets.QLabel('请将两段置于自由空间。点击后实机会弯曲，导轨保持不动。')
        instruction.setWordWrap(True);layout.addWidget(instruction)
        self.main_button=QtWidgets.QPushButton('开始自动校准')
        self.main_button.setMinimumHeight(46)
        self.main_button.clicked.connect(self.toggle_calibration);layout.addWidget(self.main_button)
        self.status=QtWidgets.QLabel('就绪');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.progress=QtWidgets.QProgressBar();self.progress.setRange(0,41);self.progress.setValue(0);self.progress.hide();layout.addWidget(self.progress)
        self.summary=QtWidgets.QLabel('');self.summary.setWordWrap(True);self.summary.hide();layout.addWidget(self.summary)
        self.coverage=DirectionCoverage();layout.addWidget(self.coverage)
        metrics=QtWidgets.QHBoxLayout();metrics.setSpacing(8);layout.addLayout(metrics)
        self.metric_values=[]
        for caption in ('基准 RMS','当前 RMS','误差改善'):
            card=QtWidgets.QFrame();card.setStyleSheet('QFrame{background:#f4f7fb;border-radius:8px;}')
            inner=QtWidgets.QVBoxLayout(card);inner.setContentsMargins(12,7,12,7);inner.setSpacing(2)
            name=QtWidgets.QLabel(caption);name.setStyleSheet('color:#728397;font-size:11px;');inner.addWidget(name)
            value=QtWidgets.QLabel('—');value.setStyleSheet('color:#23364a;font-size:20px;font-weight:600;');inner.addWidget(value)
            self.metric_values.append(value);metrics.addWidget(card)
        self.error_chart=ErrorComparison();layout.addWidget(self.error_chart)
        self.settings_toggle,self.settings_box,settings_layout=self._fold(layout,'设置')
        form=QtWidgets.QFormLayout();settings_layout.addLayout(form)
        self.endpoint=QtWidgets.QLineEdit('192.168.0.250');self.port=QtWidgets.QLineEdit('COM6')
        self.camera=QtWidgets.QSpinBox();self.camera.setRange(0,20);self.camera.setValue(1)
        self.amplitude=QtWidgets.QDoubleSpinBox();self.amplitude.setRange(.02,.15);self.amplitude.setDecimals(3);self.amplitude.setSingleStep(.01);self.amplitude.setValue(.08)
        self.target=QtWidgets.QDoubleSpinBox();self.target.setRange(.1,10.);self.target.setSuffix(' °');self.target.setValue(3.)
        self.max_rounds=QtWidgets.QSpinBox();self.max_rounds.setRange(1,5);self.max_rounds.setValue(3)
        self.target.valueChanged.connect(self._update_charts)
        for label,widget in [('控制器',self.endpoint),('NDI 串口',self.port),('内窥镜编号',self.camera),
                             ('弯曲幅度',self.amplitude),('目标误差 RMS',self.target),('最多迭代轮次',self.max_rounds)]:form.addRow(label,widget)
        self.details_toggle,self.details_box,details_layout=self._fold(layout,'详细结果与历史')
        row=QtWidgets.QHBoxLayout();details_layout.addLayout(row)
        self.open_button=self._button(row,'历史记录',self.open_experiment)
        self.folder_button=self._button(row,'数据目录',self.open_directory)
        self.return_button=self._button(row,'仅弯曲回零',lambda:self.start_stage('return'))
        self.session_label=QtWidgets.QLabel('');self.session_label.setWordWrap(True);details_layout.addWidget(self.session_label)
        self.details_summary=QtWidgets.QLabel('尚无结果');self.details_summary.setWordWrap(True);details_layout.addWidget(self.details_summary)
        self.table=QtWidgets.QTableWidget(0,6)
        self.table.setHorizontalHeaderLabels(['方向','仿真 °','基准 °','验证 °','复测 °','误差 °'])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().hide();self.table.setMinimumHeight(320);details_layout.addWidget(self.table)
        note=QtWidgets.QLabel('评价自由空间末端弯曲幅度；全形态与管腔接触需另行验证。NDI 10 为末端，11 为随动探头。\n中止后保持停止位置，可单独回零。未通过复测的配置不会应用。')
        note.setWordWrap(True);details_layout.addWidget(note)
        self.log=QtWidgets.QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumBlockCount(500);self.log.setMaximumHeight(120);details_layout.addWidget(self.log)
        layout.addStretch();self._update_mode_hint();self.refresh()

    @property
    def direction_count(self):return self.mode_group.checkedId()

    @property
    def sample_count(self):return len(commands(self.amplitude.value(),True,self.direction_count))

    def _update_mode_hint(self):
        self.mode_hint.setText(f'两段共 {self.direction_count*2} 个方向 + 4 项检查 · 每次采集 {self.sample_count} 个姿态（含回中）')

    def _clear_visuals(self):
        self.baseline_report=None;self.latest_report=None
        self.coverage.reset(self.direction_count);self._update_charts()
        self.summary.clear();self.summary.hide();self.table.setRowCount(0)

    def _mode_changed(self,count):
        if self.busy:return
        self.session=None;self._clear_visuals();self._update_mode_hint()
        self.details_summary.setText('尚无结果');self.status.setText('就绪');self.refresh()

    def _update_charts(self,*args,caption=None):
        if caption is None:caption=self.error_chart.caption if self.latest_report else '等待复测'
        self.error_chart.set_reports(self.direction_count,self.baseline_report,self.latest_report,self.target.value(),caption)
        key='all_single_section_directions'
        before=self.baseline_report['summary'][key][METRIC] if self.baseline_report else None
        after=self.latest_report['summary'][key][METRIC] if self.latest_report else None
        self.metric_values[0].setText(f'{before:.2f}°' if before is not None else '—')
        self.metric_values[1].setText(f'{after:.2f}°' if after is not None else '—')
        change=100*(before-after)/before if before is not None and before>1e-9 and after is not None else None
        self.metric_values[2].setText(f'{change:+.1f}%' if change is not None else '—')
        self.metric_values[2].setStyleSheet('font-size:20px;font-weight:600;color:'+('#b54708' if change is not None and change<0 else '#0e927e')+';')

    def _fold(self, layout, title):
        toggle=QtWidgets.QToolButton();toggle.setText(title);toggle.setCheckable(True)
        toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon);toggle.setArrowType(QtCore.Qt.RightArrow);layout.addWidget(toggle)
        box=QtWidgets.QWidget();inner=QtWidgets.QVBoxLayout(box);inner.setContentsMargins(0,4,0,4);box.hide();layout.addWidget(box)
        def expand(checked):
            box.setVisible(checked);toggle.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
        toggle.toggled.connect(expand)
        return toggle,box,inner

    def _button(self, layout, label, callback):
        button=QtWidgets.QPushButton(label);button.clicked.connect(callback);layout.addWidget(button);return button

    @property
    def busy(self):return self.motion_requested or self.process.state()!=QtCore.QProcess.NotRunning

    def eventFilter(self, watched, event):
        if watched is getattr(self,'host',None) and event.type()==QtCore.QEvent.Close and self.busy:
            self.stop();event.ignore();return True
        return super().eventFilter(watched,event)

    def settings(self):
        return dict(endpoint=self.endpoint.text().strip(),port=self.port.text().strip(),camera=self.camera.value(),
                    amplitude=self.amplitude.value(),target_rms_deg=self.target.value(),max_rounds=self.max_rounds.value(),direction_count=self.direction_count)

    def toggle_calibration(self):
        if self.busy:self.stop()
        else:self.start_stage('auto')

    def open_experiment(self):
        if self.busy:return
        filename,_=QtWidgets.QFileDialog.getOpenFileName(self,'打开历史记录',str(ROOT/'data/bend_calibration'),'实验 (session.json)')
        if filename:
            try:self.load_session(Path(filename).parent)
            except Exception as exc:self.status.setText(str(exc))

    def load_session(self, folder):
        data=read(Path(folder)/'session.json');settings=data['settings']
        if data.get('schema_version')!=1:raise ValueError('实验版本不兼容')
        count=settings.get('direction_count',8)
        if count not in self.mode_buttons:raise ValueError('历史记录方向模式不支持')
        self.mode_buttons[count].setChecked(True);self._clear_visuals();self._update_mode_hint();self.session=Path(folder)
        self.endpoint.setText(settings['endpoint']);self.port.setText(settings['port']);self.camera.setValue(settings['camera'])
        self.amplitude.setValue(settings['amplitude']);self.target.setValue(settings['target_rms_deg']);self.max_rounds.setValue(settings.get('max_rounds',3))
        self.details_summary.setText('尚无结果');self.status.setText('历史记录');self.show_result();self.refresh()

    def open_directory(self):
        if self.session:QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.session.resolve())))

    def start_stage(self, stage):
        if self.busy:return
        try:
            if stage not in ('auto','return'):raise ValueError('请使用自动校准')
            # New physical baseline each time, even after opening historical data.
            self.session=create_session(self.settings())
            self.host._disconnect_real_sync()
            worker=self.host.real_sync_worker
            if worker is not None and worker.is_alive():worker.join(timeout=3.)
            if worker is not None and worker.is_alive():raise ValueError('同步连接尚未释放，请稍后重试')
            self.host.real_sync_worker=None
            self._heartbeat()
            self.motion_requested=True;self.stopping=False;self.active_stage=stage;self.round_prefix=''
            self.buffer='';self.process_failure=None;self._clear_visuals();self.log.clear()
            self.summary.clear();self.summary.hide();self.details_summary.setText('采集中…')
            self.progress.setRange(0,0);self.progress.show();self.status.setText('正在启动…')
            self.refresh();self.pulse.start()
            environment=QtCore.QProcessEnvironment.systemEnvironment();environment.insert('PYTHONIOENCODING','utf-8')
            self.process.setProcessEnvironment(environment);self.process.setWorkingDirectory(str(ROOT))
            self.process.start(sys.executable,['-u',str(Path(__file__).with_name('bend_calibration_workflow.py')),
                '--session',str(self.session.resolve()),'--stage',stage,'--heartbeat',str((self.session/'heartbeat').resolve())])
        except Exception as exc:
            self.status.setText(str(exc));self.refresh()

    def _heartbeat(self):
        if self.session:
            try:(self.session/'heartbeat').touch()
            except OSError as exc:self.stop();self.status.setText('心跳写入失败：'+str(exc))

    def stop(self):
        if self.busy and self.session:
            try:(self.session/'stop.flag').touch()
            except OSError as exc:self.status.setText('停止请求写入失败：'+str(exc));return
            self.stopping=True;self.status.setText('正在停止…');self.refresh()

    def _output(self):
        self.buffer+=bytes(self.process.readAllStandardOutput()).decode('utf-8',errors='replace')
        while '\n' in self.buffer:
            line,self.buffer=self.buffer.split('\n',1);self.log.appendPlainText(line)
            try:data=json.loads(line)
            except ValueError:continue
            self._handle_event(data)

    def _handle_event(self,data):
        if data.get('event')=='calibration':
            stage=data['stage']
            if stage=='phase_result':
                if data['phase']=='baseline':self.baseline_report=data['report']
                else:self.latest_report=data['report']
                caption={'baseline':'等待验证','validation':'验证','repeat':'复测'}[data['phase']]
                self._update_charts(caption=caption);return
            if stage=='failed':self.process_failure=data.get('error')
            if stage=='round':
                self.round_prefix=f"第 {data['number']}/{data['total']} 轮 · "
                self.latest_report=None;self._update_charts(caption='等待验证')
            names={'simulation':'生成仿真基准','baseline':'采集实机基准','fit':'拟合补偿','round':'开始校准',
                   'validation':'验证','repeat':'复测','return':'弯曲回零','evaluated':'评价结果','applying':'应用配置','complete':'校准完成','failed':'已停止'}
            if not self.stopping:self.status.setText(self.round_prefix+names.get(stage,stage))
            if stage in ('simulation','baseline','validation','repeat'):
                self.progress.setRange(0,self.sample_count);self.progress.setValue(0);self.progress.setFormat('%v / %m')
                self.coverage.reset(self.direction_count,self.round_prefix+names[stage])
            elif stage in ('fit','return','applying'):self.progress.setRange(0,0)
        elif 'label' in data:
            self.progress.setValue(min(self.sample_count,self.progress.value()+1));self.progress.setFormat('%v / %m · '+direction_label(data['label']))
            self.coverage.record(data['label'])

    def _process_error(self, error):
        if error==QtCore.QProcess.FailedToStart:
            self.motion_requested=False;self.stopping=False;self.pulse.stop();self.progress.hide()
            self.status.setText('启动失败：'+self.process.errorString());self.refresh()

    def _finished(self, code, status):
        self._output();self.motion_requested=False;self.pulse.stop();self.progress.hide()
        try:
            data=read(self.session/'session.json')
            if code==0 and self.active_stage=='auto' and data.get('state')=='complete' and data.get('applied'):
                candidate=read(self.session/data['applied']/'applied_profile.json');validate_profile(candidate)
                self.host.sync_bend_calibration=candidate;self.host.sync_bend_calibration_error=None
                self.host.sync_bend_gain.setValue(100)
                self.host.sync_bend_profile_label.setText(f"已加载 {len(candidate['angular_gains'][0])} 方位连续幅度补偿 · 自由空间局部验证")
                self.status.setText('校准完成，已应用。重新连接机器人即可使用。')
            elif code==0 and self.active_stage=='return':self.status.setText('弯曲已回零')
            elif self.stopping:self.status.setText('已停止，保留原配置')
            else:self.status.setText('未完成：'+str(self.process_failure or data.get('error') or '进程异常退出'))
            self.show_result()
        except Exception as exc:self.status.setText(str(exc))
        self.stopping=False;self.refresh();self.host._refresh_real_sync()

    def show_result(self):
        if not self.session:return
        session=read(self.session/'session.json');applied=session.get('applied')
        entry=next((i for i in reversed(session['iterations']) if i.get('completed') and (not applied or i['directory']==applied)),None)
        if not entry:
            self.table.setRowCount(0);self.summary.hide()
            if session.get('baseline'):
                from bend_calibration_workflow import comparison
                base=self.session/session['baseline']
                self.baseline_report=comparison(read(base/'simulation.json'),read(base/'measurement.json'))
                self._update_charts()
            return
        result=read(self.session/entry['directory']/'result.json')
        baseline=result['baseline'];repeat=result['repeat'];validation=result['validation'];group='all_single_section_directions'
        final_error=session.get('automatic',{}).get('rms_deg',repeat['summary'][group][METRIC]) if applied else repeat['summary'][group][METRIC]
        text=f"验收 RMS：{baseline['summary'][group][METRIC]:.2f}° → {final_error:.2f}°"
        if applied and session.get('automatic',{}).get('target_reached') is False:text+='（尚未达到目标）'
        elif not applied:text+='（未应用）'
        self.summary.setText(text);self.summary.show()
        self.baseline_report=baseline;self.latest_report=repeat
        caption='已应用复测' if applied else '本轮复测（未应用）'
        self._update_charts(caption=caption)
        self.coverage.reset(self.direction_count,'已应用轮次' if applied else '本轮采集完成')
        for row in repeat['rows']:self.coverage.record(row['label'])
        self.coverage.latest=None
        self.details_summary.setText(f"两段共 {self.direction_count*2} 方向 RMS；两次响应差 RMS：{result['repeat_difference_deg']:.2f}°。"+'；'.join(result['reasons']))
        self.table.setRowCount(len(repeat['rows']))
        for i,(b,v,r) in enumerate(zip(baseline['rows'],validation['rows'],repeat['rows'])):
            values=[direction_label(r['label']),r['sim_heading_change_deg'],b['real_heading_change_deg'],v['real_heading_change_deg'],r['real_heading_change_deg'],r[METRIC]]
            for j,value in enumerate(values):
                item=QtWidgets.QTableWidgetItem(value if j==0 else f'{value:.2f}')
                if j==5:item.setForeground(QtGui.QColor('#13795b' if value<=session['settings']['target_rms_deg'] else '#b54708'))
                self.table.setItem(i,j,item)

    def refresh(self):
        busy=self.busy
        self.main_button.setText('正在停止…' if self.stopping else '停止校准' if busy else '开始自动校准')
        self.main_button.setEnabled(not self.stopping)
        color='#b42318' if busy else '#176bba'
        self.main_button.setStyleSheet('QPushButton{font-size:16px;font-weight:600;color:white;background:'+color+';border-radius:6px;padding:10px;} QPushButton:disabled{background:#a7adb4;}')
        self.settings_box.setEnabled(not busy)
        for button in self.mode_buttons.values():button.setEnabled(not busy)
        self.open_button.setEnabled(not busy);self.return_button.setEnabled(not busy)
        self.folder_button.setEnabled(self.session is not None)
        self.session_label.setText(str(self.session.resolve()) if self.session else '')
