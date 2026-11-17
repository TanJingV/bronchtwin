"""Exercise the real Qt workbench, Blender images and keyboard input; no hardware."""
from __future__ import annotations

import json
import os
from pathlib import Path
from queue import Queue
import socket
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT/'data/validation'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ['BRONCHTWIN_VIEWER'] = '1'
    from mujoco_desktop_system.desktop_launcher.bootstrap import configure_runtime
    configure_runtime()
    from mujoco_desktop_system.UI.run_dualscope_sim_ui import load_ui_module
    from integration.workbench import install
    module = load_ui_module(os.environ['BRONCHOSCOPE_MUJOCO_MODEL_XML'])
    install(module)
    app = module.QtWidgets.QApplication(['bronchtwin-gui-check'])
    module.apply_product_style(app)
    result = dict(passed=False, errors=[], started=time.time(), hardware_connected=False)
    # A startup error is a failed check, not an unattended modal dialog.
    def critical(parent, title, message, *args, **kwargs):
        result['errors'].append(str(title)+': '+str(message))
        module.QtCore.QTimer.singleShot(100, finish)
        return module.QtWidgets.QMessageBox.Ok
    module.QtWidgets.QMessageBox.critical = critical
    # This test never authorizes device I/O, even if a future constructor changes.
    def forbidden_device(*args, **kwargs):
        raise RuntimeError('GUI validation must not connect physical devices')
    module.create_mc_connection = forbidden_device
    native_exit = os._exit
    worker = blender = None
    window = None
    finishing = False
    probe = None
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def save_and_exit(code):
        result['worker_stopped'] = worker is None or not worker.is_alive()
        result['blender_stopped'] = blender is None or blender.poll() is not None
        result['passed'] = bool(result.get('checks_passed') and not result['errors']
                                and result['worker_stopped'] and result['blender_stopped'])
        (OUT/'gui.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False), flush=True)
        native_exit(0 if result['passed'] else 1)

    # Preserve the workbench's actual exit sequence, inspecting after its cleanup.
    os._exit = save_and_exit

    def finish():
        nonlocal finishing
        if finishing:
            return
        finishing = True
        if probe is not None:
            probe.stop()
        sender.close()
        if window is not None:
            window.close()
        save_and_exit(1)

    def exception_hook(kind, error, tb):
        result['errors'].append(''.join(traceback.format_exception(kind, error, tb)))
        module.QtCore.QTimer.singleShot(0, finish)
    sys.excepthook = exception_hook

    try:
        window = module.MainWindow(Queue(), initial_environment='simulation',
                                   initial_mujoco_xml=os.environ['BRONCHOSCOPE_MUJOCO_MODEL_XML'])
        window.resize(1500, 1000)
        window.show()
        # The original default tab is calibration. Display the existing camera
        # controls so screenshot and visibility checks exercise what users see.
        tabs = window.findChildren(module.QtWidgets.QTabWidget)
        for tabs_widget in tabs:
            for index in range(tabs_widget.count()):
                if tabs_widget.tabText(index) == '控制':
                    tabs_widget.setCurrentIndex(index)
    except Exception:
        result['errors'].append(traceback.format_exc())
        finish()
        return

    started = time.monotonic()
    stage = {'name': 'startup', 'start': started, 'max_near': 0., 'max_far': 0.}

    def send(seq, keys, event=None):
        sim = window.mujoco_simulator
        packet = dict(session=sim.blender_session.session_id, seq=seq, keys=keys)
        if event:
            packet['event'] = event
        sender.sendto(json.dumps(packet).encode(), sim.blender_session.inputs.getsockname())

    def tick():
        nonlocal worker, blender
        try:
            now = time.monotonic()
            if now-started > 95:
                raise TimeoutError('Qt/Blender integration did not complete within 95 seconds')
            sim = window.mujoco_simulator
            if sim is None:
                return
            worker = sim.runtime.process
            blender = sim.blender_session.process
            if sim._runtime_failed:
                raise RuntimeError(sim.runtime_status_text)
            if not sim.blender_session.is_running:
                raise RuntimeError('Blender exited before image verification')
            if stage['name'] == 'startup':
                if sim.latest_tip_frame_state is None or sim.latest_viewer_frame_state is None:
                    return
                assert window.is_simulation_mode
                assert sim.renderer is None and sim.viewer is None
                assert not window.is_mc_connected
                assert window.cap is None
                assert window.actual_view.pixmap() is not None
                assert window.actual_view.isVisible()
                stage.update(name='keys', start=now)
            if stage['name'] == 'keys':
                send(1, ['W', 'L', 'UP_ARROW'])
                stage['max_near'] = max(stage['max_near'], float(sim.physics_panel.segments[0]['ctrl_vec'][1]))
                stage['max_far'] = max(stage['max_far'], float(sim.physics_panel.segments[1]['ctrl_vec'][0]))
                if now-stage['start'] > .4:
                    assert stage['max_near'] > .02 and stage['max_far'] > .02
                    send(2, [])
                    stage.update(name='release', start=now)
            elif stage['name'] == 'release':
                send(2, [])
                if now-stage['start'] > .7:
                    assert sim.physics_panel.virtual_feed == 0
                    assert all(float(abs(s['ctrl_vec']).max()) < 1e-8 for s in sim.physics_panel.segments)
                    stage.update(name='reset', start=now, generation=sim.runtime.generation)
                    send(3, [], 'reset')
            elif stage['name'] == 'reset':
                send(3, [], 'reset')
                meta = sim.latest_tip_frame_metadata
                view_meta = sim.latest_viewer_frame_metadata
                if (sim.runtime.generation > stage['generation'] and meta and view_meta
                        and meta['generation'] == sim.runtime.generation
                        and view_meta['generation'] == sim.runtime.generation
                        and now-stage['start'] > 1.):
                    assert meta['frame'] == sim.latest_tip_frame_state['frame']
                    assert meta['sim_time'] == sim.latest_tip_frame_state['sim_time']
                    # Camera previews must preserve geometry when the workbench
                    # resizes; the viewport itself follows the source ratio.
                    preview_sizes = []
                    virtual_sizes = []
                    for width, height in ((1200, 800), (1650, 1080), (1500, 1000)):
                        window.resize(width, height)
                        app.processEvents()
                        window.update_simulated_camera_frame()
                        pixmap = window.actual_view.pixmap()
                        source_h, source_w = sim.latest_tip_frame_bgr.shape[:2]
                        assert (source_w, source_h) == (480, 480)
                        assert abs(pixmap.width() - pixmap.height()*source_w/source_h) <= 2
                        assert pixmap.size() == window.actual_view.contentsRect().size()
                        virtual_size = window.virtual_view.size()
                        # Equal columns can differ by one device-independent
                        # pixel when their available width is an odd number.
                        assert abs(pixmap.width() - virtual_size.width()) <= 1
                        assert abs(pixmap.height() - virtual_size.height()) <= 1
                        for overlay in (window.centroid_overlay, window.nav_overlay):
                            assert overlay.size() == pixmap.size()
                            assert abs(overlay.x()*2 + overlay.width() - window.actual_view.width()) <= 1
                            assert abs(overlay.y()*2 + overlay.height() - window.actual_view.height()) <= 1
                        preview_sizes.append([pixmap.width(), pixmap.height()])
                        virtual_sizes.append([virtual_size.width(), virtual_size.height()])
                    motor_labels = [item.text() for item in window.findChildren(
                        module.QtWidgets.QLabel, 'motorName')]
                    assert motor_labels == [f'Motor {i}' for i in range(1, 7)] + ['Feed']
                    sim.physics_panel.draw_ui(sim.latest_tip_frame_bgr)
                    module.cv2.imwrite(str(OUT/'compass.png'), sim.physics_panel.latest_frame_bgr)
                    sx, sy, pw, ph = sim.tip_camera_rect
                    preview = sim.physics_panel.latest_frame_bgr[sy:sy+ph, sx:sx+pw]
                    assert (pw, ph) == (240, 240)  # native square render, no padding
                    expected = module.fit_camera_frame(sim.latest_tip_frame_bgr, 240, 240)
                    assert (preview[3:-3, 3:-3] == expected[3:-3, 3:-3]).all()
                    module.cv2.imwrite(str(OUT/'compass_tip.png'), preview)
                    result.update(camera_aspect_preserved=True,
                                  camera_viewports_filled=True,
                                  overlay_alignment_passed=True, preview_sizes=preview_sizes,
                                  virtual_sizes=virtual_sizes, motor_labels=motor_labels)
                    assert window.grab().save(str(OUT/'workbench.png'))
                    assert window.actual_view.grab().save(str(OUT/'displayed_tip.png'))
                    module.cv2.imwrite(str(OUT/'tip.png'), sim.latest_tip_frame_bgr)
                    module.cv2.imwrite(str(OUT/'overview.png'), sim.latest_viewer_frame_bgr)
                    result.update(checks_passed=True, elapsed_s=now-started,
                                  simulator=type(sim).__name__, worker_pid=worker.pid, blender_pid=blender.pid,
                                  sim_time=float(sim.data.time), rtf=sim.realtime_factor,
                                  tip_shape=list(sim.latest_tip_frame_bgr.shape),
                                  overview_shape=list(sim.latest_viewer_frame_bgr.shape),
                                  tip_metadata=meta, near_keyboard_peak=stage['max_near'],
                                  far_keyboard_peak=stage['max_far'],
                                  no_duplicate_renderer=sim.renderer is None,
                                  reset_callback_passed=True, displayed_image=True)
                    finish()
        except Exception:
            result['errors'].append(traceback.format_exc())
            finish()

    probe = module.QtCore.QTimer()
    probe.timeout.connect(tick)
    probe.start(50)
    app.exec_()
    finish()


if __name__ == '__main__':
    main()
