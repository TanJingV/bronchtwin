"""Tell the desktop entry the actual Python PID, then run the unchanged app.

Windows virtual-environment python.exe can be a redirector with a separate
process. Reporting from inside Python avoids mistaking that redirector for the
GUI process. No Qt methods or application controls are patched.
"""
import os
import runpy


def main():
    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('BronchTwin.Workbench.App')
        except Exception:
            pass
    token = os.environ.pop('BRONCHOSCOPE_DESKTOP_SESSION', '')
    if token:
        print('BRONCHOSCOPE_DESKTOP_PID:' + token + ':' + str(os.getpid()), flush=True)
    runpy.run_module('mujoco_desktop_system', run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
