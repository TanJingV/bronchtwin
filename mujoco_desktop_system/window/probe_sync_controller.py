"""Read-only controller snapshot; never enables drives or changes axis state."""
import argparse
import json
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', default='192.168.0.250')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--text-port', action='store_true', help='Read-only standard command-line diagnostic on TCP 23')
    parser.add_argument('--real-mode', action='store_true', help='Use the exact real-mode module connection factory')
    parser.add_argument('--bridge', action='store_true', help='Read-only check of the synchronization worker')
    args = parser.parse_args()
    if args.text_port:
        import socket
        report = {'endpoint': args.endpoint, 'port': 23, 'read_only': True, 'responses': {}}
        try:
            with socket.create_connection((args.endpoint, 23), timeout=3) as sock:
                sock.settimeout(1)
                for name in ('MPOS', 'DPOS', 'UNITS', 'IDLE'):
                    query = '?' + ','.join(f'{name} AXIS({i})' for i in range(7))
                    sock.sendall((query+'\r\n').encode('ascii'))
                    response = bytearray()
                    while True:
                        try:
                            chunk = sock.recv(4096)
                        except socket.timeout:
                            break
                        if not chunk:
                            break
                        response.extend(chunk)
                        if len(response) > 16384:
                            break
                    report['responses'][name] = response.decode('ascii', errors='replace')
        except Exception as exc:
            report['error'] = str(exc)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False))
        return
    report = {'endpoint': args.endpoint, 'time': datetime.now().isoformat(),
              'read_only': True, 'axes': [], 'events': []}
    if args.real_mode:
        import importlib.util
        import sys
        path = Path(__file__).with_name('hardware_window.py')
        spec = importlib.util.spec_from_file_location('real_mode_sync_probe', path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        connection = module.create_mc_connection(args.endpoint)
        report['factory'] = str(path)
        report['sdk'] = module.TUA.__file__
        report['python'] = sys.executable
    else:
        import Trio_UnifiedApi as tua
        connection = tua.TrioConnectionTCP(
            lambda kind, code, message: report['events'].append(str(message)), args.endpoint)
    if args.bridge:
        import time
        from sim_real_sync import TrioSyncWorker
        worker = TrioSyncWorker(lambda _: connection, args.endpoint)
        worker.start()
        deadline = time.monotonic()+15
        while worker.is_alive() and time.monotonic() < deadline:
            report['bridge'] = worker.state()
            if report['bridge'].get('connected'):
                time.sleep(.5)
                report['bridge'] = worker.state()
                break
            time.sleep(.05)
        worker.close()
        worker.join(3)
        report.setdefault('bridge', worker.state())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False))
        return
    try:
        if not args.real_mode:
            connection.SetTcpConnectTimeout(5000)
            connection.SetTcpCommandTimeout(1000)
        connection.OpenConnection()
        connection.SetTcpCommandTimeout(500)
        report['processes'] = []
        try:
            connection.GetProcessList(lambda info, name: report['processes'].append({
                'process': info.process, 'status': str(info.status), 'line': info.line,
                'name': name}))
        except Exception as exc:
            report['process_list_error'] = str(exc)
        report['watchdog_enabled'] = bool(connection.GetSystemParameter_WDOG())
        for axis in range(7):
            row = {'axis': axis}
            for name in ('DPOS', 'MPOS', 'UNITS', 'SPEED', 'ACCEL', 'DECEL',
                         'FS_LIMIT', 'RS_LIMIT', 'IDLE', 'AXISSTATUS',
                         'ATYPE', 'SERVO', 'DRIVE_ENABLE', 'FE', 'FE_LIMIT'):
                try:
                    value = getattr(connection, 'GetAxisParameter_' + name)(axis)
                    row[name] = value if isinstance(value, (float, int, bool)) else str(value)
                except Exception as exc:
                    row[name + '_error'] = str(exc)
            report['axes'].append(row)
    except Exception as exc:
        report['error'] = str(exc)
    finally:
        try:
            connection.CloseConnection()
        except Exception:
            pass
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
