"""Capture independent live NDI reference poses without any motor commands."""
import argparse
import json
import sys
import time
from pathlib import Path
from real_pose_feedback import PROBE_ROLES

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from ndi_source import NdiEmSource
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='COM5')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = NdiEmSource({'serial_port': args.port, 'baud_rate': 9600,
                          'rom_files': [str(Path(__file__).with_name('8700339.rom'))]})
    result = {'serial_port': args.port, 'motor_commands': False,
              'coordinate_frame': 'NDI tracker world', 'probe_roles': PROBE_ROLES, 'frames': []}
    try:
        source.connect()
        ready = source.wait_until_ready(15)
        result['ready'] = ready
        result['error'] = source.error
        deadline = time.monotonic()+2
        previous = None
        while ready and time.monotonic() < deadline:
            frame = source.latest()
            if frame and frame.sequence != previous:
                previous = frame.sequence
                result['frames'].append({'host_ns': frame.host_ns, 'sequence': frame.sequence,
                    'tools': [{'handle': t.port_handle, 'valid': t.valid, 'quality': t.quality,
                               'transform': t.transform.tolist()} for t in frame.tools]})
            time.sleep(.02)
    except Exception as exc:
        result['error'] = str(exc)
    finally:
        source.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'ready': result.get('ready'), 'error': result.get('error'),
                       'frames': len(result['frames']), 'last': result['frames'][-1:]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
