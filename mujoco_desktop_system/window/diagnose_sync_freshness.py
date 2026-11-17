"""Read-only SDK/NDI receiver scheduling diagnosis; no motor commands."""
import json
import sys
import time
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ndi_source import NdiEmSource
from trio_connection import create_mc_connection
from sim_real_sync import TrioSyncWorker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shared', action='store_true')
    args = parser.parse_args()
    source_class = NdiEmSource
    if args.shared:
        from shared_ndi_feedback import SharedNdiSource
        source_class = SharedNdiSource
    source = source_class({'serial_port': 'COM5', 'baud_rate': 9600,
                         'rom_files': [str(Path(__file__).with_name('8700339.rom'))]})
    connection = create_mc_connection('192.168.0.250')
    worker = TrioSyncWorker(lambda _: connection, '192.168.0.250')
    worker.connection = connection
    records = []
    try:
        source.connect()
        if not source.wait_until_ready(40):
            raise RuntimeError(source.error)
        connection.OpenConnection()
        connection.SetTcpCommandTimeout(200)
        time.sleep(.1)
        for _ in range(30):
            start = time.perf_counter_ns()
            worker._read()
            end = time.perf_counter_ns()
            before = source.latest()
            before_age = (end-before.host_ns)/1e6
            time.sleep(.003)
            after = source.latest()
            records.append({'sdk_read_ms': (end-start)/1e6, 'ndi_before_yield_ms': before_age,
                            'ndi_after_yield_ms': (time.perf_counter_ns()-after.host_ns)/1e6,
                            'frame_advanced': after.sequence != before.sequence})
            time.sleep(.05)
    finally:
        connection.CloseConnection()
        source.close()
    path = Path(__file__).resolve().parents[2]/'data/sim_real_calibration'/('ndi_sdk_timing_shared.json' if args.shared else 'ndi_sdk_timing.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'read_only': True, 'records': records}, indent=2))
    print(json.dumps({key: [min(r[key] for r in records), max(r[key] for r in records)]
                      for key in ('sdk_read_ms', 'ndi_before_yield_ms', 'ndi_after_yield_ms')}))


if __name__ == '__main__':
    main()
