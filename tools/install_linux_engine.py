"""Package a verified native build and its matching Linux Python bindings."""
import argparse
import ctypes
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path, help='Configured MuJoCo CMake build directory')
    args = parser.parse_args()
    if (sys.platform, platform.machine(), sys.version_info[:2]) != ('linux','x86_64',(3,12)):
        parser.error('Use the Linux x86_64 Python 3.12 project environment.')
    root = Path(__file__).resolve().parents[1]
    engine = root/'runtime/engine'
    manifest = json.loads((engine/'source/source_manifest.json').read_text(encoding='utf8'))
    build = args.build.resolve()
    cache = {}
    for line in (build/'CMakeCache.txt').read_text().splitlines():
        if line and not line.startswith(('#','//')) and '=' in line:
            k,v = line.split('=',1)
            cache[k.split(':')[0]] = v
    source = Path(cache['CMAKE_HOME_DIRECTORY'])
    for item in manifest['modified_source_files']:
        data = (source/item['path']).read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha256(data).hexdigest() != item['normalized_sha256']:
            raise ValueError(f"Patched source differs: {item['path']}")
    expected = '4.0.0'
    if metadata.version('mujoco-core') != expected:
        raise ValueError(f'Install mujoco-core=={expected} before packaging.')
    binary = build/'lib'/f'libmujoco.so.{expected}'
    lib = ctypes.CDLL(str(binary))
    lib.mj_versionString.restype = ctypes.c_char_p
    if lib.mj_versionString().decode() != expected:
        raise ValueError('Invalid native engine version')
    for name in ('mj_setRigidFlexCache','mj_getRigidFlexCacheStats','mj_setExactRodCache','mj_getExactRodCacheStats'):
        getattr(lib, name)
    package = Path(util.find_spec('mujoco').origin).resolve().parent
    destination = engine/'linux-x86_64'
    record = dict(engine=manifest['released_version'], library=binary.name,
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  base_commit=manifest['base_commit'], patch_commit=manifest['included_upstream_fix_commit'],
                  patch_sha256=manifest['patch_sha256'], source_files_verified=len(manifest['modified_source_files']),
                  python_abi='CPython 3.12 Linux x86_64', python_bindings=metadata.version('mujoco-core'),
                  compiler=subprocess.check_output([cache['CMAKE_CXX_COMPILER'],'--version'],text=True).splitlines()[0])
    if destination.exists():
        if json.loads((destination/'manifest.json').read_text()) == record:
            print(destination)
            return
        raise FileExistsError(f'An engine already exists at {destination}')
    with tempfile.TemporaryDirectory(dir=engine) as staging:
        install = Path(staging)/'release'
        modules = install/'python'
        ignore = shutil.ignore_patterns('__pycache__','*.pyc')
        shutil.copytree(package,modules/'mujoco',ignore=ignore)
        for libs in package.parent.glob('mujoco*.libs'):
            if libs.is_dir():
                shutil.copytree(libs,modules/libs.name)
        shutil.copy2(binary,modules/'mujoco'/binary.name)
        (install/'manifest.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
        install.rename(destination)
    print(json.dumps(record))


if __name__ == '__main__':
    main()
