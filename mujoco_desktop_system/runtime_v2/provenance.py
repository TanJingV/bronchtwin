"""Content identities for physics binaries and file-backed model dependencies."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco


@lru_cache(maxsize=1)
def engine_identity():
    directory = Path(mujoco.__file__).resolve().parent
    libraries = list(directory.glob("mujoco.dll")) + list(directory.glob("libmujoco.so*")) + list(directory.glob("libmujoco*.dylib"))
    if len(libraries) != 1:
        raise RuntimeError(f"Expected one MuJoCo engine library in {directory}")
    library = libraries[0]
    return dict(engine_version=mujoco.__version__, engine_binary_path=str(library),
                engine_binary_sha256=hashlib.sha256(library.read_bytes()).hexdigest())


def model_identity(model_path):
    """Hash the root XML, recursive includes, and all referenced asset files.

    Both root-relative and including-file-relative existing resolutions are
    recorded where they differ. This deliberately rejects a restore if either
    candidate changes, instead of claiming an incomplete model identity.
    Absolute paths are not part of the digest, so relocating a package is safe.
    """
    root = Path(model_path).resolve()
    documents, compiler = {}, {}

    def resolutions(name, document, directory=""):
        source = Path(name)
        if source.is_absolute():
            candidates = [source]
        else:
            candidates = [document.parent / directory / source, root.parent / directory / source]
        found = sorted({path.resolve() for path in candidates if path.is_file()}, key=str)
        if not found:
            raise ValueError(f"Cannot fingerprint model dependency: {name} in {document}")
        return found

    def visit(path):
        if path in documents:
            return
        tree = ET.fromstring(path.read_bytes())
        documents[path] = tree
        for node in tree.iter():
            if node.tag == "compiler":
                compiler.update(node.attrib)
            elif node.tag == "include":
                for included in resolutions(node.attrib["file"], path):
                    visit(included)

    visit(root)
    paths = set(documents)
    for path, tree in documents.items():
        for node in tree.iter():
            if node.tag == "include" or "file" not in node.attrib:
                continue
            name = node.attrib["file"]
            if compiler.get("strippath") == "true":
                name = Path(name).name
            key = "texturedir" if node.tag == "texture" else "meshdir" if node.tag in ("mesh", "skin", "flexcomp") else "assetdir"
            directory = compiler.get(key, compiler.get("assetdir", ""))
            paths.update(resolutions(name, path, directory))
    manifest = [dict(path=Path(os.path.relpath(path, root.parent)).as_posix(),
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
                for path in sorted(paths, key=lambda item: os.path.relpath(item, root.parent))]
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(model_sha256=hashlib.sha256(root.read_bytes()).hexdigest(),
                model_assets_sha256=digest, model_files=manifest)
