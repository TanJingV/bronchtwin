"""Stable asset and output paths for the navigation tools."""
from pathlib import Path
import json
import os


AGENT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = AGENT_DIR.parent
DATA_DIR = PACKAGE_DIR.parent / "data" / "agent_nav"
TARGETS_PATH = AGENT_DIR / "target_points.json"
PPO_MODEL_PATH = DATA_DIR / "models" / "ppo_bronch_nav.zip"
VLA_MODEL_PATH = DATA_DIR / "models" / "vla_policy.pt"


def absolute_path(value: str) -> str:
    """Keep explicit paths relative to the caller's directory, then normalize."""
    return str(Path(value).expanduser().resolve())


def resolve_locked_xml() -> str:
    selected = os.environ.get('BRONCHOSCOPE_MUJOCO_MODEL_XML')
    if selected:
        path = Path(selected)
    else:
        profile = json.loads((PACKAGE_DIR/'modeling_v2/legacy_model_profile.json').read_text(encoding='utf-8'))
        path = PACKAGE_DIR.parent/profile['model']
    if not path.is_file():
        raise FileNotFoundError(f"未找到锁定仿真环境文件: {path}")
    return str(path)
