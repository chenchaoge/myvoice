"""路径与配置：skill目录、运行目录、runtime.json的读写、随包清单的读取。"""
import json
import os
import sys
from pathlib import Path

SKILL_NAME = "myvoice"
OLD_NAME = "qwen-local-narration"  # 0.3版以前的名字
SKILL_DIR = Path(__file__).resolve().parents[2]  # scripts/core/paths.py往上两级就是skill根目录
ASSETS_DIR = SKILL_DIR / "assets"
SCRIPTS_DIR = SKILL_DIR / "scripts"
RUNTIME_SCHEMA = 2  # runtime.json的版本；setup装的东西变了就加1，旧的会提示重跑setup


def run_dir():
    """运行目录：放虚拟环境、模型、运行包、runtime.json和分段工作文件。"""
    env = os.environ.get("MYVOICE_HOME")
    if env:
        return Path(env).expanduser().resolve()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / SKILL_NAME
    return Path.home() / ".local" / "share" / SKILL_NAME


def adopt_old_run_dir():
    """skill改过名：旧名字的运行目录直接改成新名字，下载过的模型不用重新下载。"""
    rd = run_dir()
    old = rd.with_name(OLD_NAME)
    if not os.environ.get("MYVOICE_HOME") and old.is_dir() and not rd.exists():
        old.rename(rd)


def runtime_path():
    return run_dir() / "runtime.json"


def load_runtime():
    """读runtime.json；还没跑过setup时返回None。"""
    path = runtime_path()
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_runtime(data):
    path = runtime_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, data)


def write_json_atomic(path, data):
    """先写临时文件再改名，写到一半断电也不会留下坏JSON。"""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_asset_json(name):
    return json.loads((ASSETS_DIR / name).read_text(encoding="utf-8"))


def skill_version():
    path = SKILL_DIR / "VERSION"
    return path.read_text(encoding="utf-8").strip() if path.is_file() else None


def is_ascii_path(path):
    return all(ord(ch) < 128 for ch in str(path))
