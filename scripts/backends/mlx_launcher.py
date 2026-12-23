"""Mac后端的启动器：用运行目录虚拟环境里的Python运行mlx_backend.py和mlx_transcribe.py。本文件只用标准库。"""
from pathlib import Path

from core.audiotools import run_tool
from core.paths import load_asset_json
from core.procwatch import run_and_watch

RUNNER = Path(__file__).with_name("mlx_backend.py")
TRANSCRIBER = Path(__file__).with_name("mlx_transcribe.py")
ASR_TIMEOUT_S = 180


def run_requests(runtime, requests_path, out_dir, ids, log_path, on_done, timeout_s=None):
    """按runtime.json记下的Mac路线运行一份请求清单。返回(退出码或None表示超时, 用时秒)。"""
    cmd = [runtime["venv_python"], RUNNER, runtime["model_path"], requests_path, out_dir, runtime["language"]]
    if runtime.get("qa_active") and runtime.get("qa_model_path"):
        cmd += ["--qa-model", runtime["qa_model_path"]]
        if runtime.get("qa_config_path"):
            cmd += ["--qa-config", runtime["qa_config_path"]]
    return run_and_watch(cmd, out_dir, ids, log_path, on_done, cwd=str(Path(requests_path).parent),
                         timeout_s=timeout_s)


def transcribe(runtime, wav):
    """听一段录音，返回带标点的逐字稿。语言自动判断。"""
    out = wav.with_suffix(".asr.txt")
    zh_prompt = load_asset_json("defaults.json")["pause_qa"]["initial_prompt"]
    run_tool([runtime["venv_python"], TRANSCRIBER, runtime["qa_model_path"], wav, out, zh_prompt],
             "语音识别", ASR_TIMEOUT_S)
    text = out.read_text(encoding="utf-8")
    out.unlink()
    return text
