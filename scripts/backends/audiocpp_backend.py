"""Windows后端：调用audio.cpp的命令行程序。CUDA、Vulkan、CPU三条路线共用，只是运行包和--backend不同。

两种跑法：
- offline：整份多段清单交给一个进程，模型只加载一次。显存够时用。
- streaming：每段单独启动一个进程、用流式解码。解码图大小固定，不随段落变长，小显存也放得下；代价是每段都要重新加载模型。
"""
import json
import os
import subprocess
import time
from pathlib import Path

from backends import audiocpp_qa
from core import wavio
from core.procwatch import NO_WINDOW, run_and_watch

SOFTWARE_GPU_HINTS = ("llvmpipe", "swiftshader", "microsoft basic")  # 软件模拟的“显卡”，不算显卡加速


def list_devices(cli):
    """运行--list-devices --json，返回(设备列表, None)；程序起不来或输出不对时返回(None, 原因)。"""
    try:
        done = subprocess.run([str(cli), "--list-devices", "--json"], capture_output=True,
                              timeout=180, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"运行包启动失败：{exc}"
    out = done.stdout.decode("utf-8", "replace").strip()
    if done.returncode != 0 or not out.startswith("{"):
        err = done.stderr.decode("utf-8", "replace").strip().splitlines()
        return None, f"列设备失败（退出码{done.returncode}）：{err[-1] if err else '没有输出'}"
    try:
        return json.loads(out).get("devices", []), None
    except ValueError:
        return None, "列设备的输出不是JSON"


def pick_device(devices, backend):
    """在某个后端的设备里挑一个：显卡选总显存最大的那块，CPU就是CPU。"""
    best = None
    for dev in devices:
        if dev.get("backend") != backend:
            continue
        desc = (dev.get("description") or "").lower()
        if backend != "cpu" and (dev.get("type") != "gpu" or any(h in desc for h in SOFTWARE_GPU_HINTS)):
            continue
        total = (dev.get("memory") or {}).get("total_bytes") or 0
        if best is None or total > best["total_bytes"]:
            best = {"index": dev.get("index", 0), "name": dev.get("description") or dev.get("name"),
                    "total_bytes": total}
    return best


def _base_cmd(runtime):
    cmd = [runtime["cli"], "--task", "tts", "--family", "qwen3_tts", "--model", runtime["model_path"],
           "--backend", runtime["backend"]]
    if runtime["backend"] != "cpu" and runtime.get("device") is not None:
        cmd += ["--device", runtime["device"]]
    for option in runtime.get("session_options") or []:
        cmd += ["--session-option", option]
    return cmd


def _run_offline(runtime, requests_path, out_dir, ids, log_path, on_done, timeout_s):
    """整份清单一个进程。语言写在清单的每段请求里（清单模式下命令行不认--language）。"""
    cmd = _base_cmd(runtime) + ["--request-sequence", requests_path, "--out-dir", out_dir, "--metrics"]
    return run_and_watch(cmd, out_dir, ids, log_path, on_done, cwd=str(Path(requests_path).parent),
                         timeout_s=timeout_s)


def _run_streaming(runtime, requests_path, out_dir, ids, log_path, on_done, timeout_s):
    """每段一个进程。先写到<id>.part.wav，成功后改名，进程中途被杀也不会留下像是完整的分段。"""
    base = Path(requests_path).parent
    out_dir = Path(out_dir)
    requests = json.loads(Path(requests_path).read_text(encoding="utf-8"))["requests"]
    started = time.monotonic()
    for req in requests:
        target = out_dir / f"{req['id']}.wav"
        if wavio.is_valid_wav(target):
            continue
        part = out_dir / f"{req['id']}.part.wav"
        cmd = _base_cmd(runtime) + ["--mode", "streaming", "--text", req["text"], "--voice-ref", req["voice_ref"],
                                    "--reference-text", req["reference_text"], "--language", req["language"],
                                    "--seed", req["seed"], "--out", part]
        seg_start = time.monotonic()
        with open(log_path, "ab") as log:
            log.write(f"== {req['id']}\n".encode("utf-8"))
            log.flush()
            try:
                code = subprocess.run([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT, cwd=str(base),
                                      timeout=timeout_s, creationflags=NO_WINDOW).returncode
            except subprocess.TimeoutExpired:
                return None, time.monotonic() - started
            if code != 0 or not wavio.is_valid_wav(part):
                return code or 1, time.monotonic() - started
            # 每段都含加载模型的时间，这正是这种跑法的真实速度
            log.write(f"metrics[{req['id']}].wall_ms={(time.monotonic() - seg_start) * 1000:.0f}\n".encode("utf-8"))
        os.replace(part, target)
        on_done(req["id"])
    return 0, time.monotonic() - started


def run_requests(runtime, requests_path, out_dir, ids, log_path, on_done, timeout_s=None):
    """按runtime.json记下的路线和跑法运行一份请求清单。返回(退出码或None表示超时, 用时秒)。"""
    runner = _run_streaming if runtime.get("mode") == "streaming" else _run_offline
    if runtime.get("qa_active"):
        def run_batch(plan, batch_dir, batch_ids, on_each):
            return runner(runtime, plan, batch_dir, batch_ids, log_path, on_each, timeout_s)
        return audiocpp_qa.run_with_qa(run_batch, runtime, requests_path, out_dir, on_done)
    return runner(runtime, requests_path, out_dir, ids, log_path, on_done, timeout_s)
