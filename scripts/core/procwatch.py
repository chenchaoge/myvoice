"""运行合成进程：输出写进日志文件，轮询输出目录报告每段完成，进程结束后返回结果。"""
import re
import subprocess
import time
from pathlib import Path

from core import wavio

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # Windows上不弹黑框，其他系统是0
RE_WALL = re.compile(r"metrics\[([^\]]+)\]\.wall_ms\s*[=:]\s*([0-9.]+)")


def run_and_watch(cmd, out_dir, ids, log_path, on_done, cwd=None, timeout_s=None):
    """运行cmd，ids里每出现一个完整的<id>.wav就调用on_done(id)。返回(退出码或None表示超时, 用时秒)。"""
    out_dir = Path(out_dir)
    seen = {i for i in ids if wavio.is_valid_wav(out_dir / f"{i}.wav")}
    start = time.monotonic()
    with open(log_path, "ab") as log:
        proc = subprocess.Popen([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT,
                                cwd=cwd, creationflags=NO_WINDOW)
        try:
            while True:
                code = proc.poll()
                for seg_id in ids:
                    if seg_id not in seen and (out_dir / f"{seg_id}.wav").exists():
                        if code is not None or wavio.is_valid_wav(out_dir / f"{seg_id}.wav"):
                            seen.add(seg_id)
                            on_done(seg_id)
                if code is not None:
                    return code, time.monotonic() - start
                if timeout_s and time.monotonic() - start > timeout_s:
                    return None, time.monotonic() - start
                time.sleep(1)
        finally:
            if proc.poll() is None:  # 超时、被打断或on_done出错时，别把合成进程留在后台
                proc.kill()
                proc.wait()


def wall_ms_from_log(log_path):
    """从日志里读每段的纯合成耗时（不含加载模型），两个后端都按metrics[id].wall_ms的写法输出。"""
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    return {m.group(1): float(m.group(2)) for m in RE_WALL.finditer(text)}


CRASH_CODES = {
    0xC000001D: "程序崩溃：这颗CPU不支持运行包里的某些指令",
    0xC0000005: "程序崩溃：内存访问错误（常见于显卡驱动问题）",
    0xC0000409: "程序崩溃：运行中检测到异常",
}


def describe_exit(code):
    """把Windows崩溃码翻成人话；普通退出码原样返回。"""
    if code is None:
        return "超时"
    reason = CRASH_CODES.get(code & 0xFFFFFFFF)
    return f"{reason}（退出码0x{code & 0xFFFFFFFF:08X}）" if reason else f"退出码{code}"


def log_tail(log_path, lines=3):
    """报错时说明原因：优先挑日志里带failed或error的行，没有就取最后几行。"""
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    kept = [ln.strip() for ln in text.splitlines() if ln.strip()]
    errors = [ln for ln in kept if re.search(r"fail|error|illegal", ln, re.I)]
    return "\n".join((errors or kept)[-lines:])
