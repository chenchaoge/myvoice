"""录音预处理用到的两个外部程序：ffmpeg（转格式、量响度、滤波、压缩、统一音量）和deep-filter（AI降噪）。

电脑里已有的直接用；没有的在setup时按assets/tools.json里写死的地址、大小、SHA-256下载，装进运行目录的tools/。
之后只在本机运行，不联网。
"""
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from core import download
from core.errors import QvError
from core.localfiles import executable
from core.paths import load_asset_json, write_json_atomic
from core.procwatch import NO_WINDOW, describe_exit

TOOLS_SUBDIR = "tools"


def _make_executable(path):
    """Mac上解压或下载来的程序没有执行权限，补上；Windows不用。"""
    if sys.platform != "win32":
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _downloaded_ffmpeg(rd, cfg):
    """运行目录里下载好的ffmpeg；没有时返回None。"""
    target = rd / TOOLS_SUBDIR / "ffmpeg" / cfg["version"]
    try:
        marker = json.loads((target / ".installed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    exe = target / cfg["exe"]
    return exe if marker == cfg["archive"]["sha256"] and executable(exe) else None


def ffmpeg_candidates(finder):
    """不用下载就能试的ffmpeg，按顺序：运行目录里的、电脑里装好的。"""
    own = _downloaded_ffmpeg(finder.rd, load_asset_json("tools.json")["ffmpeg"][finder.plat])
    recorded = finder.runtime.get("audio_tools", {}).get("ffmpeg")
    return [own] if own else finder.ffmpegs(recorded)


def install_ffmpeg(rd, plat):
    """下载并解压ffmpeg，返回程序路径。"""
    cfg = load_asset_json("tools.json")["ffmpeg"][plat]
    archive_cfg = cfg["archive"]
    target = rd / TOOLS_SUBDIR / "ffmpeg" / cfg["version"]
    exe = target / cfg["exe"]
    archive = download.fetch(download.program_urls(archive_cfg["url"]), rd / "downloads" / archive_cfg["name"],
                             archive_cfg["size"], archive_cfg["sha256"])
    shutil.rmtree(target, ignore_errors=True)
    download.extract_zip(archive, target)
    if not exe.is_file():
        raise QvError(f"ffmpeg压缩包里没找到程序：{cfg['exe']}")
    _make_executable(exe)
    write_json_atomic(target / ".installed.json", archive_cfg["sha256"])
    archive.unlink(missing_ok=True)  # 解压完删掉压缩包省空间，需要时重跑setup会再下
    archive.with_name(archive.name + ".verified").unlink(missing_ok=True)
    return exe


def _own_deep_filter(rd, cfg):
    return rd / TOOLS_SUBDIR / "deep-filter" / cfg["name"]


def find_deep_filter(finder):
    """运行目录里的或电脑里已有的deep-filter；都没有时返回None。"""
    cfg = load_asset_json("tools.json")["deep_filter"][finder.plat]
    own = _own_deep_filter(finder.rd, cfg)
    if download.verify_file(own, cfg["size"], cfg["sha256"] if finder.full else None) and os.access(own, os.X_OK):
        return own
    return finder.program("deep-filter", cfg, finder.runtime.get("audio_tools", {}).get("deep_filter"))


def install_deep_filter(rd, plat):
    """deep-filter是单个程序文件，下载校验后直接用。"""
    cfg = load_asset_json("tools.json")["deep_filter"][plat]
    exe = _own_deep_filter(rd, cfg)
    download.fetch(download.program_urls(cfg["url"]), exe, cfg["size"], cfg["sha256"])
    _make_executable(exe)
    return exe


def tool_status(finder):
    """[(名字, 找到的位置或None, 下载字节数)]，不联网。"""
    cfg = load_asset_json("tools.json")
    return [("ffmpeg（录音预处理用）", next(iter(ffmpeg_candidates(finder)), None),
             cfg["ffmpeg"][finder.plat]["archive"]["size"]),
            ("降噪程序deep-filter", find_deep_filter(finder), cfg["deep_filter"][finder.plat]["size"])]


def run_tool(cmd, what, timeout_s):
    """运行一个外部程序，失败时把原因翻成中文。返回CompletedProcess（stdout、stderr是字节）。"""
    try:
        done = subprocess.run([str(c) for c in cmd], capture_output=True, timeout=timeout_s,
                              creationflags=NO_WINDOW, env={**os.environ, "AV_LOG_FORCE_NOCOLOR": "1"})
    except subprocess.TimeoutExpired as exc:
        raise QvError(f"{what}超过{timeout_s}秒没完成") from exc
    except OSError as exc:
        raise QvError(f"{what}启动失败：{exc}") from exc
    if done.returncode != 0:
        lines = [ln.strip() for ln in done.stderr.decode("utf-8", "replace").splitlines() if ln.strip()]
        raise QvError(f"{what}失败，{describe_exit(done.returncode)}：{' / '.join(lines[-3:])}")
    return done


def ffmpeg(tools, args, what, timeout_s, quiet=True):
    """运行ffmpeg。quiet时只输出错误；量响度要读它打印的结果，就传quiet=False。"""
    level = ["-v", "error"] if quiet else []
    return run_tool([tools["ffmpeg"], "-hide_banner", "-nostats", "-nostdin", "-y", *level, *args], what, timeout_s)


def deep_filter(tools, src, out_dir, atten_lim_db, timeout_s):
    """deep-filter降噪：-D补偿模型延迟，-a限制最多压低多少dB。输出文件和输入同名，放在out_dir里。"""
    run_tool([tools["deep_filter"], "-D", "-a", f"{atten_lim_db:g}", "-o", out_dir, src], "deep-filter降噪", timeout_s)
    out = Path(out_dir) / Path(src).name
    if not out.is_file():
        raise QvError(f"deep-filter没有输出文件：{out}")
    return out
