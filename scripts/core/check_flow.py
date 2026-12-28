"""check：不联网，看这台电脑是什么设备、要用的东西哪些已经有了、还缺什么，最后一行给出结论。"""
import platform

from core import download, voices
from core.localfiles import Finder
from core.paths import RUNTIME_SCHEMA, load_asset_json, load_runtime, run_dir
from core.setup_flow import (ROUTE_LABELS, choose_cuda_package, detect_nvidia, detect_platform, free_space,
                             list_dependencies, mac_chip_name)


def _device_text(plat):
    """还没装过时，说清楚这台电脑会走哪条路。"""
    if plat == "mac":
        return f"{mac_chip_name() or 'Apple芯片'}，用MLX"
    if plat == "mac_intel":
        return f"{mac_chip_name() or 'Intel芯片'}，用audio.cpp纯CPU"
    cuda = detect_nvidia()
    if cuda is None:
        return "没有检测到N卡，安装时先试AMD或Intel显卡加速（Vulkan），跑不通再用CPU"
    version = f"N卡，驱动支持CUDA {cuda[0]}.{cuda[1]}"
    if choose_cuda_package(load_asset_json("engines.json")["audiocpp"]["packages"], cuda):
        return f"{version}，用CUDA"
    return f"{version}，低于12.4用不了CUDA。更新显卡驱动后再安装会快很多，不更新就先试Vulkan再试CPU"


def _state_text(path, size, rd):
    if not path:
        return f"缺，约{download.human(size)}" if size else "缺，安装时另外下载"
    return "已装" if rd in path.parents else f"电脑里已有，不用下载（{path}）"


def run_check():
    plat = detect_platform()
    rd = run_dir()
    runtime = load_runtime() or {}
    if runtime.get("platform") != plat:
        runtime = {}
    installed = runtime.get("schema") == RUNTIME_SCHEMA
    systems = {"mac": "Mac（Apple芯片）", "mac_intel": "Mac（Intel芯片）", "windows": "Windows x64"}
    print(f"系统：{systems[plat]}，Python {platform.python_version()}")
    if installed:
        print(f"设备：{runtime.get('device_name') or '未知'}，路线{ROUTE_LABELS[runtime['route']]}")
    else:
        print(f"设备：{_device_text(plat)}")
    rows = list_dependencies(Finder(rd, plat, runtime, search=not installed))  # 装过的只看正在用的还在不在
    for name, path, size in rows:
        print(f"- {name}：{'用到时自动备好' if installed and not path else _state_text(path, size, rd)}")
    if installed:
        print(f"结论：已就绪，不用安装。已建{len(voices.list_voices())}个声线")
        return
    need = sum(size for _, _, size in rows)
    detail = f"还要下载约{download.human(need)}，所在的盘剩余{download.human(free_space(rd))}" if need else "模型和程序都不用下载"
    print(f"结论：需要运行setup，{detail}。安装位置：{rd}")
