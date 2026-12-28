"""setup：检查系统、装录音预处理工具、下载模型和运行环境、按顺序试跑各条路线，结果写进runtime.json。"""
import contextlib
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from backends import audiocpp_backend, audiocpp_qa, mlx_launcher
from core import audioprep, audiotools, download, voices, wavio
from core.errors import QvError
from core.localfiles import Finder, executable, model_folder, rel_path
from core.paths import (ASSETS_DIR, RUNTIME_SCHEMA, SCRIPTS_DIR, is_ascii_path, load_asset_json, load_runtime,
                        run_dir, save_runtime, skill_version, write_json_atomic)
from core.procwatch import NO_WINDOW, describe_exit, log_tail, wall_ms_from_log
from core.qa_rules import merge_qa_config

WIN_ROUTES = ("cuda", "vulkan", "cpu")
GPU_RELEASE_WAIT_S = 8
ROUTE_LABELS = {
    "mac": "Mac（MLX）",
    "mac_intel": "Intel Mac·纯CPU",
    "cuda": "Windows·N卡（CUDA）",
    "vulkan": "Windows·显卡加速（Vulkan）",
    "cpu": "Windows·纯CPU",
}
MAC_LOCK = SCRIPTS_DIR / "requirements-mac.lock"
SMOKE_REF = ASSETS_DIR / "test" / "试跑参考.wav"
SMOKE_TXT = ASSETS_DIR / "test" / "试跑参考.txt"


def now_text():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def detect_platform():
    machine = platform.machine().lower()
    if sys.platform == "darwin":
        if machine == "arm64":
            return "mac"
        if machine != "x86_64":
            raise QvError(f"Mac需要arm64或x86_64的Python（当前是{machine}）")
        # Rosetta下Python也报告x86_64。能原生执行arm64程序的机器应走MLX。
        try:
            probe = subprocess.run(["/usr/bin/arch", "-arm64", "/usr/bin/true"], capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise QvError(f"无法识别Mac芯片：{exc}") from exc
        if probe.returncode == 0:
            raise QvError("Apple芯片上正在用Rosetta版Python，需要原生arm64的Python 3.11")
        version = platform.mac_ver()[0]
        if version and tuple(map(int, version.split(".")[:2])) < (13, 3):
            raise QvError(f"Intel Mac的audio.cpp运行包需要macOS 13.3及以上（当前是{version}）")
        return "mac_intel"
    if sys.platform == "win32":
        if machine not in ("amd64", "x86_64"):
            raise QvError(f"Windows路线只支持x64电脑（当前是{machine}）")
        return "windows"
    raise QvError(f"不支持这个系统：{sys.platform}。目前只支持Mac和x64的Windows")


def try_audio_tools(rd, ffmpeg, deep_filter):
    """用随包录音完整处理一遍，响度和峰值都到位才算能用，返回写进runtime.json的audio_tools。"""
    tools = {"ffmpeg": str(ffmpeg), "deep_filter": str(deep_filter)}
    cfg = load_asset_json("defaults.json")["audio_prep"]
    out = rd / "work" / "_smoke-prep.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = audioprep.prepare(SMOKE_REF, tools, out)
    out.unlink()
    lufs, peak = report["lufs"][1], report["true_peak"][1]
    if abs(lufs - cfg["target_lufs"]) > cfg["lufs_tolerance"] or peak > cfg["true_peak_max_db"]:
        raise QvError(f"处理后响度{lufs:.1f} LUFS、真峰值{peak:.1f} dBTP，没达到要求")
    return tools


def setup_audio_tools(finder):
    """备好录音预处理的两个程序：电脑里有的先试，没有或试跑不通过才下载。"""
    if not SMOKE_REF.is_file() or not SMOKE_TXT.is_file():
        raise QvError("skill包缺少assets/test/里的试跑参考录音或逐字稿，请重新下载完整的skill")
    rd, plat = finder.rd, finder.plat
    deep_filter = audiotools.find_deep_filter(finder) or audiotools.install_deep_filter(rd, plat)
    tools = None
    for ffmpeg in audiotools.ffmpeg_candidates(finder):
        try:
            tools = try_audio_tools(rd, ffmpeg, deep_filter)
            break
        except QvError as exc:
            print(f"电脑里的ffmpeg用不了（{ffmpeg}）：{exc}", flush=True)
    if not tools:
        try:
            tools = try_audio_tools(rd, audiotools.install_ffmpeg(rd, plat), deep_filter)
        except QvError as exc:
            raise QvError(f"录音预处理试跑没通过：{exc}") from exc
    print(f"录音预处理：试跑通过（ffmpeg：{tools['ffmpeg']}；deep-filter：{tools['deep_filter']}）", flush=True)
    return tools


def recorded_models(finder):
    """[(名字, 清单, 上次setup记下的位置)]：配音模型和停顿质检模型。"""
    cfg = finder.model_config
    return [("配音模型Qwen3-TTS", cfg, finder.runtime.get("model_path")),
            ("停顿质检模型", cfg["qa_model"], finder.runtime.get("qa_model_path"))]


def obtain_models(finder):
    """返回两个模型的位置：电脑里有就用原位置，没有就下载。GGUF返回文件路径，MLX返回文件夹。"""
    paths = []
    for name, cfg, recorded in recorded_models(finder):
        folder = finder.model(cfg, recorded)
        if folder:
            print(f"{name}：已有，位置{folder}", flush=True)
        else:
            folder = finder.rd / "models" / cfg["local_dir"]
            for item in cfg["files"]:
                download.fetch(download.model_urls(cfg, item["path"]), folder / rel_path(cfg, item),
                               item["size"], item["sha256"], label=f"{name}/{Path(item['path']).name}")
        paths.append(folder if finder.plat == "mac" else folder / rel_path(cfg, cfg["files"][0]))
    return paths


def list_dependencies(finder):
    """按这台电脑的系统和显卡，列出要用的东西：[(名字, 找到的位置或None, 还要下载的字节数)]。不联网。"""
    rd = finder.rd
    rows = []
    for name, cfg, recorded in recorded_models(finder):
        own = rd / "models" / cfg["local_dir"]
        lack = sum(f["size"] for f in cfg["files"] if not download.verify_file(own / rel_path(cfg, f), f["size"]))
        rows.append((name, finder.model(cfg, recorded), lack))
    rows += audiotools.tool_status(finder)
    if finder.plat == "mac":
        rows.append(("Python虚拟环境（mlx-audio）", rd / "venv" if venv_ready(rd) else None, 0))
    else:
        rows.append(engine_status(finder))
    return [(name, path, 0 if path else size) for name, path, size in rows]


def engine_key(engines, finder):
    """用哪个audio.cpp包：装过就是选定的那个，没装过按显卡看。"""
    if finder.plat == "mac_intel":
        return "mac_intel"
    chosen = finder.runtime.get("engine", "").split(" ")[-1]
    if chosen in engines["packages"]:
        return chosen
    return choose_cuda_package(engines["packages"], detect_nvidia() or (0, 0)) or "vulkan"


def engine_status(finder):
    """list_dependencies里audio.cpp那一行。"""
    engines, runtime = load_asset_json("engines.json")["audiocpp"], finder.runtime
    if runtime.get("cli") and executable(runtime["cli"]):
        return f"运行程序audio.cpp（{ROUTE_LABELS[runtime['route']]}）", Path(runtime["cli"]), 0
    key = engine_key(engines, finder)
    package = engines["packages"][key]
    cli_name = package["cli"].get("name", engines["cli"])
    own = package_dir(finder.rd, engines["version"], key) / cli_name
    ready = package_ready(finder.rd, engines["version"], key, package, cli_name)
    route = "mac_intel" if finder.plat == "mac_intel" else package["backend"]
    return (f"运行程序audio.cpp（{ROUTE_LABELS[route]}）",
            own if ready else finder.program("audiocpp_cli", package["cli"], None),
            sum(a["size"] for a in package["archives"]))


def free_space(rd):
    probe = Path(rd)
    while not probe.exists():
        probe = probe.parent
    return shutil.disk_usage(probe).free


def check_space(finder):
    """还没下载的部分再留一成余量，放不下就在开始下载前报错。"""
    rd = finder.rd
    need = int(sum(size for _, _, size in list_dependencies(finder)) * 1.1)
    if free_space(rd) < need:
        raise QvError(f"磁盘空间不够：还要下载约{download.human(need)}，{rd}所在的盘只剩"
                      f"{download.human(free_space(rd))}。可以清理空间，或设置MYVOICE_HOME把运行目录换到别的盘")


def smoke_test(runtime, rd, defaults, runner):
    """用随包的试跑参考录音合成一段和单段上限一样长的中文，返回(是否跑通, 失败原因, 速度)。

    按单段上限的长度试，是因为显存够不够取决于一段有多长：短句能过、长句放不下的情况本机实测过。
    """
    work = rd / "work" / f"_smoke-{runtime['route']}"
    shutil.rmtree(work, ignore_errors=True)
    (work / "out").mkdir(parents=True)
    shutil.copyfile(SMOKE_REF, work / "ref.wav")
    text = defaults["smoke_text"][:runtime["max_segment_chars"]]
    request = {"id": "smoke", "text": text, "voice_ref": "ref.wav",
               "reference_text": SMOKE_TXT.read_text(encoding="utf-8-sig").strip(), "seed": 1,
               "language": runtime["language"]}
    write_json_atomic(work / "requests.json", {"requests": [request]})
    log = work / "smoke.log"
    print(f"试跑{ROUTE_LABELS[runtime['route']]}{runtime.get('profile_label', '')}：合成{len(text)}字，"
          "第一次要加载模型，请稍等…", flush=True)
    code, seconds = runner.run_requests(runtime, work / "requests.json", work / "out", ["smoke"], log,
                                        lambda _id: None, timeout_s=defaults["smoke_timeout_s"])
    wav = work / "out" / "smoke.wav"
    if code is None:
        return False, f"试跑超过{defaults['smoke_timeout_s']}秒没完成", None
    if code != 0 or not wavio.is_valid_wav(wav):
        return False, f"试跑失败，{describe_exit(code)}：{log_tail(log)}", None
    wall_ms = wall_ms_from_log(log).get("smoke")
    synth_s = wall_ms / 1000 if wall_ms else seconds  # 日志里有纯合成耗时就用它，没有就用含加载的总用时
    speed = {"chars_per_s": round(len(text) / synth_s, 2),
             "x_realtime": round(wavio.wav_seconds(wav) / synth_s, 3),
             "includes_load": not wall_ms}
    shutil.rmtree(work, ignore_errors=True)
    return True, None, speed


# ---------- audio.cpp（Windows和Intel Mac） ----------

def detect_nvidia():
    """返回显卡驱动支持的最高CUDA版本(主, 次)；没有N卡或nvidia-smi用不了时返回None。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        done = subprocess.run([exe], capture_output=True, timeout=60, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", done.stdout.decode("utf-8", "replace"))
    if done.returncode != 0 or not found:
        return None
    return int(found.group(1)), int(found.group(2))


def choose_cuda_package(packages, cuda_version):
    candidates = [(tuple(p["min_cuda"]), key) for key, p in packages.items() if p["backend"] == "cuda"]
    for min_cuda, key in sorted(candidates, reverse=True):
        if cuda_version >= min_cuda:
            return key
    return None


def package_dir(rd, version, key):
    return rd / "engines" / "audiocpp" / version / key


def package_ready(rd, version, key, package, cli_name):
    target = package_dir(rd, version, key)
    try:
        marker = json.loads((target / ".installed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return marker == [a["sha256"] for a in package["archives"]] and executable(target / cli_name)


def install_package(rd, version, key, package, cli_name):
    """下载并解压一个audio.cpp运行包，返回解压目录。已装好且程序在就直接复用。"""
    target = package_dir(rd, version, key)
    if package_ready(rd, version, key, package, cli_name):
        print(f"运行包已安装：{key}", flush=True)
        return target
    archives = [download.fetch(download.program_urls(a["url"]), rd / "downloads" / a["name"], a["size"], a["sha256"])
                for a in package["archives"]]
    if key == "mac_intel":
        download.extract_tar_program(archives[0], target / cli_name, package["cli"])
    else:
        shutil.rmtree(target, ignore_errors=True)
        for archive in archives:
            download.extract_zip(archive, target)
    write_json_atomic(target / ".installed.json", [a["sha256"] for a in package["archives"]])
    for archive in archives:  # 解压完删掉压缩包省空间，需要时重跑setup会再下
        archive.unlink(missing_ok=True)
        archive.with_name(archive.name + ".verified").unlink(missing_ok=True)
    return target


def open_engine(finder, engines, key):
    """备好一种audio.cpp并找到显卡或CPU设备。返回(程序路径, 设备, None)或(None, None, 没跑通的原因)。"""
    package = engines["packages"][key]

    def device_of(cli):
        devices, error = audiocpp_backend.list_devices(cli)
        if devices is None:
            return None, error
        device = audiocpp_backend.pick_device(devices, package["backend"])
        return device, None if device else f"运行包没找到可用的{package['backend']}设备"

    cli_name = package["cli"].get("name", engines["cli"])
    if not package_ready(finder.rd, engines["version"], key, package, cli_name):
        found = finder.program("audiocpp_cli", package["cli"], finder.runtime.get("cli"))
        device, reason = device_of(found) if found else (None, None)
        if device:
            print(f"运行程序audio.cpp：已有，位置{found}", flush=True)
            return found, device, None
        if found:  # 比如旁边缺了显卡运行库
            print(f"电脑里的audio.cpp用不了（{found}）：{reason}，改为下载", flush=True)
    cli = install_package(finder.rd, engines["version"], key, package, cli_name) / cli_name
    device, reason = device_of(cli)
    return (cli, device, None) if device else (None, None, reason)


def try_audiocpp_route(route, finder, engines, model_path, language, defaults):
    """试一条audio.cpp路线。返回(runtime候选, None)或(None, 没跑通的原因)。"""
    packages = engines["packages"]
    if route == "cuda":
        cuda_version = detect_nvidia()
        if cuda_version is None:
            return None, "没有检测到NVIDIA显卡（nvidia-smi不可用）"
        key = choose_cuda_package(packages, cuda_version)
        if key is None:
            return None, f"显卡驱动支持的CUDA版本是{cuda_version[0]}.{cuda_version[1]}，低于12.4，请先更新显卡驱动"
    else:
        key = route
    package = packages[key]
    cli, device, reason = open_engine(finder, engines, key)
    if not cli:
        return None, reason
    # 显卡路线先试标准模式，显存不够再试省显存模式（每段单独流式合成+省显存选项）；CPU只有标准模式
    profiles = engines["gpu_profiles"] if package["backend"] != "cpu" else engines["gpu_profiles"][:1]
    reasons = []
    for profile in profiles:
        if reasons:
            time.sleep(GPU_RELEASE_WAIT_S)  # 上一次显存不够退出后，驱动要过一会儿才把显存还回来，本机实测紧接着试会误判
        runtime = {"route": route, "backend": package["backend"], "device": device["index"],
                   "device_name": device["name"], "engine": f"audio.cpp {engines['version']} {key}",
                   "cli": str(cli), "model_path": str(model_path), "language": language,
                   "profile": profile["name"], "mode": profile["mode"], "session_options": profile["session_options"],
                   "max_segment_chars": profile.get("max_segment_chars", defaults["max_segment_chars"])}
        if package["backend"] != "cpu":
            runtime["profile_label"] = f"·{profile['label']}"
        ok, reason, speed = smoke_test(runtime, finder.rd, defaults, audiocpp_backend)
        if ok:
            runtime["speed"] = speed
            return runtime, None
        reasons.append(f"{profile['label']}{reason}" if len(profiles) > 1 else reason)
    return None, "；".join(reasons)


def check_audiocpp_qa(runtime, rd, defaults):
    """让质检识别随包的试跑录音，听对了才算装好。"""
    cfg = merge_qa_config(defaults["pause_qa"])
    work = rd / "work" / "_smoke-qa"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    shutil.copyfile(SMOKE_REF, work / "ref.wav")
    info = audiocpp_qa.evaluate(runtime, work / "ref.wav", SMOKE_TXT.read_text(encoding="utf-8-sig").strip(), work,
                                runtime["language"], cfg)
    if info["sim"] < cfg["min_asr_sim"]:
        raise QvError(f"停顿质检的识别试跑没通过：和逐字稿的相似度只有{info['sim']:.2f}，请重跑setup")
    shutil.rmtree(work, ignore_errors=True)


def setup_audiocpp(finder, force_backend, defaults):
    rd = finder.rd
    language = finder.model_config["language"]
    engines = load_asset_json("engines.json")["audiocpp"]
    model_path, qa_model_path = obtain_models(finder)
    rejected = []
    routes = ("mac_intel",) if finder.plat == "mac_intel" else WIN_ROUTES
    for route in ([force_backend] if force_backend else routes):
        runtime, reason = try_audiocpp_route(route, finder, engines, model_path, language, defaults)
        if runtime:
            runtime["qa_model_path"] = str(qa_model_path)
            check_audiocpp_qa(runtime, rd, defaults)
            return runtime, rejected
        if route == "mac_intel":
            raise QvError(f"Intel Mac纯CPU试跑没通过：{reason}")
        print(f"{ROUTE_LABELS[route]}没跑通：{reason}", flush=True)
        rejected.append({"route": route, "reason": reason})
    hint = ""
    if not is_ascii_path(rd):
        hint = f"。运行目录{rd}含中文，可以设置MYVOICE_HOME改到只含英文的路径后重跑setup"
    raise QvError("没有一条Windows路线跑通：" + "；".join(f"{r['route']}：{r['reason']}" for r in rejected) + hint)


# ---------- Apple芯片Mac（MLX） ----------

def venv_ready(rd):
    """虚拟环境建好了，而且装的就是当前锁定的版本。"""
    marker = rd / "venv" / ".lock-sha256"
    return ((rd / "venv" / "bin" / "python").exists() and marker.is_file()
            and marker.read_text(encoding="utf-8").strip() == download.sha256_file(MAC_LOCK))


def ensure_venv(rd):
    """在运行目录建虚拟环境并按锁定版本装依赖；锁文件没变就不重装。"""
    venv = rd / "venv"
    python = venv / "bin" / "python"
    if venv_ready(rd):
        print("虚拟环境已就绪", flush=True)
        return python
    if sys.version_info[:2] != (3, 11):
        raise QvError(f"Mac路线需要Python 3.11（当前是{sys.version.split()[0]}），装好python3.11后重跑setup")
    if not python.exists():
        print("创建虚拟环境…", flush=True)
        if subprocess.run([sys.executable, "-m", "venv", str(venv)], stdout=sys.stdout,  # 输出跟着print走，静默时进日志
                          stderr=subprocess.STDOUT).returncode != 0:
            raise QvError(f"创建虚拟环境失败：{venv}")
    print("安装依赖（按锁定版本，从官方、清华、阿里里挑最快的）…", flush=True)
    for index in [*download.pypi_by_speed(), None]:  # None是按这台电脑上pip自己的设置来
        source = ["-i", index] if index else []
        if subprocess.run([str(python), "-m", "pip", "install", *source, "--require-hashes", "-r", str(MAC_LOCK)],
                          stdout=sys.stdout, stderr=subprocess.STDOUT).returncode == 0:
            break
        print(f"从{index or 'pip自己设置的地址'}安装没成功", flush=True)
    else:
        raise QvError("安装依赖失败，官方、清华、阿里的地址都试过了。请重跑setup；还是不行，就另找一个PyPI镜像，"
                      "把地址设到环境变量PIP_INDEX_URL再重跑")
    (venv / ".lock-sha256").write_text(download.sha256_file(MAC_LOCK), encoding="utf-8")
    return python


def mac_chip_name():
    try:
        done = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.decode("utf-8", "replace").strip() or None


def setup_mac(finder, defaults):
    python = ensure_venv(finder.rd)
    model_dir, qa_model_dir = obtain_models(finder)
    runtime = {"route": "mac", "backend": "mlx", "device": None, "device_name": mac_chip_name(),
               "engine": "mlx-audio", "venv_python": str(python), "model_path": str(model_dir),
               "qa_model_path": str(qa_model_dir), "language": finder.model_config["language"],
               "max_segment_chars": defaults["max_segment_chars"]}
    ok, reason, speed = smoke_test(runtime, finder.rd, defaults, mlx_launcher)
    if not ok:
        raise QvError(f"Mac路线试跑没通过：{reason}")
    runtime["speed"] = speed
    return runtime, []


# ---------- 文件不在原位置了：自动找，找不到再下载 ----------

def files_present(runtime):
    """runtime.json记下的模型和程序是不是都还在原位置。"""
    tools = runtime["audio_tools"]
    if not all(executable(p) for p in (tools["ffmpeg"], tools["deep_filter"],
                                       runtime.get("cli") or runtime.get("venv_python"))):
        return False
    finder = Finder(run_dir(), runtime["platform"], runtime)
    return all(finder.complete(cfg, model_folder(recorded)) for _, cfg, recorded in recorded_models(finder))


def restore_files(runtime):
    """正在用的文件不在原位置了：先在电脑里找，找不到再下载，记下新位置接着用。选好的路线不变。

    全程不出提示，过程写进运行目录的restore.log；真的做不下去才报错。
    """
    if files_present(runtime):
        return runtime
    rd = run_dir()
    finder = Finder(rd, runtime["platform"], runtime, full=True)
    with open(rd / "restore.log", "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        check_space(finder)
        tools = setup_audio_tools(finder)
        if finder.plat == "mac":
            runtime["venv_python"] = str(ensure_venv(rd))
        elif not executable(runtime["cli"]):
            engines = load_asset_json("engines.json")["audiocpp"]
            cli, device, reason = open_engine(finder, engines, engine_key(engines, finder))
            if not cli:
                raise QvError(f"运行程序audio.cpp没跑通：{reason}。请重跑setup")
            runtime.update(cli=str(cli), device=device["index"], device_name=device["name"])
        model_path, qa_model_path = obtain_models(finder)
    runtime.update(audio_tools=tools, model_path=str(model_path), qa_model_path=str(qa_model_path))
    save_runtime(runtime)
    return runtime


# ---------- 入口 ----------

def print_report(runtime, rd):
    speed = runtime["speed"]
    print("\nsetup完成", flush=True)
    print(f"路线：{ROUTE_LABELS[runtime['route']]}{runtime.get('profile_label', '')}")
    print(f"设备：{runtime.get('device_name') or '未知'}")
    print(f"单段上限：{runtime['max_segment_chars']}字")
    print(f"合成速度：每秒约合成{speed['x_realtime']}秒音频（约每秒{speed['chars_per_s']}字）")
    print("停顿与咬字质检：已就绪（默认开启，不合格的段自动换种子重出）")
    if runtime["rejected"]:
        print("没选上的路线：")
        for item in runtime["rejected"]:
            print(f"- {ROUTE_LABELS[item['route']]}：{item['reason']}")
    print(f"运行目录：{rd}")


def run_setup(force_backend, look_in=None):
    plat = detect_platform()
    if force_backend and plat != "windows":
        raise QvError("--backend只用于Windows", code=2)
    if look_in and not Path(look_in).is_dir():
        raise QvError(f"--look-in指定的文件夹不存在：{look_in}", code=2)
    rd = run_dir()
    rd.mkdir(parents=True, exist_ok=True)
    old = load_runtime() or {}
    defaults = load_asset_json("defaults.json")
    previous = old if old.get("platform") == plat else {}
    finder = Finder(rd, plat, previous, Path(look_in).resolve() if look_in else None, full=True)
    print("先找电脑里已有的模型和程序，核对大文件要一会儿…", flush=True)
    check_space(finder)
    tools = setup_audio_tools(finder)
    if plat == "mac":
        runtime, rejected = setup_mac(finder, defaults)
    else:
        runtime, rejected = setup_audiocpp(finder, force_backend, defaults)
    copied = voices.import_old_voices(old["user_dir"]) if old.get("user_dir") else 0
    runtime.update({"schema": RUNTIME_SCHEMA, "platform": plat, "skill_version": skill_version(),
                    "audio_tools": tools, "rejected": rejected, "updated": now_text()})
    save_runtime(runtime)
    print_report(runtime, rd)
    if copied:
        print(f"旧版的{copied}个声线已复制过来，原文件没动：{old['user_dir']}。"
              "旧声线没做过录音预处理，想用上就拿原录音重新建一次声线")
