"""找电脑里已经有的模型和程序：找到就记下它原来的位置直接用，不复制、不改动；找不到的才由setup下载。

除了ffmpeg，都要和清单里的文件一模一样才用。查找顺序：运行目录、上次setup记下的位置、常见的模型缓存文件夹或PATH、
用户指定的文件夹、各个盘的前几层文件夹。
"""
import ctypes
import hashlib
import os
import string
import sys
import time
from pathlib import Path

from core import download
from core.paths import load_asset_json

SCAN_DEPTH = 5  # 每个盘往下看几层文件夹
SCAN_LIMIT_S = 20  # 扫各个盘最多花多久，没扫完的当作没有
SKIP_DIRS = {"windows", "windows.old", "program files", "program files (x86)", "programdata", "appdata", "recovery",
             "system volume information", "node_modules", "site-packages", "temp", "tmp"}
MAC_SKIP_DIRS = {"library", "desktop", "documents", "downloads", "movies", "music", "pictures"}  # 读这些会弹授权窗口
OPTIONAL_FILES = {"README.md"}  # 说明文件，别的软件下载模型时常常不带


def rel_path(cfg, item):
    """文件在模型文件夹里的相对路径。GGUF配音模型在仓库里多套了一层同名文件夹，这里去掉。"""
    return item["path"].removeprefix(cfg["local_dir"] + "/")


def model_folder(recorded):
    """runtime.json里记的模型位置：MLX记的是文件夹，GGUF记的是文件。"""
    path = Path(recorded)
    return path.parent if path.suffix == ".gguf" else path


def exe_name(name):
    return f"{name}.exe" if sys.platform == "win32" else name


def executable(path):
    return Path(path).is_file() and os.access(path, os.X_OK)


def path_dirs():
    """PATH里的文件夹，只要绝对路径。AI工具在Mac上启动的终端常常不带Homebrew，补上它的两个位置。"""
    extra = [] if sys.platform == "win32" else ["/opt/homebrew/bin", "/usr/local/bin"]
    return [Path(d) for d in [d for d in os.environ.get("PATH", "").split(os.pathsep) if os.path.isabs(d)] + extra]


def _snapshots(repo_dir):
    return sorted((repo_dir / "snapshots").glob("*"))


def cache_dirs(repo):
    """Hugging Face、ModelScope、LM Studio存放这个模型仓库的文件夹。"""
    home, env = Path.home(), os.environ
    org, name = repo.split("/")
    hf_home = Path(env.get("HF_HOME") or Path(env.get("XDG_CACHE_HOME") or home / ".cache") / "huggingface")
    hubs = [env.get("HF_HUB_CACHE"), env.get("HUGGINGFACE_HUB_CACHE"), hf_home / "hub"]
    found = [snap for hub in hubs if hub for snap in _snapshots(Path(hub).expanduser() / f"models--{org}--{name}")]
    for root in (env.get("MODELSCOPE_CACHE"), home / ".cache" / "modelscope"):
        for base in ("models", "hub/models") if root else ():
            models = Path(root).expanduser() / base
            found += _snapshots(models / f"{org}--{name}")
            found += [models / org / name, models / org / name.replace(".", "___")]
    return found + [home / ".lmstudio" / "models" / org / name, home / ".cache" / "lm-studio" / "models" / org / name]


def scan_roots():
    """从哪些地方往下扫：Windows是各个本机硬盘，Mac是用户主文件夹。"""
    if sys.platform != "win32":
        return [Path.home()]
    return [Path(f"{c}:\\") for c in string.ascii_uppercase if ctypes.windll.kernel32.GetDriveTypeW(f"{c}:\\") == 3]


def walk(roots, wanted, skip=(), depth=None, limit_s=None):
    """逐层往下看文件夹，返回名字符合wanted的文件和文件夹。depth为None表示一直看到底。"""
    hits, level, begin = [], [str(r) for r in roots], time.monotonic()
    while level and depth != 0:
        below = []
        for folder in level:
            if limit_s and time.monotonic() - begin > limit_s:
                return hits
            try:
                with os.scandir(folder) as entries:
                    for entry in entries:
                        name = entry.name.lower()
                        if wanted(name):
                            hits.append(Path(entry.path))
                        if entry.is_dir(follow_symlinks=False) and name not in skip and name[0] not in ".$":
                            below.append(entry.path)
            except OSError:  # 没有权限的文件夹跳过
                continue
        level, depth = below, None if depth is None else depth - 1
    return hits


class Finder:
    """一次check或setup用一个。模型平时只比大小；full=True时再核对SHA-256，核对过的记在运行目录里，下次不重算。

    search=False时只看运行目录和上次记下的位置，不到别处找。
    """

    def __init__(self, rd, plat, runtime, look_in=None, full=False, search=True):
        self.rd, self.plat, self.runtime = rd, plat, runtime
        # Intel Mac和Windows共用同一份GGUF模型清单。
        self.model_config = load_asset_json("model.json")["windows" if plat == "mac_intel" else plat]
        self.look_in, self.full, self.search = look_in, full, search
        self._look_in_hits = self._disk_hits = None

    # ---------- 模型 ----------

    def model(self, cfg, recorded):
        """返回模型所在的文件夹；没有或不全时返回None。recorded是runtime.json里记的位置。"""
        return next((folder for folder in self._model_folders(cfg, recorded) if self.complete(cfg, folder)), None)

    def complete(self, cfg, folder):
        """文件夹里是不是这个模型，而且文件齐全。"""
        files = [f for f in cfg["files"] if f["path"] not in OPTIONAL_FILES]
        if not all(self._same_model_file(folder / rel_path(cfg, f), f) for f in files):
            return False
        weights = {rel_path(cfg, f) for f in files if f["path"].endswith(".safetensors")}
        return not weights or {p.name for p in folder.glob("*.safetensors")} <= weights  # 混着别的模型的权重，加载时会串

    def _model_folders(self, cfg, recorded):
        yield self.rd / "models" / cfg["local_dir"]
        if recorded:
            yield model_folder(recorded)
        if not self.search:
            return
        for folder in cache_dirs(cfg["repo"]):
            yield from (folder, folder / cfg["local_dir"])
        main, repo_dir = self._model_names(cfg)
        for hit in self._elsewhere():
            if hit.name.lower() == main:
                yield hit.parent
            elif hit.name.lower() == repo_dir:
                for folder in _snapshots(hit):
                    yield from (folder, folder / cfg["local_dir"])

    @staticmethod
    def _model_names(cfg):
        """扫文件夹时认模型用的两个名字：最大的那个文件，和Hugging Face缓存里的仓库文件夹。"""
        main = max(cfg["files"], key=lambda f: f["size"])["path"].split("/")[-1]
        return main.lower(), f"models--{cfg['repo'].replace('/', '--')}".lower()

    def _same_model_file(self, path, item):
        stamp = None
        if self.rd not in path.parents:  # 别的软件的文件夹里不留核对记录
            stamp = self.rd / "verified" / f"{hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:16]}.json"
        return download.verify_file(path, item["size"], item.get("sha256") if self.full else None, stamp)

    # ---------- 程序 ----------

    def program(self, name, item, recorded):
        """返回和清单一模一样的程序；没有时返回None。name是文件名开头，后面带版本号的也认。"""
        def match(path):
            return (path.name.lower().startswith(name) and executable(path) and path.stat().st_size == item["size"]
                    and download.sha256_file(path) == item["sha256"])

        near = [Path(recorded)] if recorded else []
        if self.search:
            near += [d / n for d in path_dirs() for n in {exe_name(name), item.get("name", exe_name(name))}]
        return next((p for p in near if match(p)), None) or next((p for p in self._elsewhere() if match(p)), None)

    def ffmpegs(self, recorded):
        """电脑里装好的ffmpeg，版本不限，能不能用由setup试跑决定。扫盘扫到的不算：多半是别的软件自带的，会随它升级消失。"""
        near = [Path(recorded)] if recorded else []
        if self.search:
            near += [d / exe_name("ffmpeg") for d in path_dirs()]
            near += [p for p in self._in_look_in() if p.name.lower() == exe_name("ffmpeg")]
        return list(dict.fromkeys(p for p in near if executable(p)))

    # ---------- 扫文件夹 ----------

    def _wanted(self, name):
        cfg = self.model_config
        return (name in {exe_name("ffmpeg"), exe_name("audiocpp_cli")} or name.startswith("deep-filter")
                or name in self._model_names(cfg) or name in self._model_names(cfg["qa_model"]))

    def _in_look_in(self):
        if self._look_in_hits is None:
            self._look_in_hits = walk([self.look_in], self._wanted) if self.look_in else []
        return self._look_in_hits

    def _elsewhere(self):
        """用户指定的文件夹和各个盘里的候选。扫盘最慢，前面都没找到才扫，而且只扫一次。"""
        if not self.search:
            return
        yield from self._in_look_in()
        if self._disk_hits is None:
            skip = SKIP_DIRS if sys.platform == "win32" else SKIP_DIRS | MAC_SKIP_DIRS
            self._disk_hits = walk(scan_roots(), self._wanted, skip, SCAN_DEPTH, SCAN_LIMIT_S)
        yield from self._disk_hits
