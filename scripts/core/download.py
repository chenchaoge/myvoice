"""下载与校验：原站连不上或太慢时自动换镜像，断点续传，大小与SHA-256校验，安全解压。只有setup和自动补下载时联网。"""
import hashlib
import http.client
import json
import os
import shutil
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from core.errors import QvError
from core.paths import skill_version

CHUNK = 1024 * 1024
SEGMENT = 64 * 1024 * 1024  # 分段下载时每次请求的大小
TIMEOUT_S = 20  # 连不上或没有数据超过20秒，就换地址
SLOW_WINDOW_S = 20  # 每20秒看一次这条连接的速度
SLOW_BYTES_PER_S = 256 * 1024  # 低于每秒256KB就换地址
RETRIES = 3  # 每个地址最多连续失败几次
GITHUB_MIRRORS = ("https://gh-proxy.com/", "https://ghproxy.net/")  # 用法是加在GitHub原地址前面
PYPI = (  # (给pip用的地址, 同一个站放安装包的地址)：官方、清华、阿里
    ("https://pypi.org/simple/", "https://files.pythonhosted.org/packages/"),
    ("https://pypi.tuna.tsinghua.edu.cn/simple/", "https://pypi.tuna.tsinghua.edu.cn/packages/"),
    ("https://mirrors.aliyun.com/pypi/simple/", "https://mirrors.aliyun.com/pypi/packages/"),
)
PYPI_PROBE = ("07/b3/ddfec4c96dec0665e71b5d3df9137959e934888d392fa491532b90e8ba12/"
              "transformers-5.27.1-py3-none-any.whl")  # 测速用，三个站都有的一个安装包
PROBE_BYTES, PROBE_S = 4 * CHUNK, 5  # 每个站最多下4MB、最多测5秒
NET_ERRORS = (OSError, http.client.HTTPException)
_trouble = Counter()  # 这次运行里每个网站出过多少问题，下载时先用问题最少的


class _WrongFile(OSError):
    """这个地址给的不是要下的那个文件。"""


def model_urls(cfg, path):
    """一个模型文件的下载地址，按顺序：Hugging Face（设了HF_ENDPOINT就用它）、魔搭、hf-mirror。"""
    hub, name = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/"), urllib.parse.quote(path)
    tail = f"{cfg['repo']}/resolve/{cfg['revision']}/{name}"
    modelscope = f"https://modelscope.cn/models/{cfg['modelscope']}/resolve/master/{name}"
    return list(dict.fromkeys([f"{hub}/{tail}", modelscope, f"https://hf-mirror.com/{tail}"]))


def program_urls(url):
    """一个程序的下载地址：GitHub上的加上国内加速站，别的网站只有原地址。"""
    return [url] + [mirror + url for mirror in GITHUB_MIRRORS if url.startswith("https://github.com/")]


def pypi_by_speed():
    """PyPI官方和国内镜像，按实际下载速度从快到慢排；连不上的不要。"""
    speed = {}
    for index, packages in PYPI:
        got, begin = 0, time.monotonic()
        try:
            with urllib.request.urlopen(packages + PYPI_PROBE, timeout=TIMEOUT_S) as resp:
                while got < PROBE_BYTES and time.monotonic() - begin < PROBE_S:
                    block = resp.read(CHUNK // 16)
                    if not block:
                        break
                    got += len(block)
        except NET_ERRORS:
            continue
        speed[index] = got / (time.monotonic() - begin)
    return sorted(speed, key=speed.get, reverse=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _stamp_path(path):
    return path.with_name(path.name + ".verified")


def verify_file(path, size=None, sha256=None, stamp=None):
    """大小对得上、哈希对得上才算完好；算过的哈希记在旁边（或stamp指定的位置），文件没变就不重算。"""
    path = Path(path)
    if not path.is_file():
        return False
    stat = path.stat()
    if size is not None and stat.st_size != size:
        return False
    if not sha256:
        return True
    stamp = stamp or _stamp_path(path)
    key = {"size": stat.st_size, "mtime": stat.st_mtime_ns, "sha256": sha256}
    try:
        if json.loads(stamp.read_text(encoding="utf-8")) == key:
            return True
    except (OSError, ValueError):
        pass
    if sha256_file(path) != sha256:
        return False
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps(key), encoding="utf-8")
    return True


def human(n):
    return f"{n / 1024 ** 3:.2f}GB" if n >= 1024 ** 3 else f"{n / 1024 ** 2:.0f}MB"


def _site(url):
    return urllib.parse.urlsplit(url).netloc


def fetch(urls, dest, size, sha256, label=None):
    """下载到dest并校验。urls是同一个文件的几个地址，前一个不行就换下一个，进度保留。

    已有完好文件直接复用；中断后再跑会从断点接着下。
    """
    dest, urls = Path(dest), list(urls)
    label = label or dest.name
    part = dest.with_name(dest.name + ".part")
    if verify_file(dest, size, sha256):
        print(f"已存在并核验通过：{label}", flush=True)
        part.unlink(missing_ok=True)
        return dest
    if dest.is_file():
        print(f"位置上的文件和需要的不一样，重新下载：{dest}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    while True:
        url = min(urls, key=lambda u: _trouble[_site(u)])  # 一样多时取排在前面的，所以没出过问题就用原站
        before = part.stat().st_size if part.exists() else 0
        try:
            _download(url, part, size, label)
            if sha256_file(part) != sha256:
                part.unlink()
                raise _WrongFile("内容和需要的文件不一样")
            break
        except NET_ERRORS as exc:
            grew = part.exists() and part.stat().st_size > before
            _trouble[_site(url)] += 1 if grew else 10  # 只是慢的，比连不上的先用
            failures = 0 if grew else failures + 1  # 这次有进展就不算失败，只有连续几次毫无进展才放弃
            if isinstance(exc, _WrongFile):
                urls.remove(url)
            if not urls or failures >= RETRIES * len(urls):
                raise QvError(f"下载失败：{label}，能用的地址都试过了（最后一次：{exc}）。重跑同一条命令会从断点继续；"
                              f"还是不行，就另外找到这个文件，放到{dest}再重跑"
                              f"（文件大小{size}字节，SHA-256：{sha256}）") from exc
            wait = 3 * (failures // len(urls))  # 每个地址都试过一轮，才停一下再试
            print(f"下载中断，换个地址接着下：{label}（{_site(url)}：{exc}）", flush=True)
            time.sleep(wait)
    os.replace(part, dest)
    verify_file(dest, size, sha256)
    return dest


class _Reporter:
    """每10秒打印一次下载进度和速度。"""

    def __init__(self, label, total):
        self.label, self.total = label, total
        self.next_at = time.monotonic()
        self.mark_at, self.mark_bytes = time.monotonic(), None

    def update(self, done):
        now = time.monotonic()
        if now < self.next_at:
            return
        speed = ""
        if self.mark_bytes is not None and now > self.mark_at:
            speed = f"，每秒{human((done - self.mark_bytes) / (now - self.mark_at))}"
        print(f"下载{self.label}：{done * 100 // self.total}%（{human(done)}/{human(self.total)}{speed}）", flush=True)
        self.next_at, self.mark_at, self.mark_bytes = now + 10, now, done


def _stream(url, part, start, end, size, reporter):
    """请求[start, end]这一段追加到part，返回写入的字节数。服务器不支持续传时从头整个下。size是整个文件的大小。"""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    if _site(url) == "ffmpeg.martin-riedl.de":  # 发布站拒绝urllib默认的客户端标识
        request.add_header("User-Agent", f"MyVoice/{skill_version()}")
    written = 0
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as resp:
        partial = resp.status == 206
        total = resp.headers.get("Content-Range", "").rpartition("/")[2] if partial else resp.headers.get(
            "Content-Length", "")
        if total.isdigit() and int(total) != size:  # 比如镜像站回了一个报错网页
            raise _WrongFile("给的不是同一个文件")
        if start and not partial:
            start = 0
        window_at, window_bytes = time.monotonic(), 0
        with open(part, "ab" if start else "wb") as fh:
            for block in iter(lambda: resp.read(CHUNK), b""):
                fh.write(block)
                written += len(block)
                reporter.update(start + written)
                if time.monotonic() - window_at >= SLOW_WINDOW_S:  # 这条连接被限速了就断开重连
                    if written - window_bytes < SLOW_BYTES_PER_S * SLOW_WINDOW_S:
                        raise OSError("太慢")
                    window_at, window_bytes = time.monotonic(), written
    if not partial and written != size and not total.isdigit():  # 没说大小、内容又对不上，多半是报错网页
        part.unlink()
        raise _WrongFile("给的不是同一个文件")
    if written < (end - start + 1 if partial else size):
        raise OSError("连接提前断开")
    return written


def _download(url, part, size, label):
    """分段请求：长连接常被限速，每段重新连一次能保持速度，中断也只丢一小段。"""
    reporter = _Reporter(label, size)
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            continue
        if have == size:
            return
        _stream(url, part, have, min(have + SEGMENT, size) - 1, size, reporter)


def extract_tar_program(archive_path, dest, expected):
    """从Mac运行包中只读指定的普通文件，核验后再替换程序。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive_path, "r:gz") as archive, tempfile.TemporaryDirectory(dir=dest.parent) as stage:
            member = archive.getmember("./" + dest.name)
            if not member.isfile() or member.size != expected["size"]:
                raise QvError(f"运行包里的程序类型或大小不符：{dest.name}")
            temp = Path(stage) / dest.name
            with archive.extractfile(member) as source, temp.open("wb") as out:
                shutil.copyfileobj(source, out)
            if sha256_file(temp) != expected["sha256"]:
                raise QvError(f"运行包里的程序校验失败：{dest.name}")
            temp.chmod(0o755)
            os.replace(temp, dest)
    except (tarfile.TarError, KeyError, OSError, EOFError) as exc:
        raise QvError(f"无法解压{archive_path.name}中的{dest.name}：{exc}") from exc


def extract_zip(zip_path, dest_dir):
    """解压到dest_dir，拒绝绝对路径和带..的条目。"""
    dest_dir = Path(dest_dir).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (dest_dir / member.filename).resolve()
            if dest_dir != target and dest_dir not in target.parents:
                raise QvError(f"压缩包里有不安全的路径，已停止解压：{member.filename}")
        archive.extractall(dest_dir)
