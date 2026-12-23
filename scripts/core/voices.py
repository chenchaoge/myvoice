"""声线管理：建声线、列声线、按名字或标识找声线、算每个声线固定的随机种子。

一个声线就是运行目录voices/下的一个子文件夹：ref.wav（预处理后的参考录音）、original.wav（原录音）、
ref.txt（逐字稿）、voice.json。没做预处理的声线没有original.wav。
"""
import hashlib
import json
import secrets
import shutil
from datetime import datetime
from pathlib import Path

from core import wavio
from core.errors import QvError
from core.paths import run_dir, write_json_atomic

SCHEMA = "ccgv-1"


def voices_root():
    return run_dir() / "voices"


def list_voices():
    """返回所有声线的voice.json内容（多一个dir字段），按建立时间排序。"""
    root = voices_root()
    found = []
    if not root.is_dir():
        return found
    for folder in root.iterdir():
        meta = folder / "voice.json"
        if folder.name.startswith(".") or not meta.is_file():
            continue
        try:
            info = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if info.get("schema") != SCHEMA:
            continue
        info["dir"] = str(folder)
        found.append(info)
    return sorted(found, key=lambda v: v.get("created", ""))


def find_voice(key):
    """按声线标识或显示名找声线；找不到时把现有声线列出来。"""
    voices = list_voices()
    for voice in voices:
        if key in (voice.get("id"), voice.get("name")):
            return voice
    names = "、".join(v["name"] for v in voices) or "（还没有声线）"
    raise QvError(f"找不到声线「{key}」。现有声线：{names}")


def read_transcript(path):
    path = Path(path)
    if not path.is_file():
        raise QvError(f"找不到逐字稿：{path}")
    try:
        text = path.read_bytes().decode("utf-8-sig").strip()
    except UnicodeDecodeError as exc:
        raise QvError(f"逐字稿不是UTF-8编码：{path}") from exc
    if not text:
        raise QvError(f"逐字稿是空的：{path}")
    return _one_line(text)


def _one_line(text):
    return " ".join(text.split())  # 换行和多余空白合成一个空格，逐字稿按一句话传给模型


def set_transcript(key, transcript_path):
    """换掉声线的逐字稿，下次配音就用新的。返回(声线, 新的逐字稿)。"""
    voice, text = find_voice(key), read_transcript(transcript_path)
    (Path(voice["dir"]) / voice["ref_text"]).write_text(text, encoding="utf-8")
    return voice, text


def add_voice(name, audio_path, transcript_path, prepare=None, transcribe=None):
    """校验素材后存进声线目录，返回(voice.json内容, 参考录音秒数)。

    prepare(原录音, 输出路径)做预处理并返回报告，报告写进voice.json的preprocess；传None就直接用原录音。
    transcript_path为None时，用transcribe(处理好的录音)听出逐字稿。
    """
    name = (name or "").strip()
    if not name:
        raise QvError("声线名不能为空")
    existing = list_voices()
    for voice in existing:
        if voice["name"] == name:
            raise QvError(f"已经有叫「{name}」的声线（{voice['id']}），换个名字，或先删掉{voice['dir']}")
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise QvError(f"找不到参考录音：{audio_path}")
    transcript = read_transcript(transcript_path) if transcript_path else None
    rate, samples = wavio.read_wav(audio_path)
    if not samples:
        raise QvError(f"参考录音没有声音内容：{audio_path}")

    taken = {v["id"] for v in existing}
    voice_id = "ccgv-" + secrets.token_hex(4)
    while voice_id in taken:
        voice_id = "ccgv-" + secrets.token_hex(4)
    root = voices_root()
    root.mkdir(parents=True, exist_ok=True)
    staging = root / f".staging-{voice_id}"
    staging.mkdir()
    try:
        report = None
        if prepare:
            report = prepare(audio_path, staging / "ref.wav")
            rate, samples = wavio.read_wav(staging / "ref.wav")
            shutil.copyfile(audio_path, staging / "original.wav")
        else:
            wavio.write_wav(staging / "ref.wav", rate, samples)  # 统一存成16位单声道，两个后端都能读
        seconds = len(samples) / rate
        if transcript is None:
            transcript = _one_line(transcribe(staging / "ref.wav"))
            if not transcript:
                raise QvError("没从录音里听出说话的内容。请检查录音，或自己写好逐字稿，用--transcript-file指定")
        (staging / "ref.txt").write_text(transcript, encoding="utf-8")
        info = {
            "schema": SCHEMA,
            "id": voice_id,
            "name": name,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "ref_audio": "ref.wav",
            "ref_text": "ref.txt",
            "seconds": round(seconds, 2),
            "sample_rate": rate,
            "source_file": audio_path.name,
            "preprocess": report,
        }
        write_json_atomic(staging / "voice.json", info)
        staging.rename(root / voice_id)
    except BaseException:  # 用户中途打断也算，不留半成品
        shutil.rmtree(staging, ignore_errors=True)
        raise
    info["dir"] = str(root / voice_id)
    return info, seconds


def import_old_voices(old_dir):
    """0.2版以前声线放在用户自己选的目录里：复制过来，原文件不动，已经有的跳过。返回复制了几个。"""
    source, root, copied = Path(old_dir) / "voices", voices_root(), 0
    if not source.is_dir():
        return copied
    for folder in source.iterdir():
        if folder.name.startswith(".") or not (folder / "voice.json").is_file() or (root / folder.name).exists():
            continue
        staging = root / f".staging-{folder.name}"
        shutil.rmtree(staging, ignore_errors=True)
        shutil.copytree(folder, staging)
        staging.rename(root / folder.name)
        copied += 1
    return copied


def voice_files(voice):
    """返回(参考录音路径, 逐字稿文字)。"""
    folder = Path(voice["dir"])
    ref_audio = folder / voice["ref_audio"]
    if not ref_audio.is_file():
        raise QvError(f"声线「{voice['name']}」缺少参考录音：{ref_audio}")
    return ref_audio, (folder / voice["ref_text"]).read_text(encoding="utf-8").strip()


def voice_seed(voice_id):
    """由声线标识算出固定的随机种子：分段之间音色一致，同一命令重跑结果可复现。"""
    digest = hashlib.sha256(f"chencgqv:{voice_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
