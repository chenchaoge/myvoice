"""WAV读写：只用标准库。支持PCM 8/16/24/32位、浮点32/64位和WAVE_FORMAT_EXTENSIBLE。"""
import struct
import wave
from array import array
from pathlib import Path

from core.errors import QvError

FMT_PCM = 1
FMT_FLOAT = 3
FMT_EXTENSIBLE = 0xFFFE


def _parse(path, need_complete=False):
    """解析RIFF结构，返回(格式, 声道数, 采样率, 位深, data块字节)。need_complete时data块不完整也报错。"""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise QvError(f"读不了音频文件：{path}（{exc}）") from exc
    if len(raw) < 12 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise QvError(f"不是WAV文件：{path}")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(raw):
        chunk_id = raw[pos:pos + 4]
        size = struct.unpack_from("<I", raw, pos + 4)[0]
        body = raw[pos + 8:pos + 8 + size]  # data块长度写成0xFFFFFFFF的流式WAV，切片会自动截到文件尾
        if chunk_id == b"fmt ":
            fmt = body
        elif chunk_id == b"data":
            data = body
            if need_complete and len(body) < size and size != 0xFFFFFFFF:
                raise QvError(f"WAV文件没写完：{path}")
        pos += 8 + size + (size & 1)
    if fmt is None or data is None or len(fmt) < 16:
        raise QvError(f"WAV文件不完整（缺少fmt或data块）：{path}")
    tag, channels, rate, _, block_align, bits = struct.unpack_from("<HHIIHH", fmt, 0)
    if tag == FMT_EXTENSIBLE and len(fmt) >= 26:
        tag = struct.unpack_from("<H", fmt, 24)[0]  # 子格式GUID的前两个字节就是真实格式
    if channels < 1 or rate < 1 or block_align < 1:
        raise QvError(f"WAV文件头不正常：{path}")
    usable = len(data) - len(data) % block_align
    return tag, channels, rate, bits, data[:usable]


def _clip16(value):
    sample = int(round(value * 32767))
    return max(-32768, min(32767, sample))


def _decode_int16(tag, bits, data, path):
    """把data块解成int16（仍是多声道交错排列）。"""
    if tag == FMT_PCM and bits == 16:
        out = array("h")
        out.frombytes(data)
        return out
    if tag == FMT_PCM and bits == 8:
        return array("h", ((b - 128) << 8 for b in data))
    if tag == FMT_PCM and bits == 24:
        return array("h", (int.from_bytes(data[i:i + 3], "little", signed=True) >> 8
                           for i in range(0, len(data), 3)))
    if tag == FMT_PCM and bits == 32:
        wide = array("i")
        wide.frombytes(data)
        return array("h", (v >> 16 for v in wide))
    if tag == FMT_FLOAT and bits in (32, 64):
        floats = array("f" if bits == 32 else "d")
        floats.frombytes(data)
        return array("h", (_clip16(v) for v in floats))
    raise QvError(f"不支持这种WAV编码（格式{tag}、{bits}位）：{path}。请先转成16位PCM的WAV再试")


def _mix_mono(samples, channels):
    if channels == 1:
        return samples
    frames = len(samples) // channels
    return array("h", (int(sum(samples[i * channels:(i + 1) * channels]) / channels)
                       for i in range(frames)))


def read_wav(path):
    """读出(采样率, 单声道int16数组)。多声道取平均，浮点和高位深转16位。"""
    tag, channels, rate, bits, data = _parse(path)
    return rate, _mix_mono(_decode_int16(tag, bits, data, path), channels)


def write_wav(path, rate, samples):
    """写16位单声道PCM。"""
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(samples.tobytes())


def is_valid_wav(path):
    """文件存在、能解析、至少有一帧音频。用来判断续跑时某段是不是已经完整合成。"""
    try:
        _, channels, _, bits, data = _parse(path, need_complete=True)
    except QvError:
        return False
    return len(data) >= channels * max(bits // 8, 1)


def wav_seconds(path):
    _, channels, rate, bits, data = _parse(path)
    return len(data) / (channels * max(bits // 8, 1) * rate)


def _apply_edge_fade(samples, rate, fade_ms):
    """给单声道16位PCM首尾做短线性淡入淡出，消除拼接处咔嗒声和底噪阶跃。"""
    if fade_ms <= 0 or rate <= 0:
        return samples
    fade_n = min(int(rate * fade_ms / 1000), len(samples) // 2)
    if fade_n <= 1:
        return samples
    out = array("h", samples)
    denom = float(fade_n)
    for i in range(fade_n):
        gain = i / denom
        out[i] = int(round(out[i] * gain))
        out[len(out) - 1 - i] = int(round(out[len(out) - 1 - i] * gain))
    return out


def concat_wavs(parts, out_path, fade_ms=0):
    """按顺序拼接[(分段路径, 该段之后的停顿毫秒)]，写成一个16位单声道WAV，返回总秒数。"""
    rate = None
    total_frames = 0
    with wave.open(str(out_path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        for index, (path, pause_ms) in enumerate(parts):
            tag, channels, part_rate, bits, data = _parse(path)
            if rate is None:
                rate = part_rate
                out.setframerate(rate)
            elif part_rate != rate:
                raise QvError(f"分段采样率不一致（{part_rate}与{rate}）：{path}")
            if tag == FMT_PCM and bits == 16 and channels == 1 and fade_ms <= 0:
                pcm = data  # 后端输出通常就是16位单声道，直接拷字节，长稿也快
            else:
                mono = _mix_mono(_decode_int16(tag, bits, data, path), channels)
                if fade_ms > 0:
                    mono = _apply_edge_fade(mono, part_rate, fade_ms)
                pcm = mono.tobytes()
            out.writeframes(pcm)
            total_frames += len(pcm) // 2
            if index < len(parts) - 1 and pause_ms > 0:
                gap = int(rate * pause_ms / 1000)
                out.writeframes(b"\x00\x00" * gap)
                total_frames += gap
    return total_frames / rate if rate else 0.0
