"""参考录音预处理：建声线前依次做降噪、人声美化、响度统一，输出24kHz单声道WAV。

只处理建声线用的参考录音，配音成品不经过这里。Windows和Mac走同一套代码，只是setup下载的程序不同。
参数在assets/defaults.json的audio_prep里，依据见references/录音预处理.md。
"""
import re
import secrets
import shutil

from core import audiotools, wavio
from core.errors import QvError
from core.paths import load_asset_json, run_dir

WORK_RATE = 48000  # deep-filter的模型只认48kHz
PAD_S = 0.1  # 降噪前在末尾补的静音：补偿模型延迟会切掉一点，降完再裁回原长
RE_I = re.compile(r"I:\s+(-?[\d.]+|-inf) LUFS")  # 最后一个是汇总里的整体响度
RE_PEAK = re.compile(r"Peak:\s+(-?[\d.]+|-inf) dBFS")  # 汇总里的真峰值


def _loudness(tools, path, timeout_s):
    """返回(整体响度LUFS, 真峰值dBTP)，按ITU-R BS.1770量。"""
    done = audiotools.ffmpeg(tools, ["-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
                             "测量响度", timeout_s, quiet=False)
    text = done.stderr.decode("utf-8", "replace")
    lufs, peak = RE_I.findall(text), RE_PEAK.findall(text)
    if not lufs or not peak:
        raise QvError("测量响度失败：ffmpeg没有输出测量结果")
    if "-inf" in (lufs[-1], peak[-1]):
        raise QvError("录音几乎没有声音，量不出响度")
    return float(lufs[-1]), float(peak[-1])


def _warnings(rate, samples, cfg):
    """处理不了、只能重录的两种问题：中间的数字静音（噪声门）和削波。"""
    out = []
    raw = samples.tobytes()
    min_bytes = int(rate * cfg["gate_min_zero_ms"] / 1000) * 2
    zero = sum(m.end() - m.start() for m in re.finditer(rb"\x00{%d,}" % min_bytes, raw)
               if m.start() > 1 and m.end() < len(raw) - 1)  # 贴着开头结尾的不算：剪辑软件裁剪常留下这种
    if zero:
        out.append(f"停顿处有{round(zero / 2 / rate * 1000)}毫秒完全没声音，像是录音软件开了噪声门。"
                   "配音会学成一停就死寂，建议关掉录音软件的降噪和噪声门后重录")
    clipped = samples.count(32767) + samples.count(-32768)
    if clipped:
        out.append(f"有{clipped}个采样顶到最大值，可能爆音。爆音修不回来，建议把录音音量调小一点重录")
    return out


def prepare(src, tools, out_path):
    """处理一段参考录音写到out_path，返回报告（dict）：处理前后的响度和真峰值、提醒。"""
    cfg = load_asset_json("defaults.json")["audio_prep"]
    rate, samples = wavio.read_wav(src)
    seconds = len(samples) / rate
    if seconds <= 0:
        raise QvError(f"录音没有声音内容：{src}")
    timeout_s = int(cfg["timeout_base_s"] + cfg["timeout_per_audio_s"] * seconds)
    target, peak_max = cfg["target_lufs"], cfg["true_peak_max_db"]
    work = run_dir() / "work" / f"_prep-{secrets.token_hex(4)}"  # 外部程序读写的都放这里，不碰用户的中文路径
    work.mkdir(parents=True)
    try:
        mono, padded = work / "src.wav", work / "in48.wav"
        wavio.write_wav(mono, rate, samples)
        audiotools.ffmpeg(tools, ["-i", mono, "-ar", WORK_RATE, "-af", f"apad=pad_dur={PAD_S}",
                                  "-c:a", "pcm_s16le", padded], "把录音转成48kHz", timeout_s)
        before = _loudness(tools, padded, timeout_s)
        clean = audiotools.deep_filter(tools, padded, work / "dn", cfg["denoise_db"], timeout_s)

        shaped = work / "shaped.wav"
        filters = ",".join([f"atrim=end={seconds:.6f}", *cfg["voice_eq"]])
        audiotools.ffmpeg(tools, ["-i", clean, "-af", filters, "-c:a", "pcm_f32le", shaped], "人声美化", timeout_s)

        final = work / "final.wav"
        gain, ceiling = target - _loudness(tools, shaped, timeout_s)[0], peak_max
        for _ in range(cfg["max_tries"]):  # 压峰值会让响度掉一点、真峰值可能还超一点，按差值再调
            limiter = f"alimiter=limit={10 ** (ceiling / 20):.5f}:{cfg['limiter']}"
            audiotools.ffmpeg(tools, ["-i", shaped, "-af", f"volume={gain:.2f}dB,{limiter},aresample={cfg['out_rate']}",
                                      "-ac", "1", "-c:a", "pcm_s16le", final], "响度统一", timeout_s)
            lufs, peak = _loudness(tools, final, timeout_s)
            if peak <= peak_max and abs(lufs - target) <= cfg["lufs_tolerance"]:
                break
            if peak > peak_max:
                ceiling -= peak - peak_max + 0.1
            gain += target - lufs
        shutil.copyfile(final, out_path)
        return {"lufs": [before[0], lufs], "true_peak": [before[1], peak], "warnings": _warnings(rate, samples, cfg)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def format_report(report):
    """把报告写成给人看的几行中文。"""
    (lufs0, lufs1), (peak0, peak1) = report["lufs"], report["true_peak"]
    lines = [f"录音预处理完成（降噪、人声美化、响度统一）：响度{lufs0:.1f}→{lufs1:.1f} LUFS，"
             f"真峰值{peak0:.1f}→{peak1:.1f} dBTP"]
    return lines + [f"提醒：{text}" for text in report["warnings"]]
