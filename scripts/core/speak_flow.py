"""speak：读声线和文稿、分段、交给setup选定的后端逐段合成、续跑、拼成一个WAV。"""
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from backends import audiocpp_backend, mlx_launcher
from core import textprep, voices, wavio
from core.errors import QvError
from core.paths import RUNTIME_SCHEMA, load_asset_json, load_runtime, run_dir, write_json_atomic
from core.procwatch import describe_exit, log_tail
from core.setup_flow import detect_platform, restore_files

RUNNERS = {"mlx": mlx_launcher, "cuda": audiocpp_backend, "vulkan": audiocpp_backend, "cpu": audiocpp_backend}


def require_runtime():
    """读runtime.json，确认是这一版setup写的。"""
    runtime = load_runtime()
    if not runtime:
        raise QvError("还没运行setup：请先运行myvoice setup", code=2)
    if runtime.get("schema") != RUNTIME_SCHEMA:
        raise QvError("skill升级过，请重跑一次myvoice setup：下载过的模型直接复用，原来的声线会自动带过来", code=2)
    if runtime.get("platform") != detect_platform():
        raise QvError("运行目录来自其他平台，请在这台电脑上重跑myvoice setup", code=2)
    return runtime


def format_seconds(seconds):
    minutes, sec = divmod(int(round(seconds)), 60)
    return f"{minutes}分{sec}秒" if minutes else f"{sec}秒"


def job_key(voice, ref_text, seed, runtime, segments, qa_enabled=False):
    """同一声线、同一文稿、同一参数和路线得到同一个工作目录，中断后重跑能找回已合成的段。"""
    model_name = Path(runtime["model_path"]).name
    if runtime["backend"] == "mlx":  # MLX记的是文件夹，用缓存里的模型时文件夹名不固定，统一按清单里的名字算
        model_name = load_asset_json("model.json")["mac"]["local_dir"]
    material = {"voice": voice["id"], "ref_text": ref_text, "seed": seed, "route": runtime["route"],
                "profile": runtime.get("profile"), "model": model_name,
                "segments": [s["text"] for s in segments]}
    if qa_enabled:
        material["qa"] = True
    return hashlib.sha256(json.dumps(material, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


RE_QA_RESULT = re.compile(r"^qa_result\[([^\]]+)\]:\s+attempts=(\d+)\s+seed=(\d+)\s+clean=(\d+)\s+abn=(\d+)\s+sim=([0-9.]+)")
RE_QA_WARN = re.compile(r"^qa_warn\[([^\]]+)\]:\s+(.*)$")


def parse_qa_log(log_path):
    """解析质检日志（两个平台写法相同），返回(检查段数, 自动重试段数, 仍需留意告警列表[(seg_id, detail)])。"""
    try:
        lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return 0, 0, []
    results = {}
    warns = {}
    for ln in lines:
        m = RE_QA_RESULT.match(ln.strip())
        if m:
            results[m.group(1)] = {"attempts": int(m.group(2)), "clean": m.group(4) == "1"}
            continue
        w = RE_QA_WARN.match(ln.strip())
        if w:
            warns[w.group(1)] = w.group(2).strip()
    retried = sum(1 for r in results.values() if r["attempts"] > 1)
    warn_list = [(sid, warns[sid]) for sid in sorted(warns) if sid in results and not results[sid]["clean"]]
    return len(results), retried, warn_list


def run_speak(voice_key, text_file, out_path, overwrite, estimate_only, no_qa=False):
    runtime = require_runtime()
    defaults = load_asset_json("defaults.json")
    qa_cfg = defaults["pause_qa"]
    use_qa = qa_cfg["enabled"] and not no_qa

    if not estimate_only:
        out_path = Path(out_path).expanduser().resolve()
        if out_path.suffix.lower() != ".wav":
            raise QvError(f"输出文件要以.wav结尾：{out_path}", code=2)
        if out_path.exists() and not overwrite:
            raise QvError(f"成品已存在：{out_path}。换个路径，或加--overwrite覆盖", code=2)
    voice = voices.find_voice(voice_key)
    ref_audio, ref_text = voices.voice_files(voice)
    text_file = Path(text_file)
    segments = textprep.make_segments(textprep.read_text_file(text_file), text_file.suffix.lower() == ".md",
                                      runtime["max_segment_chars"], defaults["paragraph_pause_ms"],
                                      defaults["sentence_pause_ms"])
    chars = sum(len(s["text"]) for s in segments)
    guess = chars / runtime["speed"]["chars_per_s"]
    qa_hint = "（已开启停顿与咬字自动质检，不合格的段换种子重出，会比这个时间长）" if use_qa else ""
    print(f"文稿共{len(segments)}段、{chars}字；按setup试跑测得的速度，估计合成约{format_seconds(guess)}{qa_hint}", flush=True)
    if estimate_only:
        return

    runtime = restore_files(runtime)
    seed = voices.voice_seed(voice["id"])
    work = run_dir() / "work" / job_key(voice, ref_text, seed, runtime, segments, qa_enabled=use_qa)
    seg_dir = work / "out"
    seg_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ref_audio, work / "ref.wav")  # 交给后端的文件都在只含英文的工作目录里，清单写相对路径
    ids = [f"seg{n:04d}" for n in range(1, len(segments) + 1)]
    for seg_id in ids:
        wav = seg_dir / f"{seg_id}.wav"
        if wav.exists() and not wavio.is_valid_wav(wav):
            wav.unlink()  # 上次中断留下的半截文件
    todo = [(i, s) for i, s in zip(ids, segments) if not (seg_dir / f"{i}.wav").exists()]
    finished = len(ids) - len(todo)
    if finished:
        print(f"找到上次已合成的{finished}段，从第{finished + 1}段附近继续", flush=True)

    log = work / "speak.log"
    qa_log = log if runtime["backend"] == "mlx" else work / "qa.log"  # audio.cpp的合成程序占着speak.log，质检另写一份
    if todo:
        requests = [{"id": seg_id, "text": seg["text"], "voice_ref": "ref.wav", "reference_text": ref_text,
                     "seed": seed, "language": runtime["language"]} for seg_id, seg in todo]
        write_json_atomic(work / "requests.json", {"requests": requests})
        run_runtime = runtime
        if use_qa:
            qa_cfg_path = work / "qa_config.json"
            write_json_atomic(qa_cfg_path, qa_cfg)
            run_runtime = dict(runtime, qa_active=True, qa_config_path=str(qa_cfg_path), qa_log_path=str(qa_log))
        position = {seg_id: n for n, seg_id in enumerate(ids, start=1)}
        qa_tag = "，停顿质检开启" if use_qa else ""
        print(f"开始合成：声线「{voice['name']}」，路线{runtime['route']}，设备{runtime.get('device_name')}{qa_tag}", flush=True)
        code, _ = RUNNERS[runtime["backend"]].run_requests(
            run_runtime, work / "requests.json", seg_dir, [i for i, _ in todo], log,
            lambda seg_id: print(f"第{position[seg_id]}/{len(ids)}段完成", flush=True))
        broken = [n for n, seg_id in enumerate(ids, start=1) if not wavio.is_valid_wav(seg_dir / f"{seg_id}.wav")]
        if code != 0 or broken:
            where = f"第{broken[0]}段" if broken else "合成"
            raise QvError(f"{where}失败，{describe_exit(code)}。日志：{log}\n{log_tail(log)}\n"
                          "问题解决后重跑同一条命令，会从没完成的段继续")

    qa_summary = parse_qa_log(qa_log) if use_qa else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_name(out_path.name + ".part")
    seconds = wavio.concat_wavs([(seg_dir / f"{i}.wav", s["pause_ms"]) for i, s in zip(ids, segments)], part,
                                fade_ms=int(qa_cfg["fade_ms"]))
    os.replace(part, out_path)
    shutil.rmtree(work, ignore_errors=True)
    print(f"\n成品：{out_path}")
    print(f"时长：{format_seconds(seconds)}（{seconds:.1f}秒）")
    print(f"声线：{voice['name']}（{voice['id']}）")
    if qa_summary and qa_summary[0] > 0:
        checked, retried, warns = qa_summary
        if not warns:
            print(f"停顿质检：已检{checked}段，自动换种子重出{retried}段，未检出≥{qa_cfg['min_pause_ms']}ms非标点异常停顿")
        else:
            print(f"停顿质检：已检{checked}段，自动换种子重出{retried}段，以下{len(warns)}段建议复听：")
            for sid, detail in warns:
                print(f"  - 第{ids.index(sid) + 1}段「{segments[ids.index(sid)]['text'][:20]}」：{detail}")
