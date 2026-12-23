"""Windows端的语音识别：用audio.cpp自带的SenseVoice给出每个字的时间，不合格的段换种子重出；也用来听录音写逐字稿。

判定规则在core/qa_rules.py，和Mac共用；日志写法也和mlx_backend.py一样，speak_flow用同一套代码读。
识别固定用CPU，不占显存；几种Windows运行包都带CPU库。
"""
import json
import os
import time
from pathlib import Path

from core import wavio
from core.audiotools import run_tool
from core.errors import QvError
from core.paths import write_json_atomic
from core.qa_rules import (analyze_words_and_silences, find_internal_silences_wav, merge_qa_config, rank_candidate,
                           retry_seeds)

ASR_TIMEOUT_S = 180
MIN_CHAR_S = 0.01


def _run_asr(runtime, wav, language, punctuate, out_option, out):
    """用SenseVoice识别一段音频，返回out_option指定的那种结果。punctuate为True时带标点，数字写成阿拉伯数字。"""
    cmd = [runtime["cli"], "--task", "asr", "--family", "sense_asr", "--model", runtime["qa_model_path"],
           "--backend", "cpu", "--audio", wav, "--request-option", f"language={language}",
           "--request-option", "audio_chunk_mode=none", "--request-option", f"enable_itn={str(punctuate).lower()}",
           out_option, out]
    run_tool(cmd, "语音识别", ASR_TIMEOUT_S)
    if not out.is_file():
        raise QvError("语音识别没有输出结果")
    result = out.read_text(encoding="utf-8")
    out.unlink()
    return result


def transcribe(runtime, wav):
    """听一段录音，返回带标点的逐字稿。语言自动判断。"""
    return _run_asr(runtime, wav, "auto", True, "--text-out", wav.with_suffix(".asr.txt"))


def _recognize(runtime, wav, work, language):
    """识别一段音频，返回[(字, 出声时刻秒)]。SenseVoice只给每个字的出声时刻，精度60毫秒。"""
    rate = wavio.read_wav(wav)[0]  # 识别结果里的时间按原文件的采样点数计
    words = _run_asr(runtime, wav, language, False, "--words-out", work / f"{wav.stem}.words.json")
    return [(w["word"], w["start_sample"] / rate) for w in json.loads(words)]


def _with_ends(words, silences, seconds):
    """补上每个字的结束时间：到下一个字出声为止；中间有静音就到静音开始为止。"""
    result = []
    for k, (word, start) in enumerate(words):
        end = words[k + 1][1] if k + 1 < len(words) else seconds
        end = min([end] + [s["start"] for s in silences if s["start"] > start])
        result.append({"word": word, "start": start, "end": max(end, start + MIN_CHAR_S)})
    return result


def evaluate(runtime, wav, text, work, language, cfg):
    """给一段配音打分，返回core/qa_rules.py约定的指标。"""
    silences, seconds = find_internal_silences_wav(wav, frame_ms=int(cfg["frame_ms"]),
                                                   thresh_db=float(cfg["silence_db"]),
                                                   min_ms=int(cfg["scan_min_ms"]))
    words = _with_ends(_recognize(runtime, wav, work, language), silences, seconds)
    return analyze_words_and_silences(text, words, silences, seconds, cfg=cfg)


def run_with_qa(run, runtime, requests_path, out_dir, on_done):
    """按轮次合成：第一轮每段用基础种子，不合格的段进下一轮换种子，直到合格或用完次数，留得分最高的一版。

    run(清单路径, 输出目录, 候选编号列表, 每个候选完成时的回调)负责合成，返回(退出码, 用时秒)。
    """
    base, out_dir = Path(requests_path).parent, Path(out_dir)
    cfg = merge_qa_config(json.loads(Path(runtime["qa_config_path"]).read_text(encoding="utf-8")))
    pending = json.loads(Path(requests_path).read_text(encoding="utf-8"))["requests"]
    tries = base / "tries"  # 候选<段号>_<第几次>.wav都放这里，中断后重跑接着用
    tries.mkdir(exist_ok=True)
    seeds = {req["id"]: retry_seeds(req["seed"], cfg) for req in pending}
    candidates, best, settled = {}, {}, set()
    started = time.monotonic()

    def log(line):
        with open(runtime["qa_log_path"], "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def judge(try_id):
        """给刚合成的一版打分；合格或次数用完就定稿。"""
        if not wavio.is_valid_wav(tries / f"{try_id}.wav"):
            return  # 合成进程崩溃时留下的半截文件，外层会按退出码报错
        req, attempt, seed = candidates[try_id]
        seg_id = req["id"]
        info = evaluate(runtime, tries / f"{try_id}.wav", req["text"], tries, req["language"], cfg)
        pauses = ", ".join(f"{p['ctx']}({p['dur_ms']}ms,{p['min_db']}dB)" for p in info["abnormal_pauses"]) or "CLEAN"
        log(f"qa[{seg_id}]: try={attempt} seed={seed} dur={info['dur']:.2f}s cps={info['cps']:.2f} "
            f"sim={info['sim']:.3f} abn={info['n_abnormal']} | {pauses} | {info['hyp']}")
        if seg_id not in best or rank_candidate(info) > rank_candidate(best[seg_id][0]):
            best[seg_id] = (info, attempt, seed)
        if not info["clean"] and attempt < len(seeds[seg_id]):
            return
        info, attempt, seed = best[seg_id]
        log(f"qa_result[{seg_id}]: attempts={attempt} seed={seed} clean={int(info['clean'])} "
            f"abn={info['n_abnormal']} sim={info['sim']:.3f}")
        if not info["clean"]:
            pauses = ", ".join(f"{p['ctx']}({p['dur_ms']}ms)" for p in info["abnormal_pauses"])
            log(f"qa_warn[{seg_id}]: {pauses or 'sim=%.3f,cps=%.2f' % (info['sim'], info['cps'])}")
        os.replace(tries / f"{seg_id}_{attempt}.wav", out_dir / f"{seg_id}.wav")
        settled.add(seg_id)
        on_done(seg_id)

    for attempt in range(1, int(cfg["max_attempts"]) + 1):
        batch = {f"{req['id']}_{attempt}": (req, attempt, seeds[req["id"]][attempt - 1]) for req in pending}
        candidates.update(batch)
        ready = [i for i in batch if wavio.is_valid_wav(tries / f"{i}.wav")]  # 上次中断前已经合成好的
        for try_id in ready:
            judge(try_id)
        todo = [i for i in batch if i not in ready]
        if todo:
            plan = base / f"requests_try{attempt}.json"
            write_json_atomic(plan, {"requests": [dict(batch[i][0], id=i, seed=batch[i][2]) for i in todo]})
            code, _ = run(plan, tries, todo, judge)
            if code != 0:
                return code, time.monotonic() - started
        pending = [req for req in pending if req["id"] not in settled]
        if not pending:
            break
    return 0, time.monotonic() - started
