"""Mac后端：在虚拟环境里用mlx-audio加载一次模型，按请求清单逐段合成，每段写一个<id>.wav。

由mlx_launcher.py调用：
  python mlx_backend.py <模型目录> <请求清单.json> <输出目录> <语言> [--qa-model <目录>] [--qa-config <json>]
当传入--qa-model时，会用mlx-audio内置的Whisper模型逐段做「非标点停顿+咬字」联合质检，
异常段落自动按确定性备选种子重出，直到通过或选出综合得分最高的一版。
"""
import argparse
import json
import os
import sys
import time
import wave
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_audio.tts.utils import load_model

# 作为独立脚本运行时，把上一级的scripts目录加进来，才能导入backends和core
_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from backends.mlx_qa import MlxWhisperQA  # noqa: E402
from core.qa_rules import merge_qa_config, rank_candidate, retry_seeds  # noqa: E402


def write_pcm16(path, audio, rate):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(int(rate))
        out.writeframes(pcm.tobytes())


def synthesize_once(model, req, ref_audio_path, language, seed):
    mx.random.seed(int(seed))
    gen_kwargs = {
        "text": req["text"],
        "ref_audio": str(ref_audio_path),
        "ref_text": req["reference_text"],
        "lang_code": language,
    }
    if req.get("temperature") is not None:
        gen_kwargs["temperature"] = float(req["temperature"])
    chunks, rate = [], None
    for result in model.generate(**gen_kwargs):
        chunks.append(np.array(result.audio, dtype=np.float32).reshape(-1))
        rate = result.sample_rate
    if not chunks or rate is None:
        return None, None
    return np.concatenate(chunks), rate


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Mac MLX TTS runner")
    parser.add_argument("model_dir")
    parser.add_argument("requests_path")
    parser.add_argument("out_dir")
    parser.add_argument("language")
    parser.add_argument("--qa-model", default=None, help="本地MLX Whisper模型目录；传入则启用停顿与咬字质检重试")
    parser.add_argument("--qa-config", default=None, help="质检参数JSON路径")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    requests_path, out_dir = Path(args.requests_path), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    requests = json.loads(requests_path.read_text(encoding="utf-8"))["requests"]

    qa_cfg = None
    qa = None
    if args.qa_model:
        overrides = json.loads(Path(args.qa_config).read_text(encoding="utf-8")) if args.qa_config else None
        qa_cfg = merge_qa_config(overrides)
        qa = MlxWhisperQA(args.qa_model, cfg=qa_cfg)

    model = load_model(args.model_dir)
    for req in requests:
        seg_id = req["id"]
        target = out_dir / f"{seg_id}.wav"
        if target.exists():
            continue
        start = time.monotonic()
        ref_audio = requests_path.parent / req["voice_ref"]

        if qa is None:
            audio, rate = synthesize_once(model, req, ref_audio, args.language, req["seed"])
            if audio is None or rate is None:
                print(f"error[{seg_id}]: 模型没有输出音频", flush=True)
                sys.exit(1)
            part = target.with_name(target.name + ".part")
            write_pcm16(part, audio, rate)
            os.replace(part, target)
            print(f"metrics[{seg_id}].wall_ms={(time.monotonic() - start) * 1000:.0f}", flush=True)
            continue

        seeds = retry_seeds(req["seed"], qa_cfg)
        best = None
        tmp_files = []
        for attempt, seed in enumerate(seeds, start=1):
            audio, rate = synthesize_once(model, req, ref_audio, args.language, seed)
            if audio is None or rate is None:
                print(f"qa[{seg_id}]: try={attempt} seed={seed} error=empty_audio", flush=True)
                continue
            tmp = out_dir / f".{seg_id}.try{attempt}.wav"
            write_pcm16(tmp, audio, rate)
            tmp_files.append(tmp)
            info = qa.evaluate(tmp, req["text"], language=args.language)
            pauses = ", ".join(
                f"{p['ctx']}({p['dur_ms']}ms,{p['min_db']}dB)" for p in info["abnormal_pauses"]
            ) or "CLEAN"
            print(
                f"qa[{seg_id}]: try={attempt} seed={seed} dur={info['dur']:.2f}s "
                f"cps={info['cps']:.2f} sim={info['sim']:.3f} abn={info['n_abnormal']} | {pauses}",
                flush=True,
            )
            cand = {
                "info": info,
                "seed": seed,
                "attempt": attempt,
                "path": tmp,
                "rank": rank_candidate(info),
            }
            if best is None or cand["rank"] > best["rank"]:
                best = cand
            if info["clean"]:
                break

        if best is None:
            for p in tmp_files:
                p.unlink(missing_ok=True)
            print(f"error[{seg_id}]: 模型没有输出音频", flush=True)
            sys.exit(1)

        os.replace(best["path"], target)
        for p in tmp_files:
            if p != best["path"]:
                p.unlink(missing_ok=True)

        binfo = best["info"]
        print(
            f"qa_result[{seg_id}]: attempts={best['attempt']} seed={best['seed']} "
            f"clean={int(binfo['clean'])} abn={binfo['n_abnormal']} sim={binfo['sim']:.3f}",
            flush=True,
        )
        if not binfo["clean"]:
            detail = ", ".join(f"{p['ctx']}({p['dur_ms']}ms)" for p in binfo["abnormal_pauses"]) or f"sim={binfo['sim']:.3f},cps={binfo['cps']:.2f}"
            print(f"qa_warn[{seg_id}]: {detail}", flush=True)
        print(f"metrics[{seg_id}].wall_ms={(time.monotonic() - start) * 1000:.0f}", flush=True)


if __name__ == "__main__":
    main()
