"""Mac端质检的识别部分：用mlx-audio内置的Whisper给出每个词的时间，判定规则在core/qa_rules.py。

在Mac虚拟环境里按需懒加载mlx_audio（零新增pip依赖）。
"""
from pathlib import Path

from core.qa_rules import analyze_words_and_silences, find_internal_silences_wav, merge_qa_config


class MlxWhisperQA:
    """基于mlx-audio内置Whisper（8bit）的Mac端停顿+咬字质检器。"""

    def __init__(self, model_dir, cfg=None):
        from mlx_audio.stt.utils import load_model

        self.cfg = merge_qa_config(cfg)
        self.model = load_model(str(model_dir))

    def evaluate(self, wav_path, target_text, language="zh"):
        wav_path = Path(wav_path)
        silences, dur_s = find_internal_silences_wav(
            wav_path,
            frame_ms=int(self.cfg["frame_ms"]),
            thresh_db=float(self.cfg["silence_db"]),
            min_ms=int(self.cfg["scan_min_ms"]),
        )
        lang_code = "zh" if str(language).lower() in ("zh", "chinese") else str(language)
        out = self.model.generate(
            str(wav_path),
            language=lang_code,
            word_timestamps=True,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=self.cfg.get("initial_prompt"),
        )
        words = []
        for seg in getattr(out, "segments", None) or []:
            seg_words = seg.get("words") if isinstance(seg, dict) else getattr(seg, "words", None)
            for w in seg_words or []:
                if isinstance(w, dict):
                    words.append({"word": w.get("word", ""), "start": w.get("start", 0.0), "end": w.get("end", 0.0)})
                else:
                    words.append({
                        "word": getattr(w, "word", ""),
                        "start": getattr(w, "start", 0.0),
                        "end": getattr(w, "end", 0.0),
                    })
        return analyze_words_and_silences(target_text, words, silences, dur_s, cfg=self.cfg)
