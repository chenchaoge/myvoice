"""Mac端听录音写逐字稿：用mlx-audio内置的Whisper识别一段录音，把文字写进文本文件。语言自动判断。

由mlx_launcher.py在虚拟环境里调用：
  python mlx_transcribe.py <识别模型目录> <录音.wav> <输出.txt> <中文提示语>
"""
import sys
from pathlib import Path

from mlx_audio.stt.utils import load_model


def main():
    model_dir, wav, out, zh_prompt = sys.argv[1:]
    model = load_model(model_dir)
    options = {"temperature": 0.0, "condition_on_previous_text": False}
    result = model.generate(wav, **options)
    if result.language == "zh":  # 中文不给提示，常会写成繁体、没有标点，所以带上提示再听一遍
        result = model.generate(wav, language="zh", initial_prompt=zh_prompt, **options)
    Path(out).write_text(result.text, encoding="utf-8")


if __name__ == "__main__":
    main()
