"""本地配音命令入口：check、setup、voice add、voice text、voice list、speak。由scripts/myvoice或myvoice.cmd调用。
作者：陈朝歌chen（GitHub chenchaoge）
"""
import argparse
import ctypes
import sys

from backends import audiocpp_qa, mlx_launcher
from core import audioprep, voices
from core.check_flow import run_check
from core.errors import QvError
from core.paths import adopt_old_run_dir, load_asset_json
from core.setup_flow import restore_files, run_setup
from core.speak_flow import format_seconds, require_runtime, run_speak


def build_parser():
    parser = argparse.ArgumentParser(prog="myvoice", description="用本人录音建立声线，再用声线给文稿配音")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="看本机是什么设备、依赖装了哪些、还缺什么（不联网）")

    p_setup = sub.add_parser("setup", help="检查本机、下载模型和运行环境、选定运行路线")
    p_setup.add_argument("--backend", choices=["cuda", "vulkan", "cpu"], help="Windows上强制使用某条路线")
    p_setup.add_argument("--look-in", help="模型或程序已经下载在某个文件夹里、自动没找到时，指定这个文件夹")

    p_voice = sub.add_parser("voice", help="管理声线")
    voice_sub = p_voice.add_subparsers(dest="voice_command", required=True)
    p_add = voice_sub.add_parser("add", help="用参考录音建一个声线")
    p_add.add_argument("--name", required=True, help="声线显示名，例如：本人")
    p_add.add_argument("--audio", required=True, help="参考录音（WAV）")
    p_add.add_argument("--transcript-file", help="参考录音的逐字稿（UTF-8文本）；不给就自动听录音写出来")
    p_add.add_argument("--no-preprocess", action="store_true", help="不做录音预处理（录音已经用别的软件优化过时用）")
    p_text = voice_sub.add_parser("text", help="改声线的逐字稿")
    p_text.add_argument("--voice", required=True, help="声线显示名或声线标识")
    p_text.add_argument("--transcript-file", required=True, help="改好的逐字稿（UTF-8文本）")
    voice_sub.add_parser("list", help="列出已建的声线")

    p_speak = sub.add_parser("speak", help="用已有声线给文稿配音")
    p_speak.add_argument("--voice", required=True, help="声线显示名或声线标识")
    p_speak.add_argument("--text-file", required=True, help="要朗读的文稿（UTF-8的.txt或.md）")
    p_speak.add_argument("--out", help="成品WAV路径")
    p_speak.add_argument("--overwrite", action="store_true", help="成品已存在时覆盖")
    p_speak.add_argument("--estimate", action="store_true", help="只估算分段数和耗时，不合成")
    p_speak.add_argument("--no-qa", action="store_true", help="关闭停顿与咬字质检重出（仅快速草稿用）")
    return parser


def cmd_voice_add(args):
    runtime = require_runtime()
    if not (args.no_preprocess and args.transcript_file):  # 预处理和听写都不做时，用不到下载来的模型和程序
        runtime = restore_files(runtime)
    prepare = None if args.no_preprocess else lambda src, out: audioprep.prepare(src, runtime["audio_tools"], out)
    asr = mlx_launcher if runtime["backend"] == "mlx" else audiocpp_qa
    info, seconds = voices.add_voice(args.name, args.audio, args.transcript_file, prepare,
                                     lambda wav: asr.transcribe(runtime, wav))
    if info["preprocess"]:
        print("\n".join(audioprep.format_report(info["preprocess"])))
    print(f"声线已建好：{info['name']}（{info['id']}），参考录音{seconds:.1f}秒")
    print(f"位置：{info['dir']}")
    low, high = load_asset_json("defaults.json")["ref_audio_hint_s"]
    if seconds < low or seconds > high:
        print(f"提示：参考录音在{low}到{high}秒之间效果更稳，现在是{seconds:.1f}秒")
    if not args.transcript_file:
        print(f"自动听出的逐字稿：{voices.voice_files(info)[1]}")


def cmd_voice_text(args):
    require_runtime()
    voice, text = voices.set_transcript(args.voice, args.transcript_file)
    print(f"逐字稿已改好：{voice['name']}（{voice['id']}）\n现在的逐字稿：{text}")


def cmd_voice_list():
    require_runtime()
    found = voices.list_voices()
    if not found:
        print("还没有声线")
        return
    print(f"共{len(found)}个声线（位置：{voices.voices_root()}）")
    for voice in found:
        print(f"- {voice['name']}  标识{voice['id']}  参考录音{format_seconds(voice.get('seconds', 0))}  "
              f"建于{voice.get('created', '')[:10]}  {'做过' if voice.get('preprocess') else '没做'}录音预处理")


def main(argv=None):
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetErrorMode(0x0002 | 0x8000)  # 子进程崩溃时不弹系统错误框，免得卡住agent
    args = build_parser().parse_args(argv)
    try:
        adopt_old_run_dir()
        if args.command == "check":
            run_check()
        elif args.command == "setup":
            run_setup(args.backend, args.look_in)
        elif args.command == "voice" and args.voice_command == "add":
            cmd_voice_add(args)
        elif args.command == "voice" and args.voice_command == "text":
            cmd_voice_text(args)
        elif args.command == "voice":
            cmd_voice_list()
        else:
            if not args.out and not args.estimate:
                raise QvError("speak要用--out指定成品WAV路径", code=2)
            run_speak(args.voice, args.text_file, args.out, args.overwrite, args.estimate, no_qa=args.no_qa)
    except QvError as exc:
        print(f"错误：{exc}", file=sys.stderr, flush=True)
        return exc.code
    except KeyboardInterrupt:
        print("已中断。重跑同一条命令会接着做", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
