"""文稿预处理：读入txt或md，转成要朗读的段落，再切成模型一次能稳定合成的分段。"""
import re
from pathlib import Path

from core.errors import QvError

SENT_END = "。！？；…!?;"
SOFT_BREAK = "，、：,:"
CLOSERS = "”’」』）)】》\"'"  # 句末标点后面紧跟的这些符号归到前一句

RE_FENCE = re.compile(r"^\s*(```|~~~)")
RE_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
RE_HR = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
RE_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
RE_QUOTE = re.compile(r"^\s*(>\s?)+")
RE_LIST = re.compile(r"^\s*([-*+]|\d+[.)、])\s+")
RE_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
RE_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
RE_REF_LINK = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
RE_LINK_DEF = re.compile(r"^\s*\[[^\]]+\]:\s*\S+")
RE_AUTOLINK = re.compile(r"<(https?://|mailto:)[^>]+>")
RE_CODE = re.compile(r"`([^`]*)`")
RE_BOLD = re.compile(r"(\*\*|__)(.+?)\1")
RE_ITALIC = re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])")
RE_STRIKE = re.compile(r"~~(.+?)~~")
RE_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
RE_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
RE_SPEAKABLE = re.compile(r"[\w\u4e00-\u9fff]")


def read_text_file(path):
    """按UTF-8读稿（允许带BOM）。"""
    path = Path(path)
    if not path.is_file():
        raise QvError(f"找不到文稿：{path}")
    try:
        return path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise QvError(f"文稿不是UTF-8编码：{path}，请另存为UTF-8后再试") from exc


def _strip_inline(line):
    line = RE_IMAGE.sub("", line)
    line = RE_LINK.sub(r"\1", line)
    line = RE_REF_LINK.sub(r"\1", line)
    line = RE_AUTOLINK.sub("", line)
    line = RE_CODE.sub(r"\1", line)
    line = RE_BOLD.sub(r"\2", line)
    line = RE_ITALIC.sub(r"\1", line)
    line = RE_STRIKE.sub(r"\1", line)
    line = RE_HTML_TAG.sub("", line)
    return line.strip()


def _markdown_lines(text):
    """去掉Markdown记号，返回逐行的朗读文字；代码块、分隔线、链接定义不读。"""
    text = RE_HTML_COMMENT.sub("", text)
    lines = text.splitlines()
    if lines and lines[0].strip() == "---":  # 开头的YAML信息块不读
        for end in range(1, len(lines)):
            if lines[end].strip() in ("---", "..."):
                lines = lines[end + 1:]
                break
    out, in_fence = [], False
    for line in lines:
        if RE_FENCE.match(line):
            in_fence = not in_fence
            out.append("")
            continue
        if in_fence or RE_HR.match(line) or RE_TABLE_SEP.match(line) or RE_LINK_DEF.match(line):
            out.append("")
            continue
        heading = RE_HEADING.match(line)
        if heading:
            line = heading.group(1)
        line = RE_QUOTE.sub("", line)
        line = RE_LIST.sub("", line)
        if line.strip().startswith("|"):
            line = "，".join(cell.strip() for cell in line.strip().strip("|").split("|"))
        out.append(_strip_inline(line))
    return out


def to_paragraphs(text, is_markdown):
    """每个非空行算一段（中文稿通常一行就是一段），没有可读文字的行丢掉。"""
    lines = _markdown_lines(text) if is_markdown else [ln.strip() for ln in text.splitlines()]
    return [ln for ln in lines if ln and RE_SPEAKABLE.search(ln)]


def _split_keep(text, marks):
    """在标点处切开，标点和紧跟的右引号、右括号留在前一块。"""
    pieces, buf, i = [], "", 0
    while i < len(text):
        buf += text[i]
        if text[i] in marks:
            while i + 1 < len(text) and text[i + 1] in CLOSERS + marks:
                i += 1
                buf += text[i]
            pieces.append(buf)
            buf = ""
        i += 1
    if buf:
        pieces.append(buf)
    return [p for p in pieces if p.strip()]


def _pack(pieces, limit):
    """把小块按顺序拼成不超过limit的分段。"""
    out, buf = [], ""
    for piece in pieces:
        if buf and len(buf) + len(piece) > limit:
            out.append(buf)
            buf = ""
        buf += piece
    if buf:
        out.append(buf)
    return out


def _split_long(paragraph, limit):
    if len(paragraph) <= limit:
        return [paragraph]
    chunks = []
    for sentence in _pack(_split_keep(paragraph, SENT_END), limit):
        if len(sentence) <= limit:
            chunks.append(sentence)
            continue
        for part in _pack(_split_keep(sentence, SOFT_BREAK), limit):
            chunks.extend(part[i:i + limit] for i in range(0, len(part), limit))
    return [c.strip() for c in chunks if RE_SPEAKABLE.search(c)]


def make_segments(text, is_markdown, max_chars, paragraph_pause_ms, sentence_pause_ms):
    """返回[{"text": 分段文字, "pause_ms": 该段之后的停顿}]，空稿报错。"""
    segments = []
    for paragraph in to_paragraphs(text, is_markdown):
        parts = _split_long(paragraph, max_chars)
        for index, part in enumerate(parts):
            last = index == len(parts) - 1
            segments.append({"text": part, "pause_ms": paragraph_pause_ms if last else sentence_pause_ms})
    if not segments:
        raise QvError("文稿是空的，没有可以朗读的文字")
    return segments
