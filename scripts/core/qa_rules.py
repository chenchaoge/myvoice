"""停顿与咬字质检的判定规则，Mac和Windows共用：波形静音扫描、标点对齐、打分、备选种子。

只用Python标准库。逐字时间由各平台的识别模型给：Apple芯片Mac是backends/mlx_qa.py（Whisper），
Intel Mac和Windows是backends/audiocpp_qa.py（SenseVoice）。
"""
import math
import re
import wave
from array import array
from difflib import SequenceMatcher

PUNC_SET = set("，、。！？；：,.!?;:")

DEFAULT_QA_CONFIG = {
    "enabled": True,
    "max_attempts": 7,
    "seed_offsets": [0, 39, 85, 161, 275, 467, 691],
    "frame_ms": 5,
    "silence_db": -35.0,
    "scan_min_ms": 65,
    "min_pause_ms": 100,
    "deep_db": -55.0,
    "long_pause_ms": 115,
    "mid_db": -45.0,
    "stretch_pause_ms": 65,
    "stretch_char_ms": 240,
    "punc_tolerance_chars": 1,
    "min_asr_sim": 0.85,
    "cps_range": [3.0, 7.6],
    "short_text_chars": 8,
    "short_cps_range": [2.0, 8.8],
    "initial_prompt": "以下是普通话简体中文，请使用简体汉字转写。",
    "fade_ms": 8,
}

# Whisper中文偶发输出繁体字，先归一成简体再算相似度，避免把正常发音误判为低分
_TRAD_TO_SIMP = str.maketrans(
    "們這個視頻問題啟動討號週認識違規標點贊說學會時間經驗對為與無從來進過還樣種讓給實"
    "際結果數據內容開發網站鏈接錄音聲線轉換較長條準確評測練習總結製作圖片簡單複雜續寫"
    "錯誤變層級處理則電腦軟體現應該當雖然沒裡麼麼嗎麼賬帳權遊擊樂產寫戶註買員碼全剛緩"
    "優設調試檢驗濾壓縮響齊刪緩補構階觀適重試礙矛頓同質頻極潛勢綜態",
    "们这个视频问题启动讨号周认识违规标点赞说学会时间经验对为与无从来进过还样种让给实"
    "际结果数据内容开发网站链接录音声线转换较长条准确评测练习总结制作图片简单复杂续写"
    "错误变层级处理则电脑软件现应该当虽然没里么么吗么账账权游击乐产写户注买员码全刚缓"
    "优设调试检验滤压缩响齐删缓补构阶观适重试碍矛盾同质频极潜势综态",
)


def merge_qa_config(overrides=None):
    cfg = dict(DEFAULT_QA_CONFIG)
    if overrides:
        cfg.update(overrides)
    return cfg


def retry_seeds(base_seed, cfg=None):
    """由基础种子派生确定性的备选种子序列（固定偏移，保证同参数完全可复现）。"""
    cfg = merge_qa_config(cfg)
    base = int(base_seed)
    offsets = list(cfg.get("seed_offsets") or [0])
    max_attempts = max(1, int(cfg.get("max_attempts", len(offsets))))
    while len(offsets) < max_attempts:
        offsets.append(offsets[-1] + 223)
    return [(base + int(off)) & 0x7FFFFFFF for off in offsets[:max_attempts]]


def _int_to_chinese(n):
    if n < 10:
        return "零一二三四五六七八九"[n]
    for unit, name in ((10 ** 8, "亿"), (10 ** 4, "万"), (1000, "千"), (100, "百"), (10, "十")):
        if n >= unit:
            head, rest = divmod(n, unit)
            tail = ("零" if rest < unit // 10 else "") + _int_to_chinese(rest) if rest else ""
            return _int_to_chinese(head) + name + tail


def _read_number(match):
    """把一个阿拉伯数字写成中文读法：70→七十，2.4→二点四，3%→百分之三，2026年→二零二六年。"""
    whole, frac, percent, year = match.group(1), match.group(2), match.group(3), match.group(4)
    if (year and len(whole) == 4) or (len(whole) > 1 and whole[0] == "0"):
        text = "".join(_int_to_chinese(int(c)) for c in whole)
    else:
        text = _int_to_chinese(int(whole))
    if frac:
        text += "点" + "".join(_int_to_chinese(int(c)) for c in frac[1:])
    return ("百分之" if percent else "") + text + (year or "")


def normalize_for_asr(text):
    """把繁体、数字、同音结构助词与标点规整，便于计算中文ASR文字相似度。"""
    s = (text or "").translate(_TRAD_TO_SIMP).lower()
    s = re.sub(r"([0-9]+)(\.[0-9]+)?(%)?(年)?", _read_number, s)  # 文稿写数字、识别结果写汉字时也能比
    reps = [
        ("百分之百", "百分之一百"), ("一十", "十"),
        ("两", "二"), ("勾", "钩"), ("反应", "反映"),
        ("做的", "做得"), ("写的", "写得"),
        ("的", ""), ("地", ""), ("得", ""),
    ]
    for old, new in reps:
        s = s.replace(old, new)
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", s)


def target_punc_positions(target_text):
    """返回(去空白和标点后的字符序列, 后面紧跟标点的字符索引集合)。"""
    clean = []
    punc_after = set()
    for ch in target_text or "":
        if ch in PUNC_SET:
            if clean:
                punc_after.add(len(clean) - 1)
        elif not ch.isspace():
            clean.append(ch)
    return "".join(clean), punc_after


def find_internal_silences_pcm(samples, sample_rate, frame_ms=5, thresh_db=-35.0, min_ms=65):
    """扫描16位单声道PCM内部（去掉首尾静音后）低于thresh_db的静音段。只用标准库。"""
    total = len(samples)
    if total == 0 or sample_rate <= 0:
        return [], 0.0
    step = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = total // step
    if n_frames == 0:
        return [], total / sample_rate

    inv = 1.0 / 32768.0
    # 测量前按峰值在内存里归一到 -2.0 dBFS，保证不同声线/原始电平下的 -35/-55 dB 门限一致
    peak = max((abs(s) for s in samples), default=0) * inv
    norm_scale = (10.0 ** (-2.0 / 20.0) / peak) if peak > 1e-4 else 1.0
    scale = inv * norm_scale

    dbs = []
    silent = []
    first_voiced = -1
    last_voiced = -1
    for f in range(n_frames):
        base = f * step
        acc = 0.0
        for s in samples[base:base + step]:
            v = s * scale
            acc += v * v
        rms = math.sqrt(acc / step + 1e-12)
        db = 20.0 * math.log10(rms)
        dbs.append(db)
        is_sil = db < thresh_db
        silent.append(is_sil)
        if not is_sil:
            if first_voiced < 0:
                first_voiced = f
            last_voiced = f

    if first_voiced < 0 or last_voiced <= first_voiced:
        return [], total / sample_rate

    runs = []
    i = first_voiced
    while i <= last_voiced:
        if silent[i]:
            j = i
            while j <= last_voiced and silent[j]:
                j += 1
            dur_ms = (j - i) * frame_ms
            if dur_ms >= min_ms:
                runs.append({
                    "start": round(i * frame_ms / 1000.0, 3),
                    "end": round(j * frame_ms / 1000.0, 3),
                    "dur_ms": dur_ms,
                    "min_db": round(min(dbs[i:j]), 1),
                })
            i = j
        else:
            i += 1
    return runs, total / sample_rate


def find_internal_silences_wav(wav_path, frame_ms=5, thresh_db=-35.0, min_ms=65):
    """读取16位单声道WAV并扫描内部静音段。"""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"只支持16位PCM WAV：{wav_path}")
    samples = array("h")
    samples.frombytes(raw)
    if ch > 1:
        frames = len(samples) // ch
        samples = array("h", (int(sum(samples[i * ch:(i + 1) * ch]) / ch) for i in range(frames)))
    return find_internal_silences_pcm(samples, sr, frame_ms=frame_ms, thresh_db=thresh_db, min_ms=min_ms)


def analyze_words_and_silences(target_text, words, silences, dur_s, cfg=None):
    """结合词级时间戳与波形静音段，判定非标点异常停顿并计算综合指标。

    words: [{"word": str, "start": float, "end": float}, ...]
    silences: find_internal_silences_* 返回的静音段列表
    """
    cfg = merge_qa_config(cfg)
    hyp = "".join(str(w.get("word", "")) for w in words).strip()

    a = normalize_for_asr(target_text)
    b = normalize_for_asr(hyp)
    sim = SequenceMatcher(None, a, b).ratio() if a else 1.0

    spoken_len = len(re.sub(r"[\s，。、；：！？,.!?;:「」【】“”《》]+", "", target_text or ""))
    cps = spoken_len / max(dur_s, 0.1)

    target_clean, target_punc_after = target_punc_positions(target_text)

    # 把多字词的时间跨度按字符数均分到每个字
    hyp_chars = []  # (char, start_t, end_t)
    for w in words:
        w_str = str(w.get("word", ""))
        spoken = [c for c in w_str if not c.isspace() and c not in PUNC_SET]
        if not spoken:
            continue
        w_start = float(w.get("start", 0.0))
        w_end = float(w.get("end", w_start))
        dt = max(w_end - w_start, 0.01) / len(spoken)
        for idx_c, ch in enumerate(spoken):
            hyp_chars.append((ch, w_start + idx_c * dt, w_start + (idx_c + 1) * dt))

    hyp_clean = "".join(item[0] for item in hyp_chars)
    sm = SequenceMatcher(None, hyp_clean, target_clean)
    hyp_to_target = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                hyp_to_target[i1 + k] = j1 + k
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for k in range(i2 - i1):
                hyp_to_target[i1 + k] = j1 + k

    tol = int(cfg["punc_tolerance_chars"])
    min_pause_ms = int(cfg["min_pause_ms"])
    deep_db = float(cfg["deep_db"])
    long_pause_ms = int(cfg["long_pause_ms"])
    mid_db = float(cfg["mid_db"])
    stretch_pause_ms = int(cfg["stretch_pause_ms"])
    stretch_char_ms = int(cfg["stretch_char_ms"])

    abnormal = []
    for s in silences:
        mid = (s["start"] + s["end"]) / 2.0
        left_idx = -1
        for i, (_, st, en) in enumerate(hyp_chars):
            if (st + en) / 2.0 <= mid:
                left_idx = i
            else:
                break

        near_punc = False
        for d in range(-tol, tol + 1):
            hi = left_idx + d
            if 0 <= hi < len(hyp_chars):
                ti = hyp_to_target.get(hi)
                if ti is not None and ti in target_punc_after:
                    near_punc = True
                    break

        prev_char_ms = 0
        if 0 <= left_idx < len(hyp_chars):
            prev_char_ms = int(round((hyp_chars[left_idx][2] - hyp_chars[left_idx][1]) * 1000))

        before_ctx = hyp_clean[max(0, left_idx - 4):left_idx + 1] if left_idx >= 0 else ""
        after_ctx = hyp_clean[left_idx + 1:left_idx + 6] if left_idx + 1 < len(hyp_chars) else ""

        if not near_punc:
            is_deep = s["dur_ms"] >= min_pause_ms and s["min_db"] <= deep_db
            is_long = s["dur_ms"] >= long_pause_ms and s["min_db"] <= mid_db
            is_stretch = (
                s["dur_ms"] >= stretch_pause_ms
                and s["min_db"] <= deep_db
                and prev_char_ms >= stretch_char_ms
            )
            if is_deep or is_long or is_stretch:
                abnormal.append({
                    **s,
                    "prev_char_ms": prev_char_ms,
                    "ctx": f"{before_ctx}|{after_ctx}",
                })

    if spoken_len < int(cfg["short_text_chars"]):
        cps_lo, cps_hi = cfg["short_cps_range"]
    else:
        cps_lo, cps_hi = cfg["cps_range"]
    rate_ok = float(cps_lo) <= cps <= float(cps_hi)
    asr_ok = sim >= float(cfg["min_asr_sim"]) and rate_ok
    abn_total_ms = sum(p["dur_ms"] for p in abnormal)

    return {
        "dur": round(dur_s, 3),
        "cps": round(cps, 2),
        "sim": round(sim, 4),
        "hyp": hyp,
        "asr_ok": asr_ok,
        "rate_ok": rate_ok,
        "abnormal_pauses": abnormal,
        "n_abnormal": len(abnormal),
        "abn_total_ms": abn_total_ms,
        "clean": asr_ok and len(abnormal) == 0,
    }


def rank_candidate(info):
    """联合打分排序键（越大越好）：咬字语速达标 > 无异常停顿 > 异常停顿总时长越短 > 相似度越高。"""
    return (
        1 if info["asr_ok"] else 0,
        1 if info["n_abnormal"] == 0 else 0,
        -int(info["abn_total_ms"]),
        float(info["sim"]),
    )
