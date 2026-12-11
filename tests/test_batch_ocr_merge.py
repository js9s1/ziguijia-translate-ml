"""Batch OCR merge drops letter-only noise from mostly-Chinese videos."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "batch"))

import batch_pipeline


def _ts(ms):
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, mmm = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{mmm:03d}"


def _merge(tmp_path, texts):
    raw = tmp_path / "raw.srt"
    out = tmp_path / "out.srt"
    blocks = []
    for idx, text in enumerate(texts, 1):
        start = (idx - 1) * 333
        blocks.append(f"{idx}\n{_ts(start)} --> {_ts(start + 333)}\n{text}\n")
    raw.write_text("\n".join(blocks))
    return batch_pipeline._merge_srt(str(raw), str(out))


def test_latin_only_noise_dropped_in_chinese_video(tmp_path):
    merged = _merge(
        tmp_path,
        ["开头字幕"] * 3
        + ["测试字幕一"] * 3
        + ["A"] * 3
        + ["UNAR"] * 3
        + ["OK"] * 3
        + ["中间字幕"] * 3
        + ["谢谢观看"] * 3,
    )
    texts = [text for _, text in merged]
    assert texts == ["开头字幕", "测试字幕一", "OK", "中间字幕", "谢谢观看"]


def test_latin_only_cues_kept_in_english_video(tmp_path):
    merged = _merge(tmp_path, ["Hello"] * 3 + ["A"] * 3 + ["World"] * 3)
    texts = [text for _, text in merged]
    assert texts == ["Hello", "A", "World"]
