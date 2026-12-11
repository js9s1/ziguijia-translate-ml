"""Regression tests for the SRT merge step in rapid_videocr_pipeline.sh.

Two failure modes are covered:
- A short Chinese cue recognized with slight frame-to-frame jitter (e.g.
  "R 但是" then "但是") must survive the one-off noise filter.
- Two consecutive but different subtitles (e.g. "...基督..." then "...佛...")
  must not be merged just because they are similar.
"""

import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "rapid_videocr_pipeline.sh"
MARKER = 'echo "[4/4] Merging adjacent duplicate segments..."\n'


def _merge_section() -> str:
    text = SCRIPT.read_text()
    start = text.index(MARKER) + len(MARKER)
    end = text.index('\n"\n\necho ""', start) + 2
    return text[start:end]


def _ts(ms: int) -> str:
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, mmm = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{mmm:03d}"


def _run_merge(tmp_path, texts):
    raw = tmp_path / "raw.srt"
    out = tmp_path / "out.srt"
    merge_sh = tmp_path / "merge.sh"
    merge_sh.write_text(_merge_section())

    blocks = []
    for idx, text in enumerate(texts, 1):
        start = (idx - 1) * 333
        blocks.append(f"{idx}\n{_ts(start)} --> {_ts(start + 333)}\n{text}\n")
    raw.write_text("\n".join(blocks))

    env = dict(
        os.environ,
        RAW_SRT=str(raw),
        OUTPUT_SRT=str(out),
        PYTHON_BIN=sys.executable,
    )
    result = subprocess.run(
        ["bash", str(merge_sh)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "After:" in result.stdout

    text = out.read_text()
    cues = [b.strip().split("\n") for b in text.strip().split("\n\n") if b.strip()]
    return ["\n".join(c[2:]) for c in cues]


def test_short_chinese_cue_survives_merge(tmp_path):
    texts = (
        ["测试字幕一"] * 4
        + ["R 但是", "但是"]
        + ["后续字幕"] * 3
        + ["A", "一一一"]
        + ["谢谢观看"] * 3
    )
    cue_texts = _run_merge(tmp_path, texts)

    assert "但是" in cue_texts
    assert all(not c.startswith("R ") for c in cue_texts)
    # Pure-noise one-off lines are still removed.
    assert "A" not in cue_texts
    assert "一一一" not in cue_texts
    # Adjacent duplicate frames merge into one cue.
    assert cue_texts.count("测试字幕一") == 1
    assert cue_texts.count("后续字幕") == 1
    assert cue_texts.count("谢谢观看") == 1
    assert len(cue_texts) == 4


def test_latin_only_cues_dropped_in_chinese_video(tmp_path):
    texts = (
        ["开头字幕"] * 3
        + ["测试字幕一"] * 4
        + ["A"] * 3
        + ["UNAR"] * 3
        + ["OK"] * 3
        + ["中间字幕"] * 3
        + ["谢谢观看"] * 3
    )
    cue_texts = _run_merge(tmp_path, texts)

    assert "A" not in cue_texts
    assert "UNAR" not in cue_texts
    assert "OK" in cue_texts
    assert cue_texts == ["开头字幕", "测试字幕一", "OK", "中间字幕", "谢谢观看"]


def test_latin_only_cues_kept_in_english_video(tmp_path):
    texts = ["Hello"] * 4 + ["A"] * 3 + ["World"] * 3
    cue_texts = _run_merge(tmp_path, texts)

    assert "A" in cue_texts
    assert cue_texts == ["Hello", "A", "World"]


def test_same_length_ocr_variant_merges(tmp_path):
    texts = (
        ["测试字幕一"] * 4
        + ["欲火焚烧"] * 3
        + ["獄火黄烧"] * 2
        + ["谢谢观看"] * 3
    )
    cue_texts = _run_merge(tmp_path, texts)

    assert cue_texts.count("欲火焚烧") == 1
    assert "獄火黄烧" not in cue_texts
    assert len(cue_texts) == 3


def test_distinct_consecutive_cues_stay_separate(tmp_path):
    texts = (
        ["测试字幕一"] * 4
        + ["他也不知道基督是什么"] * 4
        + ["他也不知道佛是什么"] * 5
        + ["结尾字幕"] * 3
    )
    cue_texts = _run_merge(tmp_path, texts)

    assert "他也不知道基督是什么" in cue_texts
    assert "他也不知道佛是什么" in cue_texts
    assert cue_texts.count("他也不知道基督是什么") == 1
    assert cue_texts.count("他也不知道佛是什么") == 1
    assert len(cue_texts) == 4
