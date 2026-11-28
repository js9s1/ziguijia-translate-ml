"""Tests for user-facing job error mapping."""

from __future__ import annotations

import pytest
from job_errors import humanize_job_error

FFMPEG_CORRUPT_INPUT = (
    "VAAPI batch failed ([out#0/mp4 @ 0x55a197bee880] video:317KiB ... "
    "Conversion failed!); retrying on CPU...\n"
    "FFmpeg batch error: ffmpeg version n9.0.2 ...\n"
    "[h264 @ 0x55f44fac1f80] Invalid NAL unit size (0 > 6076).\n"
    "[vist#35:0/h264 @ 0x55f44e8fb080] Decode error rate 1 exceeds maximum 0.666667\n"
    "Conversion failed!"
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (FFMPEG_CORRUPT_INPUT, "格式或解码错误"),
        ("moov atom not found", "不完整或已损坏"),
        ("OSError: [Errno 28] No space left on device", "磁盘空间不足"),
        ("Permission denied: /home/user/子归家/video/x.mp4", "文件权限不足"),
        ("No such file or directory: '/tmp/input.mp4'", "找不到任务所需的输入文件"),
        ("Downloaded video not found: /video/F1001/F1001.mp4", "找不到任务所需的输入文件"),
        ("gen_video timed out after 0h", "处理超时"),
        ("SRT timestamps are outside the video duration.", "字幕时间轴与视频不匹配"),
        ("Segment count mismatch: 10 original vs 9 adjusted", "字幕时间轴与视频不匹配"),
        ("Unknown encoder 'h264_vaapi'", "视频编码器不可用"),
        ("Error while filtering: Invalid argument", "时间轴/滤镜处理失败"),
        ("Conversion failed!", "视频处理失败"),
    ],
)
def test_known_errors_are_mapped(raw: str, expected: str):
    message = humanize_job_error(raw)

    assert message is not None
    assert expected in message
    assert len(message) <= 500


def test_mapping_is_case_insensitive():
    message = humanize_job_error("INVALID NAL UNIT SIZE (0 > 4465)")

    assert message is not None
    assert "格式或解码错误" in message


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "",
        "Job ABC12345 no longer exists in database",
        "some unrelated internal error",
        # Already-humanized messages must not be re-mapped.
        "输入 MP4 文件有误：视频在 01:00–01:48 存在格式/解码错误，导致视频无法解码。"
        " (Input MP4 error: format/decode errors at 01:00–01:48.)",
    ],
)
def test_unknown_or_already_humanized_errors_are_left_alone(raw: str | None):
    assert humanize_job_error(raw) is None


class _DummyConn:
    def __init__(self):
        self.params = None
        self.committed = False

    def execute(self, _sql, params):
        self.params = params

    def commit(self):
        self.committed = True


class _DummyJobQueue:
    def __init__(self):
        self.conn = _DummyConn()

    def _get_conn(self):
        return self.conn


def test_try_mark_failed_humanizes_db_and_pubsub(monkeypatch):
    import job_worker

    published = {}

    def fake_publish(access_code, status, **extra):
        published.update(access_code=access_code, status=status, **extra)

    monkeypatch.setattr(job_worker, "publish_job_status", fake_publish)

    jq = _DummyJobQueue()
    formatted = job_worker._format_job_error(RuntimeError(FFMPEG_CORRUPT_INPUT))
    job_worker._try_mark_failed(jq, "9506C164", formatted)

    expected = humanize_job_error(FFMPEG_CORRUPT_INPUT)
    assert expected is not None
    assert jq.conn.params[1] == expected
    assert jq.conn.committed is True
    assert published == {
        "access_code": "9506C164",
        "status": "failed",
        "error": expected,
    }


def test_try_mark_failed_keeps_unmapped_error(monkeypatch):
    import job_worker

    monkeypatch.setattr(job_worker, "publish_job_status", lambda *a, **k: None)

    jq = _DummyJobQueue()
    job_worker._try_mark_failed(jq, "ABC12345", "custom internal failure")

    assert jq.conn.params[1] == "custom internal failure"
