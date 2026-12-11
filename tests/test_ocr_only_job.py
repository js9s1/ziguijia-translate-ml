"""OCR-only jobs must read their output name from the canonical envelope."""

import contextlib
import os
from unittest import mock

import video_ocr_job


def _run_job(tmp_path, params, video_name="clip.mp4"):
    video = tmp_path / video_name
    video.write_bytes(b"x")
    job_data = {
        "access_code": "TEST1234",
        "video_file": str(video),
        "output_dir": str(tmp_path),
        "params": params,
    }

    with mock.patch.object(
        video_ocr_job,
        "open_proc_log",
        mock.MagicMock(return_value=contextlib.nullcontext((None, None))),
    ), mock.patch.object(video_ocr_job.subprocess, "run") as run, mock.patch.object(
        video_ocr_job.os.path, "exists", return_value=True
    ), mock.patch.object(
        video_ocr_job, "job_log", mock.MagicMock()
    ), mock.patch.object(
        video_ocr_job, "_detect_srt_language", return_value="zh"
    ), mock.patch.object(
        video_ocr_job, "get_job_queue", mock.MagicMock()
    ):
        run.return_value = mock.MagicMock(returncode=0)
        video_ocr_job._run_ocr_only_job(job_data)
        cmd = run.call_args.args[0]
        return cmd[cmd.index("-o") + 1]


def test_output_name_comes_from_envelope(tmp_path):
    out = _run_job(tmp_path, {"output": {"filename": "custom.srt"}})
    assert out == os.path.join(str(tmp_path), "custom.srt")


def test_output_name_falls_back_to_video_name(tmp_path):
    out = _run_job(tmp_path, {})
    assert out == os.path.join(str(tmp_path), "clip_ocr.srt")
