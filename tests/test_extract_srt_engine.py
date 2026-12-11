"""Extract-SRT jobs must honour the engine stored in the nested job params.

The queue worker rebuilds ``job_data`` from the flat DB columns and puts the
canonical envelope under ``job_data["params"]``.  ``extract_engine`` is not a
column, so reading the flat key silently defaulted every job to OCR.
"""

import contextlib
import os
from unittest import mock

import video_custom_job
import video_ning_job


def _run_custom(job_data):
    with mock.patch.object(
        video_custom_job,
        "open_proc_log",
        mock.MagicMock(return_value=contextlib.nullcontext((None, None))),
    ), mock.patch.object(video_custom_job, "CheckpointHelper", mock.MagicMock()), mock.patch.object(
        video_custom_job, "run_extract_audio_ckpt", mock.MagicMock(return_value="/tmp/a.wav")
    ), mock.patch.object(
        video_custom_job, "run_whisper_ckpt", mock.MagicMock()
    ) as whisper, mock.patch.object(
        video_custom_job, "run_ocr_only_step", mock.MagicMock()
    ) as ocr, mock.patch.object(video_custom_job, "job_log", mock.MagicMock()):
        video_custom_job._run_video_extract_srt_job(job_data)
        return whisper, ocr


def _run_ning(job_data):
    with mock.patch.object(
        video_ning_job,
        "open_proc_log",
        mock.MagicMock(return_value=contextlib.nullcontext((None, None))),
    ), mock.patch.object(video_ning_job, "CheckpointHelper", mock.MagicMock()), mock.patch.object(
        video_ning_job, "run_download_ckpt", mock.MagicMock(return_value="/tmp/v.mp4")
    ), mock.patch.object(
        video_ning_job, "run_extract_audio_ckpt", mock.MagicMock(return_value="/tmp/a.wav")
    ), mock.patch.object(
        video_ning_job, "run_whisper_ckpt", mock.MagicMock()
    ) as whisper, mock.patch.object(
        video_ning_job, "run_ocr_only_step", mock.MagicMock()
    ) as ocr, mock.patch.object(video_ning_job, "job_log", mock.MagicMock()):
        video_ning_job._run_video_ning_extract_srt_job(job_data)
        return whisper, ocr


def _custom_job(tmp_path, engine):
    return {
        "access_code": "TEST1234",
        "output_dir": str(tmp_path),
        "video_file": os.path.join(tmp_path, "in.mp4"),
        "params": {"video": {"extract_engine": engine}},
    }


def _ning_job(tmp_path, engine):
    return {
        "access_code": "TEST5678",
        "output_dir": str(tmp_path),
        "video_number": "00001",
        "params": {"video": {"extract_engine": engine}},
    }


def test_custom_extract_srt_honours_nested_whisper_engine(tmp_path):
    whisper, ocr = _run_custom(_custom_job(tmp_path, "whisper"))
    assert whisper.called
    assert not ocr.called


def test_ning_extract_srt_honours_nested_whisper_engine(tmp_path):
    whisper, ocr = _run_ning(_ning_job(tmp_path, "whisper"))
    assert whisper.called
    assert not ocr.called


def test_custom_extract_srt_honours_nested_ocr_engine(tmp_path):
    whisper, ocr = _run_custom(_custom_job(tmp_path, "ocr"))
    assert ocr.called
    assert not whisper.called
