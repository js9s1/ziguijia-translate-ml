"""User-facing job error messages.

Raw FFmpeg/subprocess output is noisy and can be hundreds of lines long.
The job result page only has room for a short explanation, so this module
maps well-known failure signatures to concise, actionable messages.

The raw error is still written to the per-job ``job.log`` and the server
error log; only the value stored in ``jobs.error`` (and published to the
UI) is replaced.
"""

from __future__ import annotations

import re

# Ordered rules: the first match wins.  Keep the specific media/decode
# rules ahead of the generic FFmpeg rule, because one failure often emits
# several messages (e.g. "VAAPI batch failed" followed by NAL errors).
_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"no space left on device|disk quota exceeded|not enough space|errno 28\b", re.I),
        "磁盘空间不足，任务无法继续。请清理磁盘空间后重新提交任务。 (Disk full — free up space and restart the job.)",
    ),
    (
        re.compile(r"moov atom not found|invalid mp4|mp4.*truncated|truncated mp4", re.I),
        "输入 MP4 文件不完整或已损坏，无法读取视频索引。请重新导出/上传完整文件后重新提交任务。 "
        "(Incomplete/corrupt MP4 — re-export or re-upload the complete file and restart the job.)",
    ),
    (
        re.compile(
            r"invalid nal unit"
            r"|error splitting the input into nal units"
            r"|decode error rate .* exceeds maximum"
            r"|error submitting packet to decoder"
            r"|could not find codec parameters"
            r"|invalid data found when processing input",
            re.I,
        ),
        "输入文件有误：视频/音频文件存在格式或解码错误，部分内容无法读取。"
        "请清理并重新导出/上传文件后重新提交任务。 "
        "(Input file error: format/decode errors detected; please clean up the file, "
        "re-upload it, and restart the job.)",
    ),
    (
        re.compile(r"permission denied|access is denied|errno 13\b", re.I),
        "文件权限不足，任务无法读取或写入所需文件。请检查文件权限后重新提交任务。 "
        "(Permission denied — check file permissions and restart the job.)",
    ),
    (
        re.compile(
            r"no such file or directory|file not found|downloaded video not found"
            r"|cannot find the (?:input )?file",
            re.I,
        ),
        "找不到任务所需的输入文件。请确认文件存在并重新提交任务。 "
        "(Required input file not found — check the file and restart the job.)",
    ),
    (
        re.compile(r"timed out|timeout expired|timeout after|exceeded timeout", re.I),
        "处理超时，任务已停止。请稍后重试；若持续超时，请缩短视频或检查系统负载。 "
        "(Processing timed out — retry, or shorten the video / check system load.)",
    ),
    (
        re.compile(
            r"srt (?:timestamps )?(?:are )?outside the video duration"
            r"|segment count mismatch"
            r"|original and adjusted srt"
            r"|subtitle.*(?:outside|mismatch)",
            re.I,
        ),
        "字幕时间轴与视频不匹配（超出视频时长或段数不一致）。请使用与视频时长一致的字幕文件后重新提交任务。 "
        "(SRT timing does not match the video — use an SRT matching the video and restart the job.)",
    ),
    (
        re.compile(
            r"unknown encoder|encoder .* not found|cannot load libcuda"
            r"|vaapi.*(?:failed|error)|hwupload.*(?:failed|error)"
            r"|failed to initiali[sz]e vaapi|device creation failed",
            re.I | re.S,
        ),
        "视频编码器不可用或编码失败。请重试；若持续失败，请检查 FFmpeg/VAAPI 配置。 "
        "(Video encoder unavailable or failed — retry, or check the FFmpeg/VAAPI setup.)",
    ),
    (
        re.compile(
            r"error while filtering|error initializing filter|error reinitializing filters"
            r"|failed to configure output pad",
            re.I,
        ),
        "视频时间轴/滤镜处理失败，可能是输入文件损坏或格式不兼容。请清理输入文件后重新提交任务。 "
        "(Video timeline/filter processing failed — the input file may be damaged or incompatible.)",
    ),
    (
        re.compile(r"conversion failed|ffmpeg.*(?:failed|error)|gen_video failed|ffmpeg exited with code", re.I | re.S),
        "视频处理失败（FFmpeg）。请检查输入文件是否完整、格式是否受支持后重新提交任务。 "
        "(Video processing failed in FFmpeg — check that the input file is complete and supported.)",
    ),
)


def humanize_job_error(message: str | None) -> str | None:
    """Return a short user-facing message for a known failure, else ``None``.

    ``None`` means the caller should keep its existing error text (which is
    already cleaned/truncated elsewhere).  Messages that have already been
    mapped do not contain the raw signatures, so calling this twice is safe.
    """
    if not message:
        return None

    text = str(message)
    for pattern, friendly in _RULES:
        if pattern.search(text):
            return friendly
    return None
