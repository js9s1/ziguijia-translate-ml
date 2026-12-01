#!/usr/bin/env python3
"""
Modify video track to match adjusted audio timing.

Reads the original SRT and adjusted SRT (from gen_audio.py) along with
changed_segments.json, then stretches the video track segments where
audio duration differs from original.

Usage:
    python gen_video.py <video_file> <original_srt> <adjusted_srt> <changed_json> [--output OUTPUT]
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import srt

sys.path.append(os.path.join(os.path.dirname(__file__), "chatterbox-server"))
from video_util import read_srt_text

VAAPI_DEVICE = "/dev/dri/renderD128"

CAPTION_DETECT_SCRIPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "detect_caption_band.py"
)

# Chinese-text band in the reference 1280x720 frame (x, y, w, h).
# The downloaded/uploaded source videos are 720p-derived, so the
# original coordinates were tuned for that size. Used only as a fallback
# when caption-band detection fails.
_DELOGO_BASE_W = 1280
_DELOGO_BASE_H = 720
_DELOGO_BASE_RECT = (100, 600, 1060, 80)


def _detect_caption_band(video_path: str) -> tuple[int, int] | None:
    """Run detect_caption_band.py; return (y0, y1) band or None on failure."""
    if not os.path.isfile(CAPTION_DETECT_SCRIPT):
        return None
    try:
        out = subprocess.run(
            [sys.executable, CAPTION_DETECT_SCRIPT, video_path],
            capture_output=True,
            text=True,
            timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.match(r"^(\d+),(\d+)$", out.stdout.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _caption_blur_filter(
    width: int | None,
    height: int | None,
    band: tuple[int, int] | None = None,
    radius: int | None = None,
) -> str:
    """Build a region-blur filter graph for hiding captions.

    Splits the frame, crops the caption region, applies a double-pass
    spatial median blur, and overlays it back. Median was chosen over
    Gaussian/box blur because it replaces text strokes with the actual
    local background: no blur haze on flat backgrounds, minimal damage
    to background texture, and the result is unreadable even to OCR
    (a single gblur pass leaves enough residual contrast that OCR can
    still recover the text).

    When *band* (y0, y1, in source pixels) is given — from caption-band
    detection — the full-width band is used. Otherwise fall back to the
    hard-coded rectangle scaled from the 1280x720 reference.
    """
    if not width or not height:
        raise RuntimeError("Cannot determine video dimensions for blur")
    if band is not None:
        y0, y1 = band
        # Cover the full band: floor y0 to even, ceil y1 to even so the
        # rectangle never leaves a 1px strip of subtitle unblurred.
        y = max(0, y0 - y0 % 2)
        y1e = min(height, y1 + (y1 % 2))
        x, w, h = 0, width, y1e - y
    else:
        x, y, w, h = _DELOGO_BASE_RECT
        x = int(round(x * width / _DELOGO_BASE_W))
        y = int(round(y * height / _DELOGO_BASE_H))
        w = int(round(w * width / _DELOGO_BASE_W))
        h = int(round(h * height / _DELOGO_BASE_H))
    # Keep the crop/overlay rectangle aligned to even pixels for
    # yuv420p chroma planes (crop+overlay allow edge-to-edge regions,
    # unlike delogo which required a >=2px margin).
    x, y, w, h = (v - v % 2 for v in (x, y, w, h))
    w = max(2, w)
    h = max(2, h)
    x = max(0, min(x, width - w))
    y = max(0, min(y, height - h))
    if radius is None:
        radius = max(8, h // 10)
    return (
        f"format=yuv420p,split[a][b];"
        f"[a]crop={w}:{h}:{x}:{y},median=radius={radius},median=radius={radius}[c];"
        f"[b][c]overlay={x}:{y}"
    )


def _segment_filter(batch: list[dict], use_vaapi: bool) -> tuple[str, str]:
    """Build the per-batch filter graph and its output label."""
    filter_parts = []
    for i, seg in enumerate(batch):
        stretch = seg["stretch"]
        if stretch != 1.0:
            filter_parts.append(f"[{i}:v]setpts={stretch}*PTS,setpts=PTS-STARTPTS[v{i}]")
        else:
            filter_parts.append(f"[{i}:v]setpts=PTS-STARTPTS[v{i}]")
    n = len(batch)
    labels = "".join(f"[v{i}]" for i in range(n))
    filter_parts.append(f"{labels}concat=n={n}:v=1:a=0[outv]")
    if use_vaapi:
        filter_parts.append("[outv]format=nv12,hwupload[hw]")
        return ";".join(filter_parts), "[hw]"
    filter_parts.append("[outv]format=yuv420p[out]")
    return ";".join(filter_parts), "[out]"


def _build_segment_batch_cmd(video_file: str, batch: list[dict], out_path: str, use_vaapi: bool) -> list[str]:
    """Encode one batch on VAAPI, or with libx264 when the GPU is unusable."""
    cmd = ["ffmpeg", "-y"]
    if use_vaapi:
        cmd.extend(["-hwaccel_output_format", "nv12"])
    for seg in batch:
        cmd.extend(["-ss", str(seg["start"]), "-to", str(seg["end"]), "-i", video_file])
    filter_str, out_label = _segment_filter(batch, use_vaapi)
    if use_vaapi:
        cmd.extend(["-vaapi_device", VAAPI_DEVICE])
    cmd.extend(["-filter_complex", filter_str, "-map", out_label])
    if use_vaapi:
        cmd.extend(["-c:v", "h264_vaapi", "-qp", "23"])
    else:
        cmd.extend(["-c:v", "libx264", "-crf", "23", "-preset", "fast"])
    cmd.append(out_path)
    return cmd


def _build_concat_cmd(group: list[str], out_path: str, use_vaapi: bool) -> list[str]:
    """Concatenate batch files on VAAPI, or with libx264 as a CPU fallback."""
    cmd = ["ffmpeg", "-y"]
    if use_vaapi:
        cmd.extend(["-hwaccel_output_format", "nv12", "-vaapi_device", VAAPI_DEVICE])
    for path in group:
        cmd.extend(["-i", path])
    n = len(group)
    if n > 1:
        labels = "".join(f"[{i}:v]" for i in range(n))
        filter_str = f"{labels}concat=n={n}:v=1:a=0[outv];[outv]"
    else:
        filter_str = "[0:v]"
    if use_vaapi:
        filter_str += "format=nv12,hwupload[hw]"
        out_label = "[hw]"
        encoder = ["-c:v", "h264_vaapi", "-qp", "23"]
    else:
        filter_str += "format=yuv420p[out]"
        out_label = "[out]"
        encoder = ["-c:v", "libx264", "-crf", "23", "-preset", "fast"]
    cmd.extend(["-filter_complex", filter_str, "-map", out_label, *encoder, out_path])
    return cmd


def _ffmpeg_error_lines(stderr: str | None, exit_status: int) -> str:
    """Last stderr lines of a failed ffmpeg run (no command line)."""
    lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    return "; ".join(lines[-3:]) or f"exit status {exit_status}"


def _run_ffmpeg(cmd, timeout=3600):
    """Run an ffmpeg command, raising a clean error message on failure.

    ffmpeg stderr (which contains the real error) is printed to the job
    log; the raised exception never includes the raw command line.
    """
    result = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        raise RuntimeError(f"FFmpeg failed: {_ffmpeg_error_lines(result.stderr, result.returncode)}")


def get_video_info(video_file):
    """Get video duration using ffprobe."""
    # Reject empty files early with a clear error
    file_size = os.path.getsize(video_file)
    if file_size == 0:
        raise ValueError(f"Video file is empty (0 bytes): {video_file}")
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            video_file,
        ],
        capture_output=True,
        text=True,
    )
    data = json.loads(result.stdout)
    if "format" not in data:
        raise ValueError(f"Cannot read video file (ffprobe returned no format info): {video_file}")
    duration = float(data["format"]["duration"])
    width = height = None
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            width = stream.get("width")
            height = stream.get("height")
            break
    return {"duration": duration, "width": width, "height": height}


def calculate_segments(original_subs, adjusted_subs, changed_indices):
    """
    Calculate which video segments need stretching and by how much.

    Returns list of dicts with:
        - index: segment index
        - orig_start, orig_end: original timing
        - adj_start, adj_end: adjusted timing (from gen_audio output)
        - stretch_factor: how much to stretch video
        - is_changed: whether this segment is in changed_indices
    """
    segments = []

    for i in range(len(original_subs)):
        orig = original_subs[i]
        adj = adjusted_subs[i]

        orig_duration = (orig.end - orig.start).total_seconds()
        adj_duration = (adj.end - adj.start).total_seconds()

        # Calculate stretch factor (adj_duration / orig_duration).
        # Never squeeze — only stretch to accommodate longer audio.
        if orig_duration > 0:
            stretch_factor = max(1.0, adj_duration / orig_duration)
        else:
            stretch_factor = 1.0

        segments.append(
            {
                "index": i,
                "orig_start": orig.start.total_seconds(),
                "orig_end": orig.end.total_seconds(),
                "orig_duration": orig_duration,
                "adj_start": adj.start.total_seconds(),
                "adj_end": adj.end.total_seconds(),
                "adj_duration": adj_duration,
                "stretch_factor": stretch_factor,
                "is_changed": i in changed_indices,
            }
        )

    return segments


def process_video(video_file, segments, output_file):
    """Process video by cutting, stretching, and concatenating segments.

    Each subtitle segment's video source is the original timing (*orig_start* … *orig_end*),
    stretched by *adj_duration / orig_duration* so the video length matches the adjusted audio.
    Gaps between subtitles use the adjusted timing so that segment *i* is placed at
    :math:`adj\\_start[i]` in the output — this eliminates systematic drift over hundreds of
    segments without needing a post-hoc correction pass.

    Returns the designed total duration of the output timeline (subtitle segments,
    inter-segment gaps, plus any leading/trailing video content).  This is the length
    the output video *should* have; the caller uses it to correct the small per-segment
    frame-boundary rounding drift that ffmpeg accumulates.
    """
    temp_dir = tempfile.mkdtemp(prefix="gen_video_")

    try:
        video_info = get_video_info(video_file)
        video_duration = video_info["duration"]

        segment_data = []

        # ── Build segment list ──────────────────────────────
        # Track the output position explicitly so that gap stretching
        # absorbs any drift introduced by the max(1.0, …) clamp on
        # subtitle segments.
        video_cumul = 0.0

        # ── Filter segments past video end ──────────────────
        # SRT timestamps may extend beyond the actual video duration
        # (e.g. user uploads a 4:30 SRT for a 2:46 video).
        # Clamp / discard segments accordingly instead of crashing ffmpeg.
        valid_segments = []
        for seg in segments:
            if seg["orig_start"] >= video_duration:
                break  # past end — stop here
            if seg["orig_end"] > video_duration:
                # Clamp the segment to video end
                excess = seg["orig_end"] - video_duration
                seg = dict(seg)
                seg["orig_end"] = video_duration
                seg["orig_duration"] = seg["orig_end"] - seg["orig_start"]
                seg["adj_end"] = max(seg["adj_start"], seg["adj_end"] - excess * seg.get("stretch_factor", 1.0))
                seg["adj_duration"] = seg["adj_end"] - seg["adj_start"]
            valid_segments.append(seg)

        # ── Leading gap ────────────────────────────────────
        # Leading gap: from video start to the first subtitle's *adjusted* start.
        if valid_segments:
            first_adj_start = valid_segments[0]["adj_start"]
            first_orig_start = valid_segments[0]["orig_start"]
            if first_adj_start > 0 and first_orig_start > 0:
                stretch = first_adj_start / first_orig_start
                segment_data.append(
                    {"start": 0, "end": min(first_orig_start, video_duration), "stretch": stretch, "is_subtitle": False}
                )
                video_cumul += first_orig_start * stretch

        # ── Subtitle segments with inter-segment gaps ──────
        for i, seg in enumerate(valid_segments):
            orig_start = seg["orig_start"]
            orig_end = seg["orig_end"]
            adj_start = seg["adj_start"]
            adj_end = seg["adj_end"]
            orig_dur = seg["orig_duration"]
            adj_dur = seg["adj_duration"]

            # Gap before this subtitle.
            if i > 0:
                prev_orig_end = valid_segments[i - 1]["orig_end"]
                orig_gap = orig_start - prev_orig_end
                needed_gap = adj_start - video_cumul

                if orig_gap > 0.001:
                    gap_start = prev_orig_end
                    gap_end = min(orig_start, video_duration)
                elif needed_gap > 0.001:
                    gap_start = max(0, prev_orig_end - 0.04)
                    gap_end = min(prev_orig_end, video_duration)
                    orig_gap = gap_end - gap_start
                else:
                    orig_gap = 0.0  # skip this gap

                if orig_gap > 0:
                    stretch = needed_gap / orig_gap
                    stretch = max(0.0, min(100.0, stretch))
                    segment_data.append({"start": gap_start, "end": gap_end, "stretch": stretch, "is_subtitle": False})
                    video_cumul += orig_gap * stretch

            # Subtitle segment.
            stretch = adj_dur / orig_dur if orig_dur > 0 else 1.0
            stretch = max(1.0, min(10.0, stretch))
            segment_data.append(
                {"start": orig_start, "end": min(orig_end, video_duration), "stretch": stretch, "is_subtitle": True}
            )
            video_cumul += orig_dur * stretch

        # ── Trailing gap ───────────────────────────────────
        if valid_segments:
            last_orig_end = valid_segments[-1]["orig_end"]
            if last_orig_end < video_duration:
                segment_data.append(
                    {"start": last_orig_end, "end": video_duration, "stretch": 1.0, "is_subtitle": False}
                )

        # ── Validate total vs audio end ─────────────────────
        # The designed timeline may legitimately extend past the last
        # subtitle's adjusted end: trailing video content after the final
        # cue is kept at its natural duration.  Only the frame-boundary
        # drift of the actual encode (vs this designed total) needs the
        # post-hoc setpts correction in main().
        total_duration = sum((s["end"] - s["start"]) * s["stretch"] for s in segment_data)
        if valid_segments:
            expected_end = valid_segments[-1]["adj_end"]
            tail = total_duration - expected_end
            if abs(tail) > 1.0:
                print(
                    f"Note: designed video length {total_duration:.2f}s extends "
                    f"{tail:+.2f}s past adjusted audio end {expected_end:.2f}s "
                    f"(trailing video content, trimmed at mux)"
                )
            elif abs(tail) > 0.01:
                print(f"Timing check: video={total_duration:.2f}s  audio-end={expected_end:.2f}s  tail={tail:+.3f}s")

        # ── Build filter-graph batches ──────────────────────
        # Instead of one ffmpeg process per segment (1215× VAAPI init),
        # we pack many segments into a single filter_complex.  Each batch
        # feeds the source video once per segment with -ss/-to for
        # keyframe-seeking, then trim+setpts → concat → h264_vaapi encode.
        # Result: ~29 ffmpeg processes instead of ~1215, with one VAAPI
        # init per batch instead of one per segment.
        MAX_BATCH_SEGMENTS = 42  # -ss/-to pairs + filter_complex ≈ 180 args, well under OS limits

        # VAAPI can lose its amdgpu context under load ("The CS has
        # cancelled because the context is lost").  Fall back to libx264
        # for the rest of the job instead of failing the whole render.
        use_vaapi = True

        batch_files = []
        for batch_idx in range(0, len(segment_data), MAX_BATCH_SEGMENTS):
            batch = segment_data[batch_idx : batch_idx + MAX_BATCH_SEGMENTS]
            batch_out = os.path.join(temp_dir, f"batch_{batch_idx:04d}.mp4")

            print(f"  Batch {batch_idx:04d}: {len(batch)} segments → single ffmpeg")
            result = subprocess.run(
                _build_segment_batch_cmd(video_file, batch, batch_out, use_vaapi),
                check=False,
                capture_output=True,
                text=True,
                timeout=3600,
            )
            if result.returncode != 0 and use_vaapi:
                print(
                    f"VAAPI batch failed ({_ffmpeg_error_lines(result.stderr, result.returncode)}); retrying on CPU...",
                    file=sys.stderr,
                )
                use_vaapi = False
                result = subprocess.run(
                    _build_segment_batch_cmd(video_file, batch, batch_out, False),
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=3600,
                )
            if result.returncode != 0:
                print(f"FFmpeg batch error: {result.stderr[:50000]}", file=sys.stderr)
                raise RuntimeError(f"FFmpeg failed: {_ffmpeg_error_lines(result.stderr, result.returncode)}")

            # Validate
            probe = subprocess.run(
                ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-select_streams", "v", batch_out],
                capture_output=True,
                text=True,
            )
            probe_data = json.loads(probe.stdout) if probe.stdout.strip() else {"streams": []}
            if not probe_data.get("streams"):
                print(f"Warning: batch {batch_idx:04d} has no video stream, skipping")
                continue
            batch_files.append(batch_out)

        # ── Hierarchical concat of batch outputs ─────────────
        if not batch_files:
            raise RuntimeError(
                "No video segments produced — SRT timestamps may be outside "
                f"the video duration ({video_duration:.1f}s). "
                "Check that the SRT matches the uploaded video clip."
            )
        if len(batch_files) == 1:
            shutil.copy(batch_files[0], output_file)
        else:
            # Same MAX size, but now there are ~29 batches instead of 1215
            batch_list = batch_files
            level = 0
            while len(batch_list) > 1:
                level += 1
                next_batch = []
                for bi in range(0, len(batch_list), MAX_BATCH_SEGMENTS):
                    group = batch_list[bi : bi + MAX_BATCH_SEGMENTS]
                    if len(group) == 1:
                        next_batch.append(group[0])
                        continue
                    out_name = os.path.join(temp_dir, f"L{level}_batch{bi:04d}.mp4")
                    result = subprocess.run(
                        _build_concat_cmd(group, out_name, use_vaapi),
                        check=False,
                        capture_output=True,
                        text=True,
                    )
                    if result.returncode != 0 and use_vaapi:
                        print(
                            "VAAPI concat failed "
                            f"({_ffmpeg_error_lines(result.stderr, result.returncode)}); retrying on CPU...",
                            file=sys.stderr,
                        )
                        use_vaapi = False
                        result = subprocess.run(
                            _build_concat_cmd(group, out_name, False),
                            check=False,
                            capture_output=True,
                            text=True,
                        )
                    if result.returncode != 0:
                        print(f"FFmpeg error (L{level} batch {bi}): {result.stderr[:50000]}", file=sys.stderr)
                        raise RuntimeError(
                            f"FFmpeg failed: {_ffmpeg_error_lines(result.stderr, result.returncode)}"
                        )
                    next_batch.append(out_name)
                batch_list = next_batch

            shutil.copy(batch_list[0], output_file)

        print(f"Modified video saved to: {output_file}")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return total_duration


def main():
    parser = argparse.ArgumentParser(description="Modify video track to match adjusted audio timing")
    parser.add_argument(
        "video_file",
        help="Input video file (decompressed mp4)",
    )
    parser.add_argument(
        "original_srt",
        help="Original SRT file (input to gen_audio)",
    )
    parser.add_argument(
        "adjusted_srt",
        help="Adjusted SRT file (output from gen_audio)",
    )
    parser.add_argument(
        "changed_json",
        help="JSON file listing changed segment indices",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output video file (default: input_video_modified.mp4)",
    )
    parser.add_argument(
        "--audio-wav",
        default=None,
        help="Audio WAV file (default: <adjusted_srt_dir>/output.wav)",
    )
    parser.add_argument(
        "--blur",
        action="store_true",
        default=False,
        help="Apply region blur to hide Chinese text before final mux",
    )
    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.video_file):
        print(f"Error: Video file not found: {args.video_file}")
        sys.exit(1)

    if not os.path.exists(args.original_srt):
        print(f"Error: Original SRT file not found: {args.original_srt}")
        sys.exit(1)

    if not os.path.exists(args.adjusted_srt):
        print(f"Error: Adjusted SRT file not found: {args.adjusted_srt}")
        sys.exit(1)

    if not os.path.exists(args.changed_json):
        print(f"Error: Changed segments JSON not found: {args.changed_json}")
        sys.exit(1)

    output_file = args.output or args.video_file.replace(".mp4", "_modified.mp4")

    # Guard: input and output must not point to the same file — ffmpeg -y
    # opens the output for writing first, which truncates the input.
    if os.path.abspath(args.video_file) == os.path.abspath(output_file):
        _fallback = args.video_file + ".source"
        print(f"WARNING: input path == output path, renamed source to {_fallback}")
        os.rename(args.video_file, _fallback)
        # Re-point args.video_file to the renamed source
        args.video_file = _fallback

    # Validate inputs
    if not os.path.exists(args.video_file):
        print(f"Error: Video file not found: {args.video_file}")
        sys.exit(1)

    # Load SRT files
    original_subs = list(srt.parse(read_srt_text(args.original_srt)))

    adjusted_subs = list(srt.parse(read_srt_text(args.adjusted_srt)))

    if len(original_subs) != len(adjusted_subs):
        print(f"Error: Segment count mismatch: {len(original_subs)} original vs {len(adjusted_subs)} adjusted")
        print("The original and adjusted SRT files must have the same number of segments.")
        sys.exit(1)

    with open(args.changed_json) as f:
        changed_data = json.load(f)
        if isinstance(changed_data, list) and len(changed_data) > 0:
            if isinstance(changed_data[0], dict):
                changed_indices = set(item["segment"] for item in changed_data)
            else:
                changed_indices = set(changed_data)
        else:
            changed_indices = set()

    # ── Validate SRT timestamps match the video ──────────────
    # Reject misaligned SRTs with a clear error instead of
    # silently clipping all segments and failing downstream.
    if original_subs:
        first_start = original_subs[0].start.total_seconds()
        video_dur = get_video_info(args.video_file)["duration"]
        if first_start > video_dur:
            print("Error: SRT timestamps are outside the video duration.", file=sys.stderr)
            print(
                f"       First SRT segment starts at {first_start:.1f}s but the video is only {video_dur:.1f}s long.",
                file=sys.stderr,
            )
            print(
                "       The SRT appears to be for a longer original video — please upload an SRT that matches this clip.",
                file=sys.stderr,
            )
            sys.exit(1)

    # Get video info
    video_info = get_video_info(args.video_file)
    print(f"Video duration: {video_info['duration']:.2f}s")
    print(f"Total segments: {len(original_subs)}")
    print(f"Changed segments: {len(changed_indices)}")

    # Calculate segment stretch factors
    segments = calculate_segments(original_subs, adjusted_subs, changed_indices)

    # Show changed segments with their stretch factors
    print("\nChanged segments:")
    for seg in segments:
        if seg["is_changed"]:
            print(
                f"  Segment {seg['index']}: "
                f"orig_dur={seg['orig_duration']:.3f}s, "
                f"adj_dur={seg['adj_duration']:.3f}s, "
                f"stretch={seg['stretch_factor']:.3f}x"
            )

    # Process video
    designed_total = process_video(args.video_file, segments, output_file)

    # Get the TTS audio duration so the video can be trimmed to end
    # exactly when the audio (and the last SRT cue) ends.  The designed
    # video timeline includes trailing content past the last subtitle,
    # which has no TTS audio.
    audio_wav = args.audio_wav or os.path.join(os.path.dirname(args.adjusted_srt), "output.wav")
    try:
        audio_info = get_video_info(audio_wav)
        audio_duration = audio_info["duration"]
    except (subprocess.SubprocessError, ValueError, KeyError, OSError):
        audio_duration = None

    # ── Correct accumulated frame-boundary drift ──────────────
    # Each ffmpeg -ss/-to segment rounds up to the nearest frame
    # boundary (~16-25 ms).  Over 100+ segments this adds up to
    # a 1-3 s video-vs-audio mismatch.  Apply a one-shot setpts
    # correction so the actual duration matches the *designed*
    # timeline (subtitle segments placed at adjusted SRT times).
    # Note: the designed total includes trailing video content past
    # the last subtitle, which the mux step below trims to the audio
    # length — so the correction ratio must use designed_total, not
    # the adjusted audio end (that would compress the whole speech
    # timeline and desync subtitles).
    corrected = output_file.replace("_modified.mp4", "_corrected.mp4")
    actual_dur = get_video_info(output_file)["duration"]
    if abs(actual_dur - designed_total) > 0.1:
        ratio = designed_total / actual_dur
        trim_note = f", trimmed to audio {audio_duration:.2f}s" if audio_duration else ""
        print(f"Correcting video duration: {actual_dur:.2f}s → {designed_total:.2f}s (ratio {ratio:.4f}{trim_note})")
        correct_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "quiet",
            "-i",
            output_file,
            "-filter:v",
            f"setpts={ratio}*PTS",
            "-c:v",
            "libx264",
            "-crf",
            "23",
            "-preset",
            "fast",
            "-an",
        ]
        # Trim the trailing content (which has no TTS audio) in the
        # same re-encode pass — -t is frame-accurate here, unlike the
        # packet-granular trim in the copy mux below.
        if audio_duration:
            correct_cmd.extend(["-t", str(audio_duration)])
        correct_cmd.append(corrected)
        _run_ffmpeg(correct_cmd)
        output_file = corrected
    else:
        print(f"Video timing accurate ({actual_dur:.2f}s vs designed {designed_total:.2f}s)")

    # Final step: add audio and SRT subtitles to the modified video
    final_output = output_file.replace("_corrected.mp4", "_final.mp4").replace("_modified.mp4", "_final.mp4")
    temp_output = output_file.replace("_corrected.mp4", "_temp.mp4").replace("_modified.mp4", "_temp.mp4")

    try:
        if args.blur:
            print(f"Applying region blur to hide Chinese text ({video_info['width']}x{video_info['height']})...")
            band = _detect_caption_band(args.video_file)
            if band:
                print(f"Caption band detected: y={band[0]}-{band[1]}px — blurring that band")
            else:
                print("Caption band detection failed — using fallback blur rectangle")
            # The blur filter graph (split/crop/gblur/overlay) is
            # software-only and doesn't play well with ffmpeg's
            # auto-inserted VAAPI scaler when hwupload is in the graph.
            # Run the blur pass entirely on CPU then encode with
            # software x264 — simpler and reliable.
            blur_cmd = [
                "ffmpeg",
                "-y",
                "-hwaccel",
                "none",
                "-i",
                output_file,
                "-i",
                audio_wav,
                "-vf",
                _caption_blur_filter(video_info["width"], video_info["height"], band),
                "-c:v",
                "libx264",
                "-crf",
                "23",
                "-preset",
                "fast",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
            if audio_duration:
                blur_cmd.extend(["-t", str(audio_duration)])
            else:
                blur_cmd.append("-shortest")
            blur_cmd.append(temp_output)
            _run_ffmpeg(blur_cmd)
        else:
            mux_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                output_file,
                "-i",
                audio_wav,
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-map",
                "0:v",
                "-map",
                "1:a",
            ]
            # Trim the video to the audio length: the designed video
            # timeline includes trailing content past the last subtitle,
            # which has no TTS audio — cut it off so the final video
            # ends exactly when the audio (and the last SRT cue) ends.
            if audio_duration:
                mux_cmd.extend(["-t", str(audio_duration)])
            else:
                mux_cmd.append("-shortest")
            mux_cmd.append(temp_output)
            _run_ffmpeg(mux_cmd)

        _run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-i",
                temp_output,
                "-i",
                args.adjusted_srt,
                "-c",
                "copy",
                "-c:s",
                "mov_text",
                "-metadata:s:s:0",
                "language=eng",
                final_output,
            ],
        )
    finally:
        if os.path.exists(temp_output):
            os.remove(temp_output)

    print(f"Final video with audio and subtitles saved to: {final_output}")


if __name__ == "__main__":
    main()
