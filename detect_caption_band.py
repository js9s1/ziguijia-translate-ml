#!/usr/bin/env python3
"""Detect the subtitle/caption band of a video using rapidocr's det model.

Samples N frames evenly across the video, runs text detection on each
(rec/cls disabled, openvino engine forced), and finds the horizontal band
where subtitle-like boxes concentrate. Prints "<y0>,<y1>" (band top/bottom
in source pixels) on success, nothing on failure.

Used by rapid_videocr_pipeline.sh when --crop-pct auto is in effect.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

MIN_BAND_HEIGHT = 20  # px — smaller than this, treat as no detection
MIN_BOX_W_RATIO = 0.04  # drop boxes narrower than 4% of frame width
MAX_BOX_H_RATIO = 0.30  # drop boxes taller than 30% of frame height


def get_duration(video: str) -> float:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", video,
        ],
        capture_output=True,
        text=True,
    )
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def extract_samples(video: str, duration: float, n: int, workdir: Path) -> list[Path]:
    fps = max(n / duration, 0.2) if duration > 0 else 1.0
    out = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", video,
            "-vf", f"fps={fps}",
            "-frames:v", str(n),
            str(workdir / "sample_%04d.png"),
        ],
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        return []
    return sorted(workdir.glob("sample_*.png"))


def collect_boxes(frames: list[Path], engine) -> list[tuple]:
    """Return [(y0, y1, area, frame_h, frame_w)] for subtitle-like boxes."""
    boxes = []
    for p in frames:
        try:
            img = np.array(Image.open(p).convert("RGB"))
        except OSError:
            continue
        h, w = img.shape[:2]
        try:
            res = engine(img, use_det=True, use_rec=False, use_cls=False)
        except Exception:
            continue
        if res.boxes is None:
            continue
        for box in res.boxes:
            x0, x1 = float(box[:, 0].min()), float(box[:, 0].max())
            y0, y1 = float(box[:, 1].min()), float(box[:, 1].max())
            bw, bh = x1 - x0, y1 - y0
            if bw < MIN_BOX_W_RATIO * w or bh > MAX_BOX_H_RATIO * h or bh < 8:
                continue
            boxes.append((y0, y1, bw * bh, h, w))
    return boxes


def find_band(boxes: list[tuple]) -> tuple[int, int] | None:
    """Find the dominant horizontal band (bottom-most significant run)."""
    if not boxes:
        return None

    frame_h = max(b[3] for b in boxes)
    bin_h = max(10, frame_h // 60)
    nbins = max(2, int(frame_h // bin_h) + 1)
    hist = np.zeros(nbins)
    for y0, y1, area, _h, _w in boxes:
        c = int((y0 + y1) / 2 / bin_h)
        hist[min(c, nbins - 1)] += area

    peak = float(hist.max())
    if peak <= 0:
        return None

    active = hist >= 0.15 * peak
    runs = []
    in_run = False
    for i in range(nbins):
        if active[i] and not in_run:
            start = i
            in_run = True
        elif not active[i] and in_run:
            runs.append((start, i, float(hist[start:i].sum())))
            in_run = False
    if in_run:
        runs.append((start, nbins, float(hist[start:nbins].sum())))

    if not runs:
        return None

    max_weight = max(r[2] for r in runs)
    # Prefer the bottom-most run; fall back to the strongest one.
    run = runs[-1] if runs[-1][2] >= 0.2 * max_weight else max(runs, key=lambda r: r[2])
    start, end, _w = run

    # Refine to actual box extents of boxes inside the run.
    in_band = [
        b for b in boxes
        if start * bin_h <= (b[0] + b[1]) / 2 < end * bin_h
    ]
    if not in_band:
        return None
    y0 = int(min(b[0] for b in in_band))
    y1 = int(max(b[1] for b in in_band))

    # Padding: 20% of band height each side, clamped to frame.
    pad = max(10, int((y1 - y0) * 0.2))
    y0 = max(0, y0 - pad)
    y1 = min(frame_h, y1 + pad)

    if y1 - y0 < MIN_BAND_HEIGHT:
        return None
    return y0, y1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="Input video file")
    parser.add_argument(
        "-n", "--samples", type=int, default=24,
        help="Number of frames to sample (default: 24)",
    )
    args = parser.parse_args()

    video = Path(args.video)
    if not video.is_file():
        sys.exit(1)

    from rapidocr import RapidOCR
    from rapidocr.utils.typings import EngineType

    # Force openvino det regardless of the configured OCR_ENGINE (the
    # pipeline may have sed-switched the shared config.yaml to torch,
    # which isn't importable under this python).
    engine = RapidOCR(params={"Det.engine_type": EngineType.OPENVINO})

    duration = get_duration(str(video))
    with tempfile.TemporaryDirectory(prefix="captdet_") as td:
        frames = extract_samples(str(video), duration, args.samples, Path(td))
        boxes = collect_boxes(frames, engine)

    band = find_band(boxes)
    if band is None:
        sys.exit(2)
    print(f"{band[0]},{band[1]}")


if __name__ == "__main__":
    sys.exit(main())
