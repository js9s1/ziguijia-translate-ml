#!/usr/bin/env bash
#
# rapid_videocr_pipeline.sh — Full OCR pipeline for a video file.
#
# Extracts frames from the video, optionally crops them, renames to
# VideoSubFinder naming convention, runs rapid_videocr, then merges
# adjacent duplicate segments.
#
# Usage:
#   ./rapid_videocr_pipeline.sh -i input.mp4 [options]
#
# Options:
#   -i, --input FILE       Input video file (required)
#   -d, --dir DIR          Temp directory for frames (default: ./frames)
#   -f, --fps N            Frames per second (default: 3)
#   -o, --output FILE      Output SRT file (default: ./output.srt)
#   -p, --prefix STR       Output filename prefix for intermediate SRT (default: result)
#   -s, --save-dir DIR     Save raw OCR output to DIR (default: temp dir, auto-cleaned)
#   -c, --crop-pct N       Keep bottom N% of frame height, or "auto" to detect
#                          the caption band with the det model
#                          (default: auto; falls back to 15% / portrait 50%)
#   --keep-frames          Don't delete the frames directory after processing
#   -h, --help             Show this help
#
# Frames are upscaled 2x (lanczos) after cropping so thin strokes (目 vs 日)
# survive into the recognition model.
#
# Engine selection (via env var OCR_ENGINE):
#   openvino    — CPU via OpenVINO (default, ~13 fps on Strix Halo, stable)
#   torch       — GPU via ROCm/PyTorch (~9 fps, experimental, requires ROCm stack)
#   onnxruntime — CPU via ONNX Runtime (~3 fps, slowest)
#
# Examples:
#   ./rapid_videocr_pipeline.sh -i video.mp4                          # openvino (default)
#   OCR_ENGINE=torch    ./rapid_videocr_pipeline.sh -i video.mp4      # GPU / ROCm
#   OCR_ENGINE=onnxruntime ./rapid_videocr_pipeline.sh -i video.mp4   # ONNX Runtime CPU
#

set -euo pipefail

# ---- source ROCm env (bypass hipBLASLt, set gfx override) ----
ROCM_ENV="${HOME}/子归家/code_ml/rocm_env.sh"
[[ -f "$ROCM_ENV" ]] && source "$ROCM_ENV"

# ---- defaults ----
FPS=3
FRAMES_DIR="./frames"
OUTPUT_SRT="./output.srt"
PREFIX="result"
SAVE_DIR=""
KEEP_FRAMES=0
CROP_PCT=auto
RAPID_VIDEOCR_BIN="${RAPID_VIDEOCR_BIN:-${HOME}/.local/bin/rapid_videocr}"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAPTION_DETECT_SCRIPT="${CAPTION_DETECT_SCRIPT:-${SCRIPT_DIR}/detect_caption_band.py}"
# Shared warm ROCm OCR daemon client (pure stdlib; daemon lives in batch/)
DAEMON_CLIENT="${DAEMON_CLIENT:-${HOME}/子归家/code_ml/daemon_ocr_client.py}"
# OCR_MODE=subprocess disables the daemon and runs one subprocess per chunk.
OCR_MODE="${OCR_MODE:-daemon}"

# ---- OCR engine selection ----
# Switch the rapidocr config.yaml to the desired engine.
# Set OCR_ENGINE=torch or OCR_ENGINE=onnxruntime to experiment with other backends.
OCR_ENGINE="${OCR_ENGINE:-openvino}"
case "$OCR_ENGINE" in
    openvino|onnxruntime|torch)
        # Only rewrite if the engine actually differs from current config
        CURRENT_ENGINE=$("${PYTHON_BIN}" -c "
from rapidocr.main import root_dir
from pathlib import Path
import yaml
p = Path(root_dir) / 'config.yaml'
cfg = yaml.safe_load(p.read_text())
print(cfg['Det']['engine_type'])
" 2>/dev/null || echo "unknown")
        if [[ "$CURRENT_ENGINE" != "$OCR_ENGINE" ]]; then
            echo "Switching OCR engine: ${CURRENT_ENGINE} -> ${OCR_ENGINE}"
            RAPIDOCR_CFG="$("${PYTHON_BIN}" -c "
from rapidocr.main import root_dir
print(root_dir / 'config.yaml')
")"
            sed -i "s/engine_type: \"$CURRENT_ENGINE\"/engine_type: \"$OCR_ENGINE\"/g" "$RAPIDOCR_CFG"
        fi
        ;;
    *)
        echo "Warning: unknown OCR_ENGINE='$OCR_ENGINE', using openvino (default)"
        OCR_ENGINE=openvino
        ;;
esac
echo "OCR engine: $OCR_ENGINE"

# Always crop before OCR (removes watermark/logo/borders).
# Crop mode is decided after ffprobe below: auto-detect the caption band
# with the det model, falling back to a bottom percentage (15% landscape,
# 50% portrait). A numeric --crop-pct skips detection entirely.

# ---- parse args ----
while [[ $# -gt 0 ]]; do
    case "$1" in
        -i|--input)     INPUT_VIDEO="$2"; shift 2 ;;
        -d|--dir)       FRAMES_DIR="$2";  shift 2 ;;
        -f|--fps)       FPS="$2";         shift 2 ;;
        -o|--output)    OUTPUT_SRT="$2";  shift 2 ;;
        -p|--prefix)    PREFIX="$2";      shift 2 ;;
        -s|--save-dir)  SAVE_DIR="$2";    shift 2 ;;
        -c|--crop-pct)  CROP_PCT="$2";    shift 2 ;;
        --keep-frames)  KEEP_FRAMES=1;    shift   ;;
        -h|--help)      head -22 "$0";    exit 0   ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [[ -z "${INPUT_VIDEO:-}" ]]; then
    echo "Error: --input is required"
    exit 1
fi

if [[ ! -f "$INPUT_VIDEO" ]]; then
    echo "Error: input file not found: $INPUT_VIDEO"
    exit 1
fi

# ---- resolve absolute paths ----
INPUT_VIDEO="$(realpath "$INPUT_VIDEO")"
FRAMES_DIR="$(realpath -m "$FRAMES_DIR")"
OUTPUT_SRT="$(realpath -m "$OUTPUT_SRT")"

VIDEO_W="$(ffprobe -v error -select_streams v:0 -show_entries stream=width -of csv=p=0 "$INPUT_VIDEO" 2>/dev/null | head -1)"
VIDEO_H="$(ffprobe -v error -select_streams v:0 -show_entries stream=height -of csv=p=0 "$INPUT_VIDEO" 2>/dev/null | head -1)"
IS_PORTRAIT=0
if [[ "$VIDEO_W" =~ ^[0-9]+$ && "$VIDEO_H" =~ ^[0-9]+$ && "$VIDEO_H" -gt "$VIDEO_W" ]]; then
    IS_PORTRAIT=1
fi

# ---- resolve crop region ----
# auto: run the det model on sampled frames and crop to the found band.
# Falls back to a bottom percentage (15% landscape, 50% portrait).
CROP_FILTER=""
CROP_DESC=""
if [[ "$CROP_PCT" == "auto" ]]; then
    echo "[0/4] Detecting caption band (sampled frames, det-only)..."
    BAND="$("${PYTHON_BIN}" "${CAPTION_DETECT_SCRIPT}" "$INPUT_VIDEO" 2>/dev/null || true)"
    if [[ "$BAND" =~ ^[0-9]+,[0-9]+$ && "$VIDEO_H" =~ ^[0-9]+$ ]]; then
        BAND_Y0="${BAND%,*}"
        BAND_Y1="${BAND#*,}"
        if (( BAND_Y1 - BAND_Y0 >= 20 && BAND_Y1 <= VIDEO_H )); then
            CROP_FILTER="crop=iw:$((BAND_Y1 - BAND_Y0)):0:${BAND_Y0}"
            CROP_DESC="auto band ${BAND_Y0}-${BAND_Y1}px"
        fi
    fi
    if [[ -z "$CROP_FILTER" ]]; then
        CROP_PCT=$(( IS_PORTRAIT ? 50 : 15 ))
        CROP_DESC="fallback lower ${CROP_PCT}%"
        echo "  No caption band found — falling back to lower ${CROP_PCT}%"
    fi
fi
if [[ -z "$CROP_FILTER" ]]; then
    CROP_FILTER="crop=iw:ih*${CROP_PCT}/100:0:ih*(100-${CROP_PCT})/100"
    [[ -z "$CROP_DESC" ]] && CROP_DESC="lower ${CROP_PCT}%"
fi

echo "=== RapidVideOCR Pipeline ==="
echo "Input:      $INPUT_VIDEO"
echo "Frames:     $FPS fps -> $FRAMES_DIR"
echo "Output:     $OUTPUT_SRT"
if [[ -n "$SAVE_DIR" ]]; then
    echo "Raw save:  $SAVE_DIR"
fi
echo "Crop:      ${CROP_DESC} (2x lanczos upscale)"
echo ""

# ---- 1. Extract frames at given FPS (cropped, 2x upscale) ----
# 2x lanczos upscale preserves thin strokes (e.g. 目 vs 日) for the rec model.
# rapidocr's Global.max_side_len must be >= 2x frame width for this to survive
# (set to 8192 in the package config.yaml).
EXTRACT_FILTER="fps=${FPS},${CROP_FILTER},scale=iw*2:ih*2:flags=lanczos"
echo "[1/4] Extracting frames at ${FPS}fps (${CROP_DESC}, 2x upscale)..."
mkdir -p "$FRAMES_DIR"
rm -f "$FRAMES_DIR"/*.png
ffmpeg -y -i "$INPUT_VIDEO" -vf "${EXTRACT_FILTER}" -c:v png "$FRAMES_DIR/frame_%05d.png" 2>&1 | tail -1

# ---- 2. Rename frames to VSF naming convention ----
echo "[2/4] Renaming frames to VSF convention..."
FRAME_COUNT=$("${PYTHON_BIN}" -c "
import os
from pathlib import Path

d = Path('${FRAMES_DIR}')
frames = sorted(d.glob('frame_*.png'))
n = len(frames)
ms_per_frame = 1000.0 / ${FPS}
zeros = '0000000000000000000000000'

for i, p in enumerate(frames):
    start_ms = round(i * ms_per_frame)
    end_ms   = round((i + 1) * ms_per_frame)

    h, rem   = divmod(start_ms, 3600000)
    m, rem   = divmod(rem, 60000)
    s, mmm   = divmod(rem, 1000)

    h2, rem2 = divmod(end_ms, 3600000)
    m2, rem2 = divmod(rem2, 60000)
    s2, mmm2 = divmod(rem2, 1000)

    dst = f'{h}_{m:02d}_{s:02d}_{mmm:03d}__{h2}_{m2:02d}_{s2:02d}_{mmm2:03d}_{zeros}.png'
    os.rename(str(p), str(d / dst))

print(n)
")
echo "Renamed ${FRAME_COUNT} frames"

# ---- 3. Run rapid_videocr in chunks ----
echo "[3/4] Running rapid_videocr in chunks of 800 frames..."
if [[ -n "$SAVE_DIR" ]]; then
    RAW_OUTDIR="$(realpath -m "$SAVE_DIR")"
    mkdir -p "$RAW_OUTDIR"
else
    RAW_OUTDIR="$(mktemp -d -t rvoc_XXXXXX)"
fi

# Gather sorted frame list
FRAME_FILES=()
while IFS= read -r -d '' f; do
    FRAME_FILES+=("$f")
done < <(find "$FRAMES_DIR" -maxdepth 1 -name '*.png' -print0 | sort -z)

TOTAL_FRAMES=${#FRAME_FILES[@]}
CHUNK_SIZE=800
CHUNK_COUNT=$(( (TOTAL_FRAMES + CHUNK_SIZE - 1) / CHUNK_SIZE ))
echo "  Splitting ${TOTAL_FRAMES} frames into ${CHUNK_COUNT} chunks of ${CHUNK_SIZE}..."

ALL_SRTS=()
for ((chunk=0; chunk<CHUNK_COUNT; chunk++)); do
    start=$((chunk * CHUNK_SIZE))
    end=$((start + CHUNK_SIZE))
    (( end > TOTAL_FRAMES )) && end=$TOTAL_FRAMES

    CHUNK_DIR="${RAW_OUTDIR}/chunk_${chunk}"
    mkdir -p "$CHUNK_DIR"

    # Move frames for this chunk
    for ((i=start; i<end; i++)); do
        mv "${FRAME_FILES[$i]}" "$CHUNK_DIR/"
    done

    CHUNK_PREFIX="${PREFIX}_chunk${chunk}"
    echo "  Chunk $((chunk+1))/${CHUNK_COUNT}: ${CHUNK_PREFIX} (frames $((start+1))-${end})"
    if [[ "$OCR_MODE" == "subprocess" ]]; then
        "$RAPID_VIDEOCR_BIN" -i "$CHUNK_DIR" -s "$CHUNK_DIR" -f "$CHUNK_PREFIX" -o srt || true
    else
        "${PYTHON_BIN}" "${DAEMON_CLIENT}" ocr "$CHUNK_DIR" "$CHUNK_DIR" "$CHUNK_PREFIX" || true
    fi

    CHUNK_SRT="${CHUNK_DIR}/${CHUNK_PREFIX}.srt"
    [[ ! -f "$CHUNK_SRT" ]] && CHUNK_SRT="${CHUNK_DIR}/outputs/${CHUNK_PREFIX}.srt"
    if [[ -f "$CHUNK_SRT" ]]; then
        ALL_SRTS+=("$CHUNK_SRT")
    else
        echo "  Warning: no SRT output for chunk ${chunk}"
    fi
done

if [[ ${#ALL_SRTS[@]} -eq 0 ]]; then
    echo "Error: no SRT produced from any chunk"
    exit 1
fi

# Concatenate all chunk SRTs into one
RAW_SRT="${RAW_OUTDIR}/${PREFIX}.srt"
> "$RAW_SRT"
for srt in "${ALL_SRTS[@]}"; do
    cat "$srt" >> "$RAW_SRT"
    echo "" >> "$RAW_SRT"
done

echo "Raw SRT: $RAW_SRT (${#ALL_SRTS[@]} chunks, ${TOTAL_FRAMES} frames)"

# ---- 4. Merge adjacent duplicate / near-duplicate segments ----
echo "[4/4] Merging adjacent duplicate segments..."
"${PYTHON_BIN}" -c "
import re
from collections import Counter

with open('${RAW_SRT}') as f:
    raw = f.read()

entries = []
for block in raw.strip().split('\n\n'):
    lines = block.strip().split('\n')
    if len(lines) < 2:
        continue
    time_line = lines[1]
    text = '\n'.join(lines[2:]).strip()
    entries.append((time_line, text))

# Drop static lines (decorative titles, channel watermarks) and one-frame
# OCR hallucinations.  Real subtitles change every few frames; a line that
# persists across half the video is a static overlay, not dialogue.
line_counts = Counter()
for _, text in entries:
    for line in {ln.strip() for ln in text.split('\n') if ln.strip()}:
        line_counts[line] += 1

static_cutoff = max(2, int(len(entries) * 0.5))
static_lines = {line for line, count in line_counts.items() if count >= static_cutoff}
dynamic_lines = {line for line, count in line_counts.items() if count < static_cutoff}
if dynamic_lines:
    entries = [
        (time_line, '\n'.join(ln for ln in text.split('\n') if ln.strip() and ln.strip() not in static_lines))
        for time_line, text in entries
    ]
    entries = [(time_line, text) for time_line, text in entries if text]

# Drop one-frame OCR hallucinations, but never drop a one-off line that
# contains Chinese text: a short real cue is often recognized slightly
# differently in each frame (e.g. R 但是 + 但是), so every variant can
# appear exactly once.  Only non-Chinese fragments and counting-character
# noise (一, 一一一) are safe to remove this way.
def has_han(s):
    return re.search(r'[\u4e00-\u9fff]', s) is not None

def is_count_noise(s):
    s = re.sub(r'\s+', '', s)
    return bool(s) and set(s) <= set('零一二三四五六七八九十百千万两〇')

noise_lines = {
    line for line, count in line_counts.items()
    if count == 1 and (not has_han(line) or is_count_noise(line))
}
if len(entries) > 10:
    entries = [
        (time_line, '\n'.join(ln for ln in text.split('\n') if ln.strip() and ln.strip() not in noise_lines))
        for time_line, text in entries
    ]
    entries = [(time_line, text) for time_line, text in entries if text]

def clean_text(t):
    t = re.sub(r'^1[\n\s]*', '', t)
    if has_han(t):
        # Strip a stray Latin/digit prefix OCR glued to a Chinese line
        # (e.g. R 但是 -> 但是).
        t = re.sub(r'^[A-Za-z0-9\s]+', '', t)
    t = re.sub(r'^[\d\W]+', '', t)
    return t.strip()

def edit_distance(a, b):
    \"\"\"Levenshtein distance between two short strings.\"\"\"
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def is_similar(a, b):
    \"\"\"Check if two texts are the same cue with OCR jitter.

    Adjacent frames of one cue differ by at most one character, or by up
    to two substitutions when both strings have the same length.  A real
    subtitle change (e.g. 基督 -> 佛, 饿鬼道 -> 地狱道) changes the length
    and must stay a separate cue.
    \"\"\"
    if not a or not b:
        return False
    if a == b:
        return True
    # Normalize for comparison: keep only Chinese chars and common punct
    def norm(s):
        return re.sub(r'[^\u4e00-\u9fff\uff00-\uffef\u3000-\u303f]', '', s)
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return False
    dist = edit_distance(na, nb)
    if dist <= 1:
        return True
    return len(na) == len(nb) and dist <= 2

merged = []
for time_line, text in entries:
    cleaned = clean_text(text)
    if not cleaned:
        continue
    if merged and any(is_similar(cleaned, seen) for seen in merged[-1][2]):
        # Merge: extend end time, keep the most common OCR variant
        end_time = time_line.split(' --> ')[1]
        prev_start = merged[-1][0].split(' --> ')[0]
        counts = merged[-1][2]
        counts[cleaned] += 1
        best_text = counts.most_common(1)[0][0]
        merged[-1] = (prev_start + ' --> ' + end_time, best_text, counts)
    else:
        merged.append((time_line, cleaned, Counter({cleaned: 1})))

# In a mostly-Chinese video, cues made only of Latin letters are OCR noise
# from the background/watermarks (N, A, UNAR, ...).  They repeat often
# enough to survive the one-off filter, so drop them after merging
# (English videos keep them; a lone "OK" is kept as real speech).
def is_latin_noise(text):
    s = re.sub(r'[\s\W_]+', '', text)
    return bool(s) and s.isascii() and s.isalpha() and s.lower() != 'ok'

han_cues = sum(1 for _, text, _ in merged if has_han(text))
if merged and han_cues * 2 > len(merged):
    merged = [item for item in merged if not is_latin_noise(item[1])]

out_lines = []
for i, (time_line, text, _counts) in enumerate(merged, 1):
    out_lines.append(str(i))
    out_lines.append(time_line)
    out_lines.append(text)
    out_lines.append('')

with open('${OUTPUT_SRT}', 'w') as f:
    f.write('\n'.join(out_lines))

print(f'Before: {len(entries)} entries')
print(f'After:  {len(merged)} entries')
"

echo ""
echo "Done! Merged SRT saved to: ${OUTPUT_SRT}"

# ---- Restore frames if --keep-frames was requested ----
if [[ "$KEEP_FRAMES" -eq 1 ]]; then
    for ((chunk=0; chunk<CHUNK_COUNT; chunk++)); do
        CHUNK_DIR="${RAW_OUTDIR}/chunk_${chunk}"
        if [[ -d "$CHUNK_DIR" ]]; then
            mv "$CHUNK_DIR"/*.png "$FRAMES_DIR/" 2>/dev/null || true
        fi
    done
fi

# ---- Cleanup ----
if [[ "$KEEP_FRAMES" -eq 0 ]]; then
    echo "Cleaning up frames directory..."
    rm -rf "$FRAMES_DIR"
fi
# Clean up temp raw output dir (skip if user provided --save-dir)
if [[ -z "$SAVE_DIR" ]]; then
    rm -rf "${RAW_OUTDIR:-}"
fi
