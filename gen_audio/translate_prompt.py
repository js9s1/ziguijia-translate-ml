#!/usr/bin/env python3
"""Regenerate target-language transcripts for the VoxCPM reference prompt.

VoxCPM always clones from ``assets/ning_prompt.wav``.  Hi-fi cloning also
needs the clip's transcript in the *target* language, stored as
``ning_prompt.<language>.txt`` next to the WAV.  This script translates the
source transcript (``ning_prompt.txt``) with the warm translate daemon
(HY-MT).  ``--source-lang`` names the language actually spoken in the clip;
that language reuses the source text verbatim, every other language is
translated.

Usage:
    python3 gen_audio/translate_prompt.py
    python3 gen_audio/translate_prompt.py --only en,ja,zh --force
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "chatterbox-server"))

from config import TRANSLATE_DAEMON_SOCK, VOXCPM_PROMPT_WAV  # noqa: E402
from language_utils import LANG_MAP  # noqa: E402


def _translate_text(text: str, target_language: str) -> str:
    """Translate one line through the translate daemon's SRT endpoint."""
    with tempfile.TemporaryDirectory(prefix="voxcpm_prompt_") as tmp:
        in_path = os.path.join(tmp, "in.srt")
        out_path = os.path.join(tmp, "out.srt")
        with open(in_path, "w", encoding="utf-8") as f:
            f.write(f"1\n00:00:00,000 --> 00:00:05,000\n{text}\n")

        req = {
            "cmd": "translate",
            "input_path": in_path,
            "output_path": out_path,
            "language": target_language,
            "intro": None,
            "outro": None,
        }
        for _ in range(120):
            if not os.path.exists(TRANSLATE_DAEMON_SOCK):
                raise RuntimeError(
                    f"translate daemon socket not found: {TRANSLATE_DAEMON_SOCK}; "
                    "start it with translate/start_translate_daemon.sh"
                )
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(900)
            try:
                sock.connect(TRANSLATE_DAEMON_SOCK)
                sock.sendall((json.dumps(req) + "\n").encode())
                buf = b""
                while b"\n" not in buf:
                    chunk = sock.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
            finally:
                sock.close()

            if not buf:
                raise RuntimeError("translate daemon closed the connection")
            resp = json.loads(buf.split(b"\n", 1)[0].decode())
            if resp.get("code") == "busy":
                time.sleep(float(resp.get("retry_after", 5)))
                continue
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error"))
            with open(out_path, encoding="utf-8") as f:
                body = f.read().strip()
            lines = [line for line in body.splitlines() if line.strip()]
            return "\n".join(lines[2:]).strip()
        raise RuntimeError("translate daemon stayed busy")

    raise AssertionError("unreachable")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated language codes (default: every /api/languages code)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing ning_prompt.<lang>.txt files",
    )
    parser.add_argument(
        "--source-lang",
        default="yue",
        help="language code spoken in ning_prompt.wav (default: yue)",
    )
    args = parser.parse_args()

    stem = os.path.splitext(VOXCPM_PROMPT_WAV)[0]
    source_path = f"{stem}.txt"
    if not os.path.exists(source_path):
        print(f"ERROR: source transcript not found: {source_path}", file=sys.stderr)
        return 1
    with open(source_path, encoding="utf-8") as f:
        source_text = f.read().strip()
    if not source_text:
        print(f"ERROR: source transcript is empty: {source_path}", file=sys.stderr)
        return 1

    only = {code.strip() for code in args.only.split(",") if code.strip()}
    for code, name in LANG_MAP.items():
        if only and code not in only:
            continue
        out_path = f"{stem}.{code}.txt"
        if os.path.exists(out_path) and not args.force:
            print(f"{code:5s} {name:18s} skip (exists)")
            continue
        text = source_text if code == args.source_lang else _translate_text(source_text, name)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"{code:5s} {name:18s} {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
