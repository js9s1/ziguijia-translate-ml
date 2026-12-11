"""Handlers must not read flat job keys that are not jobs-table columns.

The worker rebuilds job_data from flat DB columns and puts the canonical
envelope under job_data["params"].  A handler that reads a flat key which
only exists in the envelope silently gets None (the extract_engine bug).
"""

import ast
from pathlib import Path

from db_schema import JOB_COLUMNS

SERVER_DIR = Path(__file__).resolve().parent.parent / "chatterbox-server"
HANDLER_MODULES = (
    "audio_job.py",
    "tts_job.py",
    "video_custom_job.py",
    "video_ning_job.py",
    "video_ocr_job.py",
)


def _flat_reads(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in {"job_data", "job"}
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            yield node.args[0].value, node.lineno
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in {"job_data", "job"}
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            yield node.slice.value, node.lineno


def test_handlers_only_read_flat_columns():
    columns = set(JOB_COLUMNS)
    violations = []
    for name in HANDLER_MODULES:
        for key, lineno in _flat_reads(SERVER_DIR / name):
            if key not in columns:
                violations.append(f"{name}:{lineno} reads flat job_data[{key!r}]")

    assert not violations, (
        "Use get_audio_params/get_video_params/get_output_params for "
        "non-column job parameters:\n" + "\n".join(violations)
    )
