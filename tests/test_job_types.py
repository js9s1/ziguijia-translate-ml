"""Tests that every job handler is registered and labelled."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from job_types import _HANDLER_MODULES, _JOB_TYPE_LABELS, _get_run_func

SERVER_DIR = Path(__file__).resolve().parent.parent / "chatterbox-server"

JOB_MODULES = (
    "audio_job",
    "tts_job",
    "video_ocr_job",
    "video_custom_job",
    "video_ning_job",
)


def _run_functions(module_name: str) -> set[str]:
    source = (SERVER_DIR / f"{module_name}.py").read_text()
    tree = ast.parse(source)
    return {node.name for node in tree.body if isinstance(node, ast.FunctionDef) and node.name.startswith("_run_")}


@pytest.mark.parametrize("module_name", JOB_MODULES)
def test_every_handler_is_registered_and_labelled(module_name: str):
    handlers = _run_functions(module_name)

    assert handlers, f"no _run_* handlers found in {module_name}.py"
    for name in handlers:
        assert name in _HANDLER_MODULES, f"{module_name}.{name} is missing from _HANDLER_MODULES"
        assert _HANDLER_MODULES[name] == (module_name, name)
        assert name in _JOB_TYPE_LABELS, f"{module_name}.{name} is missing from _JOB_TYPE_LABELS"


def test_registry_entries_point_to_real_functions():
    all_handlers = {(module, name) for module in JOB_MODULES for name in _run_functions(module)}

    for name, (module_name, attr_name) in _HANDLER_MODULES.items():
        assert (module_name, attr_name) in all_handlers, f"{name} points to missing {module_name}.{attr_name}"


@pytest.mark.parametrize(
    "handler",
    [
        "_run_video_ning_whisper_translate_only_job",
        "_run_video_ning_extract_srt_job",
        "_run_video_whisper_translate_only_job",
        "_run_video_extract_srt_job",
    ],
)
def test_new_handlers_resolve(handler: str):
    assert callable(_get_run_func(handler))
