"""The Chatterbox defaults must come from one source (config.py)."""

import inspect

import audio_job
import pipeline
import tts_job
import video_custom_job
import video_ning_job
from config import (
    CHATTERBOX_CFG_WEIGHT,
    CHATTERBOX_EXAGGERATION,
    CHATTERBOX_TEMPERATURE,
)
from job_params import get_audio_param_schema
from middleware import _DEFAULT_PARAMS


def test_schema_uses_config_defaults():
    schema = get_audio_param_schema("tts", "en")
    fields = {field["key"]: field for field in schema["fields"]}
    assert fields["temperature"]["default"] == CHATTERBOX_TEMPERATURE
    assert fields["cfg_weight"]["default"] == CHATTERBOX_CFG_WEIGHT
    assert fields["exaggeration"]["default"] == CHATTERBOX_EXAGGERATION


def test_middleware_uses_config_defaults():
    assert _DEFAULT_PARAMS["temperature"] == CHATTERBOX_TEMPERATURE
    assert _DEFAULT_PARAMS["cfg_weight"] == CHATTERBOX_CFG_WEIGHT
    assert _DEFAULT_PARAMS["exaggeration"] == CHATTERBOX_EXAGGERATION


def _default(signature, name):
    return signature.parameters[name].default


def test_job_signatures_use_config_defaults():
    for func in (
        tts_job.process_tts,
        audio_job.process_audio_file,
        pipeline.run_gen_audio_step,
        pipeline.run_audio_ckpt,
        video_custom_job.process_video_custom,
        video_custom_job.process_video_auto,
        video_custom_job.process_video_ocr,
        video_ning_job.process_video_ning,
        video_ning_job.process_video_ning_ocr,
        video_ning_job.process_video_ning_auto,
    ):
        signature = inspect.signature(func)
        temperature = _default(signature, "temperature") if "temperature" in signature.parameters else None
        if temperature is not inspect.Parameter.empty and temperature is not None:
            assert temperature == CHATTERBOX_TEMPERATURE
        assert _default(signature, "cfg_weight") == CHATTERBOX_CFG_WEIGHT
        assert _default(signature, "exaggeration") == CHATTERBOX_EXAGGERATION
