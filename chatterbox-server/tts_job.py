"""TTS job — text-to-wave, runs gen_audio.py subprocess on Python 3.11."""

import json
import os
import subprocess
import uuid

from config import (
    AUDIO_PROMPT_PATH,
    AUDIO_TRACKS_DIR,
    CHATTERBOX_CFG_WEIGHT,
    CHATTERBOX_EXAGGERATION,
    CHATTERBOX_TEMPERATURE,
    GEN_AUDIO_PYTHON,
    PROJECT_ROOT,
)
from job_params import get_output_params
from jobqueue import get_job_queue
from log_utils import job_log
from middleware import get_audio_params, validate_text_matches_target_language


def _run_tts_job(job_data: dict):
    text = job_data["text"]
    output_dir = job_data["output_dir"]
    filename = get_output_params(job_data).get("filename", "output.wav")
    ap = get_audio_params(job_data)
    access_code = job_data["access_code"]
    os.makedirs(output_dir, exist_ok=True)

    gen_audio_script = os.path.join(PROJECT_ROOT, "gen_audio", "gen_audio.py")
    assets_dir = os.path.join(PROJECT_ROOT, "..", "assets")

    job_log(access_code, output_dir, "--- gen_audio (TTS) ---")
    cmd = [
        GEN_AUDIO_PYTHON, "-u", gen_audio_script,
        "--text", text,
        "--audio_prompt", AUDIO_PROMPT_PATH,
        "--temperature", str(ap["temperature"]),
        "--output_dir", output_dir,
        "--assets_dir", assets_dir,
        "--target_language", ap["target_language"],
        "--cfg_weight", str(ap["cfg_weight"]),
        "--exaggeration", str(ap["exaggeration"]),
        "--output_wav", filename,
    ]
    if ap.get("audio_params"):
        cmd.extend(["--audio_params", json.dumps(ap["audio_params"], ensure_ascii=False)])

    log_path = os.path.join(output_dir, "job.log")
    with open(log_path, "a") as proc_log:
        proc_log.write(f"+ {' '.join(cmd)}\n")
        proc_log.flush()

    result = subprocess.run(cmd, stdout=open(log_path, "a"), stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"gen_audio exited with code {result.returncode}")

    job_log(access_code, output_dir, f"gen_audio subprocess completed")


def process_tts(
    text: str,
    filename: str,
    user_id: int = None,
    temperature: float = CHATTERBOX_TEMPERATURE,
    target_language: str = "en",
    cfg_weight: float = CHATTERBOX_CFG_WEIGHT,
    exaggeration: float = CHATTERBOX_EXAGGERATION,
    audio_params: dict | None = None,
) -> dict:
    validate_text_matches_target_language(text, target_language)

    access_code = str(uuid.uuid4())[:8].upper()
    output_dir = os.path.join(AUDIO_TRACKS_DIR, access_code)
    os.makedirs(output_dir, exist_ok=True)

    job_data = {
        "access_code": access_code,
        "text": text,
        "output_dir": output_dir,
        "filename": filename,
        "temperature": temperature,
        "target_language": target_language,
        "cfg_weight": cfg_weight,
        "exaggeration": exaggeration,
        "audio_params": audio_params,
    }

    job_access_code = get_job_queue().add_job(job_data, _run_tts_job, user_id)
    return {"access_code": job_access_code, "message": "Job queued successfully"}
