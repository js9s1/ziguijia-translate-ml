#!/usr/bin/env python3
"""Warm TTS daemon for gen_audio jobs.

Keeps the Chatterbox TTS model(s) resident on GPU and serves text-to-wav
requests over a Unix socket, so per-job gen_audio.py subprocesses no longer
pay model load cost.  Up to GEN_AUDIO_MAX_JOBS (default 2) requests run
concurrently, one per worker thread; each thread owns its own model
instance (Chatterbox keeps mutable per-call state, so instances cannot be
shared).  A thread lazily loads the model for the requested language and
swaps when the next request needs the other language.

Requests select an engine (``chatterbox``, ``chatterbox_id``, or ``voxcpm``);
the server defaults to Chatterbox and only offers VoxCPM2 where it is a valid
choice.  VoxCPM2 is a shared 2B model instead of a per-worker instance: it is
too large to duplicate, so one instance is kept for the whole daemon and its
generations are serialized with a lock.  Voice cloning always runs in hi-fi
("ultimate") mode: ``ning_prompt.wav`` is paired with its target-language
transcript so the model continues the speaker's delivery.

A global thermal gate pauses all workers while the GPU is above
GEN_AUDIO_TEMP_LIMIT and resumes them once it cools to
GEN_AUDIO_COOLDOWN_TARGET.

While idle (no jobs running), the daemon shuts down once the card
reaches GEN_AUDIO_IDLE_TEMPERATURE (default 76°C): an idle resident model
still keeps the box warm (ROCm's HSA exception-monitor thread busy-polls
once any GPU work has happened) and exiting the process is the only way
to stop it.  This only applies after a model has been loaded — a fresh
daemon holds no GPU state.  An idle grace (GEN_AUDIO_IDLE_GRACE_SECS,
default 100 s) shields the shutdown after the model is prewarmed
(ensure_model) and again after every job finishes, so back-to-back jobs
reuse the warm model instead of forcing a kill + reload; above
GEN_AUDIO_IDLE_CRITICAL_TEMP (default 98°C) the grace is ignored and
the daemon shuts down immediately.  Independently of temperature, an
idle timeout (GEN_AUDIO_IDLE_TIMEOUT_SECS, default 300 s) starts when a
job finishes — if the daemon is still idle when it expires it exits
anyway, so a cool-but-unused daemon does not hold the GPU forever (set
to 0 to disable).  Clients restart the daemon on demand (gen_audio.py
auto mode does this).

A hang watchdog (shared HangGuard in gpu_thermal.py — the same guard the
GPU translate daemon uses) covers a daemon that never responds at all:
when a tts/ensure_model job runs past GEN_AUDIO_HANG_TIMEOUT_SECS
(default 6 h) it is stuck (e.g. hung ROCm kernel) and the daemon shuts
itself down — SIGTERM first, then SIGKILL after
GEN_AUDIO_HANG_GRACE_SECS (default 90 s) if the stuck worker thread
prevents a clean interpreter exit.  Clients restart the daemon on
demand, so the next attempt gets a fresh process.

Runtime files: socket + pid live in $XDG_RUNTIME_DIR/gen_audio_daemon/
(tmpfs, 0700, auto-cleaned on reboot).

Protocol (newline-delimited JSON per request, connection-per-request):
  request  {"cmd": "ping"}
  response {"ok": true, "engine": "chatterbox",
            "engines": ["chatterbox", "chatterbox_id", "voxcpm"],
            "device": "..."}

  request  {"cmd": "ensure_model", "language": "en", "engine": "chatterbox"}
  response {"ok": true, "sr": 24000, "device": "cuda"}

  request  {"cmd": "tts", "text": "...", "language": "en",
            "engine": "chatterbox",
            "prompt_file": "/path/or/null", "temperature": 0.3,
            "cfg_weight": 0.25, "exaggeration": 0.3,
            "params": {"cfg_value": 2.0, "inference_timesteps": 10,
                       "seed": 42, "retry_badcase": true},
            "attempt": 0,
            "output_path": "/path/segment.wav"}
  response {"ok": true, "duration": 1.23, "sr": 24000}
    or     {"ok": false, "error": "..."}
    or     {"ok": false, "code": "busy", "retry_after": 5}
           (all worker slots busy — client should retry later;
            the request was NOT queued or run)

  request  {"cmd": "shutdown"}
  response {"ok": true}

SIGTERM or SIGINT stops the daemon cleanly after in-flight jobs finish.
"""
import functools
import gc
import json
import logging
import os
import signal
import socket
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if sys.stdout is not None:
    sys.stdout.reconfigure(line_buffering=True)
if sys.stderr is not None:
    sys.stderr.reconfigure(line_buffering=True)

# ── Quiet mode: only errors go to the daemon log ───────────
# MIOpen/HIP warnings are C++ stderr noise (default level 3 = warning);
# level 2 shows errors and fatal only.  Must be set before MIOpen loads.
os.environ.setdefault("MIOPEN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")
logging.getLogger("chatterbox").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
try:
    import tqdm as _tqdm

    _tqdm.tqdm = functools.partial(_tqdm.tqdm, disable=True)
except ImportError:
    pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "chatterbox-server"))

from config import (  # noqa: E402
    AUDIO_PROMPT_PATH,
    CHATTERBOX_CFG_WEIGHT,
    CHATTERBOX_EXAGGERATION,
    CHATTERBOX_T3_MODEL,
    CHATTERBOX_TEMPERATURE,
    GEN_AUDIO_DAEMON_PID,
    GEN_AUDIO_DAEMON_SOCK,
    VOXCPM_CFG_VALUE,
    VOXCPM_INFERENCE_TIMESTEPS,
    VOXCPM_MODEL,
    VOXCPM_OPTIMIZE,
    VOXCPM_PROMPT_WAV,
    VOXCPM_RETRY_BADCASE,
    VOXCPM_RETRY_RATIO,
    VOXCPM_RETRY_RATIO_NON_CJK,
    VOXCPM_SEED,
)
from job_params import resolve_audio_engine  # noqa: E402

from gpu_thermal import HangGuard, ThermalGate, log_system_temp  # noqa: E402

DAEMON_SOCK = Path(GEN_AUDIO_DAEMON_SOCK).resolve()
DAEMON_PID = Path(GEN_AUDIO_DAEMON_PID).resolve()

MAX_REQ_BYTES = 1 << 20  # 1 MB cap per request
MAX_JOBS = max(1, int(os.environ.get("GEN_AUDIO_MAX_JOBS", "2")))

# Thermal gate + idle release (global — all workers pause together).
# Shared logic lives in gpu_thermal.ThermalGate; see module docstring.
GATE = ThermalGate(
    temp_limit=float(os.environ.get("GEN_AUDIO_TEMP_LIMIT", "90")),
    cooldown_target=float(os.environ.get("GEN_AUDIO_COOLDOWN_TARGET", "70")),
    poll_secs=float(os.environ.get("GEN_AUDIO_POLL_SECS", "10")),
    idle_temperature=float(os.environ.get("GEN_AUDIO_IDLE_TEMPERATURE", "76")),
    idle_critical_temp=float(os.environ.get("GEN_AUDIO_IDLE_CRITICAL_TEMP", "98")),
    idle_grace_secs=float(os.environ.get("GEN_AUDIO_IDLE_GRACE_SECS", "100")),
    idle_timeout_secs=float(os.environ.get("GEN_AUDIO_IDLE_TIMEOUT_SECS", "300")),
)
_THERMAL_BLOCKED = GATE.blocked  # workers wait on this while the gate is closed

# Hang self-kill (shared HangGuard, see gpu_thermal — same guard the GPU
# translate daemon uses): a TTS/ensure_model job running longer than this
# is treated as stuck (e.g. hung ROCm kernel) and the daemon kills itself —
# SIGTERM first, then SIGKILL after the grace period if the stuck worker
# thread still prevents a clean interpreter exit.
HANG = HangGuard(
    hang_timeout_secs=float(os.environ.get("GEN_AUDIO_HANG_TIMEOUT_SECS", str(6 * 3600))),
    grace_secs=float(os.environ.get("GEN_AUDIO_HANG_GRACE_SECS", "90")),
    check_secs=float(os.environ.get("GEN_AUDIO_HANG_CHECK_SECS", "10")),
)

_QUIT = False
_ACTIVE = 0
_ACTIVE_LOCK = threading.Lock()
_LAST_FUTURES = []  # debugging: recently submitted tts futures
_MODEL_LOADED = threading.Event()  # set once any worker has loaded a model


def _request_quit():
    global _QUIT
    _QUIT = True

_WORKER_TL = threading.local()  # one TTS model per worker thread
TTS_POOL = None  # ThreadPoolExecutor, max_workers == MAX_JOBS
JOB_SLOTS = None  # BoundedSemaphore(MAX_JOBS) — admits one job per worker

# ── Generation / load coordination ─────────────────────────
# Loading a second model instance while another thread is running GPU
# inference has produced permanently NaN ("non-finite audio") instances
# on ROCm (job 06D55E25: one worker always failed).  Generations may run
# concurrently with each other, but a model load waits for all in-flight
# generations to finish and blocks new ones from starting.
_GEN_COND = threading.Condition()
_GENS_ACTIVE = 0
_LOAD_ACTIVE = False
_LOAD_MUTEX = threading.Lock()  # serialize loads against each other

# VoxCPM2 is a 2B model (~7.3 GiB).  Keep exactly one shared instance and
# serialize its generations: duplicating it per worker would exhaust RAM,
# and its generation path is not documented as thread-safe.
_VOXCPM_MODEL = None
_VOXCPM_GEN_LOCK = threading.Lock()


class _GenerationGuard:
    """Context manager marking a generation as in-flight (see above)."""

    def __enter__(self):
        global _GENS_ACTIVE
        with _GEN_COND:
            while _LOAD_ACTIVE:
                _GEN_COND.wait()
            _GENS_ACTIVE += 1

    def __exit__(self, *_exc):
        global _GENS_ACTIVE
        with _GEN_COND:
            _GENS_ACTIVE -= 1
            _GEN_COND.notify_all()


# ── Per-thread model management ─────────────────────────────


def _init_worker():
    _WORKER_TL.model = None
    _WORKER_TL.kind = None


def _get_device(m) -> str:
    try:
        return str(m.device)
    except AttributeError:
        pass
    try:
        return str(next(m.parameters()).device)
    except (StopIteration, AttributeError):
        pass
    for sub in ("t3", "s3gen", "model"):
        try:
            sm = getattr(m, sub)
            return str(next(sm.parameters()).device)
        except (StopIteration, AttributeError):
            pass
    return "cpu"


def _choose_device() -> str:
    import torch

    if not torch.cuda.is_available():
        print("[daemon] CUDA not available — using CPU")
        return "cpu"
    try:
        from gpu_manage import _GPU_MIN_FREE_MEM_GiB

        free, _ = torch.cuda.mem_get_info()
        free_gb = free / (1024**3)
        if free_gb < _GPU_MIN_FREE_MEM_GiB:
            print(
                f"[daemon] GPU free memory {free_gb:.1f} GiB — too low "
                f"(need {_GPU_MIN_FREE_MEM_GiB:.1f} GiB), using CPU"
            )
            return "cpu"
    except ImportError:
        pass
    return "cuda"


def _load_multilingual():
    import torch

    warnings.filterwarnings("ignore")
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    device = _choose_device()
    print(f"[daemon] loading multilingual TTS model to {device}...")
    model = ChatterboxMultilingualTTS.from_pretrained(
        device=device,
        t3_model=CHATTERBOX_T3_MODEL,
    )
    model.prepare_conditionals(AUDIO_PROMPT_PATH)
    print(
        f"[daemon] multilingual TTS model ready "
        f"({device}, t3={CHATTERBOX_T3_MODEL}, prompt={AUDIO_PROMPT_PATH})"
    )
    return model


def _load_indonesian():
    import torch

    warnings.filterwarnings("ignore")
    from chatterbox.tts import ChatterboxTTS
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    device = _choose_device()
    print(f"[daemon] loading Indonesian TTS model to {device}...")
    model = ChatterboxTTS.from_pretrained(device=device)
    checkpoint_path = hf_hub_download(
        repo_id="grandhigh/Chatterbox-TTS-Indonesian",
        filename="t3_cfg.safetensors",
    )
    t3_state = load_file(checkpoint_path, device="cpu")
    model.t3.load_state_dict(t3_state)
    torch.cuda.empty_cache()
    print(f"[daemon] Indonesian TTS model ready ({_get_device(model)})")
    return model


_VOXCPM_LANGUAGE_ALIASES = {
    "zh-hk": "yue",
    "zh-yue": "yue",
    "cantonese": "yue",
}


def _canonical_language(target_language: str | None) -> str:
    code = str(target_language or "en").strip().lower().replace("_", "-")
    return _VOXCPM_LANGUAGE_ALIASES.get(code, code)


def _voxcpm_retry_ratio(target_language: str | None) -> float:
    """Use the tight CJK ratio only where tokenization makes it meaningful."""
    if _canonical_language(target_language) in {"zh", "yue", "ja", "ko"}:
        return VOXCPM_RETRY_RATIO
    return VOXCPM_RETRY_RATIO_NON_CJK


def _sanitize_voxcpm_waveform(wav):
    """Remove DC offset and prevent hard clipping in a VoxCPM waveform."""
    import numpy as np
    import torch

    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    finite_frac = float(np.isfinite(x).mean()) if x.size else 0.0
    if finite_frac < 1.0:
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size:
        x = x - float(x.mean())
        peak = float(np.max(np.abs(x)))
    else:
        peak = 0.0
    if peak > 0.95:
        x = x * (0.95 / peak)
    if finite_frac < 1.0 or peak > 1.0:
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        print(f"[daemon] voxcpm waveform repaired: finite={finite_frac:.3f} raw_peak={peak:.3f} rms={rms:.3f}")
    return torch.from_numpy(x).unsqueeze(0)


def _voxcpm_quality(wav) -> tuple[bool, str]:
    """Reject collapsed/noisy VoxCPM outputs before they reach the client."""
    import numpy as np

    x = wav.detach().cpu().numpy().reshape(-1)
    if x.size == 0:
        return False, "empty"
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 1e-4:
        return False, "near-silent"
    peak = float(np.max(np.abs(x)))
    crest = peak / rms
    if crest < 2.5:
        # Collapsed/saturated output (the observed failure was a ±1 square
        # wave).  Normal speech has a crest factor well above 4.
        return False, f"collapsed/clipped (crest={crest:.2f})"

    # Speech has a sparse, harmonic spectrum; a collapsed/saturated output
    # becomes broadband (spectral flatness ~0.18 for the observed square wave).
    win = 1024
    if len(x) >= win:
        frames = np.lib.stride_tricks.sliding_window_view(x, win)[::512]
        if len(frames) > 512:
            picks = np.linspace(0, len(frames) - 1, 512).astype(int)
            frames = frames[picks]
        spectrum = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1)) ** 2 + 1e-20
        flatness = np.exp(np.mean(np.log(spectrum), axis=1)) / np.mean(spectrum, axis=1)
        flat_med = float(np.median(flatness))
        if flat_med > 0.1:
            return False, f"broadband/noise (flatness={flat_med:.3f})"
    return True, ""


def _voxcpm_transcript_path(target_language: str | None) -> str:
    """Return the target-language transcript next to the reference WAV."""
    code = _canonical_language(target_language)
    stem = os.path.splitext(VOXCPM_PROMPT_WAV)[0]
    path = f"{stem}.{code}.txt"
    if not os.path.exists(path):
        raise RuntimeError(f"missing VoxCPM prompt transcript for {code!r}: {path}; run gen_audio/translate_prompt.py")
    return path


class _VoxCPMBackend:
    """Small adapter exposing the same surface the daemon uses for TTS.

    ``VoxCPM.generate`` returns a 1-D NumPy waveform at 48 kHz; the daemon
    expects a ``[1, n]`` torch tensor and a ``.sr`` attribute.

    VoxCPM always uses hi-fi ("ultimate") cloning: ``ning_prompt.wav`` is the
    reference clip, and its target-language transcript is passed as the
    continuation prompt so VoxCPM reproduces the speaker's rhythm and tone
    rather than only their timbre.
    """

    def __init__(self, model, device: str):
        self.model = model
        self.device = device
        self.sr = int(model.tts_model.sample_rate)

    @staticmethod
    def _reference_clip() -> str:
        if not os.path.exists(VOXCPM_PROMPT_WAV):
            raise RuntimeError(f"VoxCPM reference clip not found: {VOXCPM_PROMPT_WAV}")
        return VOXCPM_PROMPT_WAV

    @staticmethod
    def _transcript_for(target_language: str | None) -> str:
        path = _voxcpm_transcript_path(target_language)
        with open(path, encoding="utf-8") as f:
            transcript = f.read().strip()
        if not transcript:
            raise RuntimeError(f"empty VoxCPM prompt transcript: {path}")
        return transcript

    def describe(self) -> str:
        clip = self._reference_clip()
        return f"hi-fi clone (clip + target-language transcript): {clip}"

    def generate(
        self,
        text: str,
        target_language: str | None,
        params: dict | None = None,
        attempt: int = 0,
    ):
        params = params or {}

        def _param(key, default, cast):
            value = params.get(key, default)
            try:
                if cast is bool and isinstance(value, str):
                    return value.strip().lower() in {"1", "true", "yes", "on"}
                return cast(value)
            except (TypeError, ValueError):
                return default

        cfg_value = _param("cfg_value", VOXCPM_CFG_VALUE, float)
        timesteps = _param("inference_timesteps", VOXCPM_INFERENCE_TIMESTEPS, int)
        seed = _param("seed", VOXCPM_SEED, int)
        # A fixed seed makes the client's silence retries reproduce the same
        # bad clip.  Jitter the retry seed so attempt 1/2 get a new sample.
        if seed >= 0 and attempt > 0:
            seed += attempt
        retry_badcase = _param("retry_badcase", VOXCPM_RETRY_BADCASE, bool)

        reference = self._reference_clip()
        prompt_text = self._transcript_for(target_language)

        # Per-segment duration guard (shared by every TTS engine).
        # VoxCPM2's own bad-case ratio is tuned for CJK tokenization and is
        # deliberately loose for Latin scripts, so English cues can still run
        # 4-6x long.  Retry with a fresh seed and lower CFG, then keep the
        # attempt closest to the expected length.
        attempts = 3 if retry_badcase else 1

        def _attempt(overrun_attempt: int):
            call_seed = None if seed < 0 else seed + overrun_attempt
            call_cfg = cfg_value if overrun_attempt == 0 else max(1.0, cfg_value - 0.25 * overrun_attempt)
            with _GenerationGuard(), _VOXCPM_GEN_LOCK:
                wav = self.model.generate(
                    text,
                    cfg_value=call_cfg,
                    inference_timesteps=timesteps,
                    # The shared duration guard does the retry loop; the
                    # library's ratio-based retry would otherwise nest inside it.
                    retry_badcase=False,
                    retry_badcase_ratio_threshold=_voxcpm_retry_ratio(target_language),
                    seed=call_seed,
                    prompt_wav_path=reference,
                    prompt_text=prompt_text,
                    reference_wav_path=reference,
                )
            return _sanitize_voxcpm_waveform(wav)

        return _generate_with_duration_guard(
            _attempt,
            self.sr,
            text,
            target_language,
            attempts=attempts,
            label="voxcpm",
            quality_check=_voxcpm_quality,
        )


def _load_voxcpm():
    warnings.filterwarnings("ignore")
    try:
        from voxcpm import VoxCPM
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "voxcpm is not installed for this Python interpreter; "
            "install it with: pip install --no-deps "
            "'voxcpm @ git+https://github.com/OpenBMB/VoxCPM.git@"
            "300e4260b509066151d623dc9c0aa922cf82232b'"
        ) from exc

    device = _choose_device()
    print(f"[daemon] loading VoxCPM2 model to {device}...")
    model = VoxCPM.from_pretrained(
        VOXCPM_MODEL,
        load_denoiser=False,
        optimize=VOXCPM_OPTIMIZE,
        device=device,
    )
    backend = _VoxCPMBackend(model, device)
    print(f"[daemon] VoxCPM2 model ready ({device}, sr={backend.sr})")
    print(f"[daemon] VoxCPM2 voice: {backend.describe()}")
    return backend


def _ensure_thread_model(engine: str, force: bool = False):
    """Load (or keep) the model for *engine* on this worker thread.

    Loads are coordinated against in-flight generations: ``_LOAD_ACTIVE``
    blocks new generations, the loader waits for active ones to finish,
    and ``_LOAD_MUTEX`` serializes loads against each other.
    """
    global _LOAD_ACTIVE, _VOXCPM_MODEL
    kind = getattr(_WORKER_TL, "kind", None)
    model = getattr(_WORKER_TL, "model", None)
    if engine == "voxcpm":
        if not force and kind == "voxcpm" and _VOXCPM_MODEL is not None:
            return _VOXCPM_MODEL
    elif not force and kind == engine and model is not None:
        return model

    with _GEN_COND:
        _LOAD_ACTIVE = True
        _GEN_COND.notify_all()
    try:
        while True:
            with _GEN_COND:
                if _GENS_ACTIVE == 0:
                    break
                _GEN_COND.wait()

        with _LOAD_MUTEX:
            import torch

            if engine == "voxcpm":
                # Free this worker's Chatterbox model; the shared 2B model
                # plus per-worker Chatterbox instances would exhaust RAM.
                if model is not None:
                    del model
                    _WORKER_TL.model = None
                    _WORKER_TL.kind = None
                    gc.collect()
                    torch.cuda.empty_cache()
                if force or _VOXCPM_MODEL is None:
                    _VOXCPM_MODEL = _load_voxcpm()
                _WORKER_TL.kind = "voxcpm"
                _WORKER_TL.model = None
                _MODEL_LOADED.set()
                return _VOXCPM_MODEL

            if model is not None:
                del model
                _WORKER_TL.model = None
                _WORKER_TL.kind = None
                gc.collect()
                torch.cuda.empty_cache()

            _WORKER_TL.model = _load_indonesian() if engine == "chatterbox_id" else _load_multilingual()
            _WORKER_TL.kind = engine
            _MODEL_LOADED.set()
            return _WORKER_TL.model
    finally:
        with _GEN_COND:
            _LOAD_ACTIVE = False
            _GEN_COND.notify_all()


def _engine_for_request(req: dict) -> str:
    """Resolve the engine for a daemon request (client choice or language default)."""
    params = req.get("params") or {}
    return resolve_audio_engine(
        req.get("language", "en"),
        req.get("engine") or params.get("engine"),
    )


# ── Generation helpers ──────────────────────────────────────


def _generate_indonesian(model, text, prompt_file, temperature):
    kwargs = {}
    audio_prompt = prompt_file if prompt_file else AUDIO_PROMPT_PATH
    if audio_prompt and os.path.exists(audio_prompt):
        kwargs["audio_prompt_path"] = audio_prompt
    try:
        with _GenerationGuard():
            return model.generate(text, temperature=temperature, **kwargs)
    except TypeError:
        with _GenerationGuard():
            return model.generate(text, **kwargs)


def _generate_with_retry(model, engine, text, target_language, temperature, cfg_weight, exaggeration, attempts=3):
    for attempt in range(attempts):
        try:
            with _GenerationGuard():
                return model.generate(
                    text,
                    language_id=target_language,
                    temperature=temperature + attempt * 0.02,
                    cfg_weight=cfg_weight,
                    exaggeration=exaggeration,
                )
        except Exception as e:
            if "not finite" not in str(e):
                raise
            print(
                f"[daemon] non-finite audio (attempt {attempt + 1}/{attempts}) — "
                f"reloading this worker's model and retrying"
            )
            model = _ensure_thread_model(engine, force=True)
    raise RuntimeError(f"model produced non-finite audio {attempts} times")


# ── Overrun protection ───────────────────────────────────────
# The T3 model sometimes fails to emit the stop token on short text —
# especially with low cfg_weight — and keeps "talking" past the text
# (up to the 1000-token cap, ~60 s of audio).  Retrying with stronger
# CFG anchoring and a small temperature bump usually lands the EOS.
_SPEECH_RATE = {
    "en": 13.0, "de": 12.0, "fr": 12.0, "es": 12.0, "pt": 12.0, "it": 12.0,
    "id": 12.0, "ru": 12.0, "nl": 12.0, "tr": 12.0, "uk": 12.0, "vi": 11.0,
    "zh": 5.0, "yue": 5.0, "ja": 6.0, "ko": 7.0,
}


def _expected_duration(text: str, lang: str) -> float:
    """Rough expected speaking time for *text* in *lang* (chars/sec + 1 s padding)."""
    rate = _SPEECH_RATE.get(_canonical_language(lang), 10.0)
    return len(text) / rate + 1.0


def _is_overrun(duration: float, expected: float) -> bool:
    return duration > max(4.0, expected * 2.2)


def _generate_with_duration_guard(
    generate_attempt,
    sr: int,
    text: str,
    lang: str,
    *,
    attempts: int = 3,
    label: str = "tts",
    retry_hint: str = "retrying",
    quality_check=None,
):
    """Run *generate_attempt* with a shared per-segment duration/quality guard.

    ``generate_attempt(attempt_index)`` returns a ``[1, samples]`` tensor.
    If an attempt runs far longer than *text* implies, retry via the
    backend-specific callback; if *quality_check* rejects the waveform, retry
    with the backend's next seed/CFG.  Every engine (Chatterbox, Indonesian,
    VoxCPM2) uses the same speech-rate model.
    """
    expected = _expected_duration(text, lang)
    candidates = []
    for attempt in range(attempts):
        wav = generate_attempt(attempt)
        duration = float(wav.shape[1] / sr)
        valid, reason = quality_check(wav) if quality_check else (True, "")
        candidates.append((not valid, abs(duration - expected), wav, duration, reason))
        if valid and not _is_overrun(duration, expected):
            return wav
        if attempt < attempts - 1:
            problem = f"rejected ({reason})" if not valid else f"overrun {duration:.1f}s"
            print(f"[daemon] {label} {problem} for {text[:40]!r} (expected ~{expected:.1f}s) — {retry_hint}")

    good = [candidate for candidate in candidates if not candidate[0]]
    if quality_check and not good:
        reasons = "; ".join(candidate[4] for candidate in candidates)
        raise RuntimeError(f"{label} produced no valid audio after {attempts} attempts: {reasons}")

    pool = good or candidates
    pool.sort(key=lambda item: (item[0], item[1]))
    best = pool[0]
    durations = [f"{candidate[3]:.1f}s" for candidate in candidates]
    print(
        f"[daemon] {label} guard: all attempts problematic "
        f"({durations} for {text[:40]!r}, expected ~{expected:.1f}s) — using best"
    )
    return best[2]


def _generate_anchored(model, engine, text, lang, temperature, cfg_weight, exaggeration):
    """Generate with Chatterbox overrun protection.

    If an attempt runs far longer than the text implies, retry with
    stronger CFG anchoring (0.6, then 0.8) and +0.05 °C temperature per
    attempt, then return the attempt closest to the expected duration.
    """

    def _attempt(attempt: int):
        return _generate_with_retry(
            model,
            engine,
            text,
            lang,
            temperature + attempt * 0.05,
            cfg_weight if attempt == 0 else max(cfg_weight, 0.5 + attempt * 0.15),
            exaggeration,
        )

    return _generate_with_duration_guard(
        _attempt,
        model.sr,
        text,
        lang,
        attempts=3,
        label="tts",
        retry_hint="retrying with stronger CFG",
    )


# ── Thermal gate ────────────────────────────────────────────


def _thermal_monitor():
    global _QUIT
    while not _QUIT:
        if GATE.poll(lambda: _ACTIVE, _MODEL_LOADED.is_set):
            _request_quit()
            return


def _hang_watchdog():
    """Hang self-kill for a daemon that never responds (shared HangGuard,
    see gpu_thermal — the same guard the GPU translate daemon uses).

    A worker stuck in a ROCm call never returns; when a job exceeds the
    hang timeout the guard requests a clean exit (SIGTERM) and force-kills
    after the grace period if the stuck worker thread prevents interpreter
    shutdown.  Clients restart the daemon on demand."""
    HANG.watch(request_quit=_request_quit, is_quit=lambda: _QUIT)


# ── Socket protocol ─────────────────────────────────────────


def _read_request(conn):
    buf = b""
    conn.settimeout(60)
    while True:
        try:
            chunk = conn.recv(65536)
        except socket.timeout:
            print("[daemon] request read timed out (60s) — closing connection")
            try:
                conn.close()
            except OSError:
                pass
            return None
        except OSError:
            return None
        if not chunk:
            break
        buf += chunk
        if b"\n" in buf or len(buf) > MAX_REQ_BYTES:
            break
    if not buf:
        try:
            conn.close()
        except OSError:
            pass
        return None
    try:
        req = json.loads(buf.split(b"\n", 1)[0].decode())
        print(f"[daemon] request: {req.get('cmd')}")
        return req
    except (ValueError, UnicodeDecodeError):
        try:
            conn.close()
        except OSError:
            pass
        return {"cmd": "__bad__"}


def _send_response(conn, resp):
    try:
        conn.sendall((json.dumps(resp) + "\n").encode())
        print(f"[daemon] response sent: {str(resp)[:120]}")
    except OSError as e:
        print(f"[daemon] response send failed: {e}")
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _submit_ensure_model(conn, req):
    """Load the requested model on a worker thread (slot-protected)."""

    def run_job():
        global _ACTIVE
        with _ACTIVE_LOCK:
            _ACTIVE += 1
        HANG.arm()
        try:
            model = _ensure_thread_model(_engine_for_request(req))
            GATE.arm_grace()
            _send_response(conn, {"ok": True, "sr": int(model.sr), "device": _get_device(model)})
        except Exception as e:  # noqa: BLE001
            _send_response(conn, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        finally:
            with _ACTIVE_LOCK:
                _ACTIVE -= 1
            HANG.disarm()
            JOB_SLOTS.release()

    try:
        TTS_POOL.submit(run_job)
    except RuntimeError:  # executor shut down mid-request
        JOB_SLOTS.release()
        _send_response(conn, {"ok": False, "error": "daemon shutting down"})


def _submit_tts(conn, req):
    def run_job():
        global _ACTIVE
        HANG.arm()
        try:
            with _ACTIVE_LOCK:
                _ACTIVE += 1
            GATE.disarm_grace()  # a job is using the model — grace re-arms when it finishes
            GATE.disarm_idle_timeout()  # a job is here — idle countdown re-arms when it finishes
            print(f"[daemon] tts: run_job started (thread={threading.get_ident()})")
            text = str(req.get("text", ""))
            lang = str(req.get("language", "en"))
            engine = _engine_for_request(req)
            prompt_file = req.get("prompt_file") or None
            temperature = float(req.get("temperature", CHATTERBOX_TEMPERATURE))
            cfg_weight = float(req.get("cfg_weight", CHATTERBOX_CFG_WEIGHT))
            exaggeration = float(req.get("exaggeration", CHATTERBOX_EXAGGERATION))
            params = req.get("params") or {}
            attempt = int(req.get("attempt", 0))
            output_path = Path(str(req["output_path"])).resolve()

            # Thermal gate — pause while the GPU is over temp (monitor
            # thread sets/clears _THERMAL_BLOCKED; workers wait while set).
            while _THERMAL_BLOCKED.is_set():
                if _QUIT:
                    raise RuntimeError("daemon shutting down")
                time.sleep(5)

            model = _ensure_thread_model(engine)
            t0 = time.time()
            if engine == "voxcpm":
                wav = model.generate(text, lang, params, attempt=attempt)
            elif engine == "chatterbox_id":
                wav = _generate_with_duration_guard(
                    lambda idx: _generate_indonesian(
                        model, text, prompt_file, temperature + idx * 0.05
                    ),
                    int(model.sr),
                    text,
                    lang,
                    attempts=3,
                    label="tts",
                    retry_hint="retrying with higher temperature",
                )
            else:
                if prompt_file:
                    with _GenerationGuard():
                        model.prepare_conditionals(prompt_file)
                wav = _generate_anchored(
                    model, engine, text, lang, temperature, cfg_weight, exaggeration
                )

            sr = int(model.sr)
            import soundfile as sf

            sf.write(str(output_path), wav.squeeze(0).cpu().numpy(), sr)
            duration = float(wav.shape[1] / sr)
            print(f"[daemon] tts done ({lang}, {engine}, {time.time() - t0:.1f}s)")
            _send_response(conn, {"ok": True, "duration": duration, "sr": sr})
        except Exception as e:  # noqa: BLE001 - report any failure to the client
            _send_response(conn, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        finally:
            with _ACTIVE_LOCK:
                _ACTIVE -= 1
            HANG.disarm()
            GATE.arm_grace()  # idle again — back-to-back jobs may reuse this model before idle-hot shutdown
            GATE.arm_idle_timeout()  # idle again — exit after the idle countdown even while cool
            JOB_SLOTS.release()

    try:
        fut = TTS_POOL.submit(run_job)
        _LAST_FUTURES.append(fut)
        del _LAST_FUTURES[:-5]
        print(f"[daemon] tts: run_job submitted to TTS pool (future={id(fut)})")
    except Exception as e:  # executor shut down mid-request
        print(f"[daemon] tts: submit failed ({type(e).__name__}: {e})")
        try:
            JOB_SLOTS.release()
        except ValueError:
            pass
        _send_response(conn, {"ok": False, "error": "daemon shutting down"})


def _handle(conn, device_name):
    req = _read_request(conn)
    if req is None:
        return
    cmd = req.get("cmd")

    if cmd == "ping":
        _send_response(
            conn,
            {
                "ok": True,
                "engine": "chatterbox",
                "engines": ["chatterbox", "chatterbox_id", "voxcpm"],
                "device": device_name,
                "max_jobs": MAX_JOBS,
                "active": _ACTIVE,
            },
        )
        return

    if cmd == "debug":
        import concurrent.futures as _cf

        qsize = TTS_POOL._work_queue.qsize() if TTS_POOL else -1
        info = {
            "ok": True,
            "pool_id": id(TTS_POOL) if TTS_POOL else None,
            "work_queue_id": id(TTS_POOL._work_queue) if TTS_POOL else None,
            "work_queue_qsize": qsize,
            "max_workers": TTS_POOL._max_workers if TTS_POOL else None,
            "threads": [t.ident for t in (TTS_POOL._threads or []) if TTS_POOL] ,
            "pool_shutdown": TTS_POOL._shutdown if TTS_POOL else None,
        }
        if TTS_POOL:
            done = {"ran": False}

            def _probe():
                done["ran"] = True

            try:
                fut = TTS_POOL.submit(_probe)
                fut.result(timeout=5)
                info["probe_task"] = "ran"
            except Exception as e:
                info["probe_task"] = f"FAILED: {type(e).__name__}: {e}"
        finfo = []
        for f in _LAST_FUTURES[-5:]:
            try:
                exc = f.exception(timeout=0)
            except Exception as e:
                exc = f"{type(e).__name__}: {e}"
            finfo.append({"done": f.done(), "cancelled": f.cancelled(), "exception": str(exc)[:200]})
        info["last_futures"] = finfo
        _send_response(conn, info)
        return

    if cmd == "__bad__":
        _send_response(conn, {"ok": False, "error": "malformed request"})
        return

    if cmd == "shutdown":
        _send_response(conn, {"ok": True})
        global _QUIT
        _QUIT = True
        return

    if cmd == "ensure_model":
        if not JOB_SLOTS.acquire(blocking=False):
            _send_response(
                conn, {"ok": False, "code": "busy", "error": "daemon busy - retry later", "retry_after": 5}
            )
            return
        _submit_ensure_model(conn, req)
        return

    if cmd == "tts":
        if not JOB_SLOTS.acquire(blocking=False):
            print("[daemon] tts: busy — all worker slots occupied")
            _send_response(
                conn, {"ok": False, "code": "busy", "error": "daemon busy - retry later", "retry_after": 5}
            )
            return
        print("[daemon] tts: slot acquired, submitting to TTS pool")
        _submit_tts(conn, req)
        return

    _send_response(conn, {"ok": False, "error": f"unknown cmd: {cmd}"})


def _set_quit(_signum, _frame):
    _request_quit()


def main():
    global _QUIT, TTS_POOL, JOB_SLOTS

    if DAEMON_SOCK.exists():
        try:
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            probe.settimeout(0.5)
            probe.connect(str(DAEMON_SOCK))
            probe.sendall(b'{"cmd": "ping"}\n')
            probe.close()
            print(f"[daemon] already running ({DAEMON_SOCK}), exiting")
            return 0
        except OSError:
            pass
        finally:
            try:
                probe.close()
            except OSError:
                pass
        DAEMON_SOCK.unlink()

    import torch

    device_name = "cpu"
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0) or "cuda:0"

    JOB_SLOTS = threading.BoundedSemaphore(MAX_JOBS)
    TTS_POOL = ThreadPoolExecutor(
        max_workers=MAX_JOBS, initializer=_init_worker, thread_name_prefix="tts"
    )
    conn_pool = ThreadPoolExecutor(
        max_workers=min(64, MAX_JOBS * 8), thread_name_prefix="conn"
    )

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    DAEMON_SOCK.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    server.bind(str(DAEMON_SOCK))
    server.listen(4)
    server.settimeout(0.5)

    try:
        DAEMON_PID.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        DAEMON_PID.write_text(str(os.getpid()))
    except OSError as e:
        print(f"[daemon] cannot write {DAEMON_PID}: {e}")

    signal.signal(signal.SIGTERM, _set_quit)
    signal.signal(signal.SIGINT, _set_quit)

    threading.Thread(target=_thermal_monitor, daemon=True, name="thermal").start()
    threading.Thread(
        target=_hang_watchdog,
        daemon=True,
        name="hang-watchdog",
    ).start()

    print(
        f"[daemon] TTS daemon ready on {DAEMON_SOCK} "
        f"(device: {device_name}, max concurrent jobs: {MAX_JOBS}, "
        f"temp limit: {GATE.temp_limit:.0f}°C, idle temp: {GATE.idle_temperature:.0f}°C, "
        f"idle grace: {GATE.idle_grace_secs:.0f}s, critical: {GATE.idle_critical_temp:.0f}°C, "
        f"idle timeout: {GATE.idle_timeout_secs:.0f}s, "
        f"hang kill: {HANG.hang_timeout_secs / 3600:.1f}h + {HANG.grace_secs:.0f}s grace, "
        f"voxcpm engine: VoxCPM2 ({VOXCPM_MODEL}))"
    )
    log_system_temp("startup")

    while not _QUIT:
        try:
            conn, _ = server.accept()
        except socket.timeout:
            continue
        except OSError:
            if _QUIT:
                break
            continue
        try:
            conn_pool.submit(_handle, conn, device_name)
        except RuntimeError:
            try:
                conn.close()
            except OSError:
                pass

    conn_pool.shutdown(wait=True)
    TTS_POOL.shutdown(wait=True)
    server.close()
    try:
        DAEMON_SOCK.unlink()
    except OSError:
        pass
    try:
        DAEMON_PID.unlink()
    except OSError:
        pass
    log_system_temp("shutdown")
    print("[daemon] stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
