"""Tests for VoxCPM engine dispatch and prompt-transcript resolution."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "gen_audio"))

import gen_audio_daemon as daemon  # noqa: E402


def _fake_speech(n, sr=48000):
    """A voiced, high-crest test waveform that passes the output guard."""
    import numpy as np

    t = np.arange(n, dtype=np.float32) / sr
    envelope = np.sin(np.pi * np.linspace(0, 1, n, dtype=np.float32)) ** 8
    return (
        0.5 * np.sin(2 * np.pi * 150 * t) + 0.25 * np.sin(2 * np.pi * 300 * t) + 0.125 * np.sin(2 * np.pi * 450 * t)
    ).astype(np.float32) * envelope.astype(np.float32)


class TestEngineDispatch:
    def test_engine_from_request_params(self):
        req = {"language": "en", "params": {"engine": "voxcpm"}}
        assert daemon._engine_for_request(req) == "voxcpm"

    def test_engine_from_top_level_request(self):
        req = {"language": "zh", "engine": "voxcpm"}
        assert daemon._engine_for_request(req) == "voxcpm"

    def test_language_default_for_voxcpm_only_languages(self):
        assert daemon._engine_for_request({"language": "yue"}) == "voxcpm"
        assert daemon._engine_for_request({"language": "vi"}) == "voxcpm"
        assert daemon._engine_for_request({"language": "th"}) == "voxcpm"

    def test_language_default_for_chatterbox_languages(self):
        assert daemon._engine_for_request({"language": "en"}) == "chatterbox"
        assert daemon._engine_for_request({"language": "id"}) == "chatterbox_id"

    def test_unsupported_engine_rejected(self):
        with pytest.raises(ValueError):
            daemon._engine_for_request({"language": "yue", "engine": "chatterbox"})


class TestRetryRatio:
    def test_cjk_uses_tight_ratio(self):
        assert daemon._voxcpm_retry_ratio("zh") == daemon.VOXCPM_RETRY_RATIO
        assert daemon._voxcpm_retry_ratio("yue") == daemon.VOXCPM_RETRY_RATIO
        assert daemon._voxcpm_retry_ratio("ja") == daemon.VOXCPM_RETRY_RATIO
        assert daemon._voxcpm_retry_ratio("ko") == daemon.VOXCPM_RETRY_RATIO

    def test_non_cjk_uses_library_ratio(self):
        assert daemon._voxcpm_retry_ratio("en") == daemon.VOXCPM_RETRY_RATIO_NON_CJK
        assert daemon._voxcpm_retry_ratio("de") == daemon.VOXCPM_RETRY_RATIO_NON_CJK
        assert daemon._voxcpm_retry_ratio("vi") == daemon.VOXCPM_RETRY_RATIO_NON_CJK


class TestPromptTranscript:
    def test_resolves_per_language_transcript(self, tmp_path, monkeypatch):
        wav = tmp_path / "ning_prompt.wav"
        wav.write_bytes(b"")
        transcript = tmp_path / "ning_prompt.en.txt"
        transcript.write_text("English prompt transcript", encoding="utf-8")
        monkeypatch.setattr(daemon, "VOXCPM_PROMPT_WAV", str(wav))

        assert daemon._voxcpm_transcript_path("en") == str(transcript)

    def test_cantonese_alias_uses_yue_transcript(self, tmp_path, monkeypatch):
        wav = tmp_path / "ning_prompt.wav"
        wav.write_bytes(b"")
        transcript = tmp_path / "ning_prompt.yue.txt"
        transcript.write_text("粵語提示文稿", encoding="utf-8")
        monkeypatch.setattr(daemon, "VOXCPM_PROMPT_WAV", str(wav))

        assert daemon._voxcpm_transcript_path("zh-HK") == str(transcript)

    def test_missing_transcript_is_a_clear_error(self, tmp_path, monkeypatch):
        wav = tmp_path / "ning_prompt.wav"
        wav.write_bytes(b"")
        monkeypatch.setattr(daemon, "VOXCPM_PROMPT_WAV", str(wav))

        with pytest.raises(RuntimeError, match="translate_prompt.py"):
            daemon._voxcpm_transcript_path("ja")


class TestWaveformQuality:
    def test_square_wave_is_rejected(self):
        import numpy as np
        import torch

        sr = 48000
        t = np.arange(sr, dtype=np.float32) / sr
        square = torch.from_numpy(np.sign(np.sin(2 * np.pi * 1000 * t))).unsqueeze(0)
        valid, reason = daemon._voxcpm_quality(square)
        assert valid is False
        assert "collapsed" in reason

    def test_sanitizer_removes_dc_and_prevents_clipping(self):
        import numpy as np
        import torch

        x = torch.from_numpy(np.full(1000, 1.4, dtype=np.float32)).unsqueeze(0)
        y = daemon._sanitize_voxcpm_waveform(x)
        assert abs(float(y.mean())) < 1e-5
        assert float(y.abs().max()) <= 0.95


class TestVoxCPMBackend:
    def test_generate_always_uses_hi_fi_prompt(self, tmp_path, monkeypatch):
        wav = tmp_path / "ning_prompt.wav"
        wav.write_bytes(b"")
        (tmp_path / "ning_prompt.en.txt").write_text("English transcript", encoding="utf-8")
        monkeypatch.setattr(daemon, "VOXCPM_PROMPT_WAV", str(wav))

        class FakeTTSModel:
            sample_rate = 48000

            def __init__(self):
                self.kwargs = None

            def generate(self, text, **kwargs):
                self.kwargs = kwargs
                return _fake_speech(480)

        class FakeVoxCPM:
            def __init__(self):
                self.tts_model = FakeTTSModel()

            def generate(self, text, **kwargs):
                return self.tts_model.generate(text, **kwargs)

        model = FakeVoxCPM()
        backend = daemon._VoxCPMBackend(model, "cpu")
        backend.generate(
            "hello",
            "en",
            {
                "cfg_value": 2.2,
                "inference_timesteps": 7,
                "seed": 1,
                "retry_badcase": False,
                "hifi_clone": False,
            },
        )

        kwargs = model.tts_model.kwargs
        assert kwargs["prompt_wav_path"] == str(wav)
        assert kwargs["reference_wav_path"] == str(wav)
        assert kwargs["prompt_text"] == "English transcript"
        assert kwargs["cfg_value"] == 2.2
        assert kwargs["inference_timesteps"] == 7
        assert "hifi_clone" not in kwargs


class TestVoxCPMOverrunGuard:
    @staticmethod
    def _make_backend(tmp_path, monkeypatch, durations):
        wav = tmp_path / "ning_prompt.wav"
        wav.write_bytes(b"")
        (tmp_path / "ning_prompt.en.txt").write_text("English transcript", encoding="utf-8")
        monkeypatch.setattr(daemon, "VOXCPM_PROMPT_WAV", str(wav))

        class FakeTTSModel:
            sample_rate = 48000

            def __init__(self):
                self.calls = []

            def generate(self, text, **kwargs):
                self.calls.append(kwargs)
                idx = min(len(self.calls) - 1, len(durations) - 1)
                return _fake_speech(int(durations[idx] * self.sample_rate))

        class FakeVoxCPM:
            def __init__(self):
                self.tts_model = FakeTTSModel()

            def generate(self, text, **kwargs):
                return self.tts_model.generate(text, **kwargs)

        model = FakeVoxCPM()
        backend = daemon._VoxCPMBackend(model, "cpu")
        return backend, model.tts_model

    def test_retries_overrun_with_new_seed_and_lower_cfg(self, tmp_path, monkeypatch):
        backend, model = self._make_backend(tmp_path, monkeypatch, [5.0, 1.0])

        wav = backend.generate(
            "hello",
            "en",
            {"cfg_value": 2.0, "seed": 1, "retry_badcase": True},
        )

        calls = model.calls
        assert len(calls) == 2
        assert calls[0]["seed"] == 1
        assert calls[1]["seed"] == 2
        assert calls[0]["cfg_value"] == 2.0
        assert calls[1]["cfg_value"] == 1.75
        assert calls[0]["retry_badcase"] is False
        assert wav.shape[1] == 48000

    def test_uses_closest_attempt_when_all_run_long(self, tmp_path, monkeypatch):
        backend, model = self._make_backend(tmp_path, monkeypatch, [8.0, 6.0, 7.0])

        wav = backend.generate(
            "hello",
            "en",
            {"cfg_value": 2.0, "seed": 1, "retry_badcase": True},
        )

        assert len(model.calls) == 3
        assert [call["seed"] for call in model.calls] == [1, 2, 3]
        assert wav.shape[1] == int(6.0 * 48000)

    def test_retry_disabled_keeps_single_attempt(self, tmp_path, monkeypatch):
        backend, model = self._make_backend(tmp_path, monkeypatch, [5.0, 1.0])

        wav = backend.generate(
            "hello",
            "en",
            {"cfg_value": 2.0, "seed": 1, "retry_badcase": False},
        )

        assert len(model.calls) == 1
        assert wav.shape[1] == int(5.0 * 48000)

    def test_client_attempt_jitters_seed(self, tmp_path, monkeypatch):
        backend, model = self._make_backend(tmp_path, monkeypatch, [1.0])

        backend.generate(
            "hello",
            "en",
            {"cfg_value": 2.0, "seed": 1, "retry_badcase": True},
            attempt=2,
        )

        assert model.calls[0]["seed"] == 3


class TestSharedDurationGuard:
    @staticmethod
    def _wav(seconds, sr=48000):
        import torch

        return torch.zeros(1, int(seconds * sr))

    def test_retries_until_within_bounds(self):
        durations = iter([5.0, 1.0])
        calls = []

        def attempt(idx):
            calls.append(idx)
            return self._wav(next(durations))

        wav = daemon._generate_with_duration_guard(attempt, 48000, "hello", "en", attempts=3)

        assert calls == [0, 1]
        assert wav.shape[1] == 48000

    def test_uses_closest_when_all_attempts_run_long(self):
        durations = iter([8.0, 6.0, 7.0])
        calls = []

        def attempt(idx):
            calls.append(idx)
            return self._wav(next(durations))

        wav = daemon._generate_with_duration_guard(attempt, 48000, "hello", "en", attempts=3)

        assert calls == [0, 1, 2]
        assert wav.shape[1] == int(6.0 * 48000)

    def test_single_attempt_when_disabled(self):
        durations = iter([5.0, 1.0])
        calls = []

        def attempt(idx):
            calls.append(idx)
            return self._wav(next(durations))

        wav = daemon._generate_with_duration_guard(attempt, 48000, "hello", "en", attempts=1)

        assert calls == [0]
        assert wav.shape[1] == int(5.0 * 48000)


def test_expected_duration_handles_language_aliases():
    assert daemon._expected_duration("12345", "zh-HK") == daemon._expected_duration("12345", "yue")
    assert daemon._expected_duration("12345", "zh-HK") > daemon._expected_duration("12345", "en")
