"""
Voice anti-spoofing analysis for HumanSeal.

Extracts prosodic, cepstral, and noise-floor features from short speech clips
and fuses them with a lightweight ASVspoof-inspired classifier placeholder.
Designed for low-latency batches (e.g. 1–5 s of audio at 16 kHz).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import librosa
except ImportError as exc:  # pragma: no cover
    raise ImportError("voice_analyzer requires librosa; install requirements.txt") from exc


# Target sample rate for consistent feature geometry (common in spoof CM literature).
SR_TARGET = 16_000
# Short-time analysis defaults (tuned for speech; smaller hop = finer time resolution, more CPU).
N_FFT = 512
HOP_LENGTH = 160  # 10 ms at 16 kHz


@dataclass
class VoiceAnalysisResult:
    """Structured output from the analyzer."""

    voice_score: float
    feature_breakdown: Dict[str, float]
    raw_features: Dict[str, float]
    model_name: str


def _resample_mono(y: np.ndarray, sr: int) -> Tuple[np.ndarray, int]:
    """Convert to mono float32 and resample to SR_TARGET."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    if sr != SR_TARGET:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR_TARGET).astype(np.float32)
        sr = SR_TARGET
    return y, sr


def extract_pitch_stability(y: np.ndarray, sr: int) -> Dict[str, float]:
    """
    Pitch / F0 micro-structure for spoof detection.

    Human phonation shows small irregularities in period-to-period timing
    (jitter) and gentle F0 drift. Many TTS/vocoder pipelines produce F0 tracks
    that are either unnaturally smooth (low frame-to-frame variation on voiced
    frames) or exhibit robotic discontinuities. We use the YIN estimator for a
    fast frame-wise F0 track, then summarize with:

    - ``f0_jitter``: variability of log-F0 first differences on voiced frames.
    - ``f0_voiced_ratio``: fraction of frames with a positive YIN estimate.

    Scores are mapped to [0, 1] where higher is more consistent with natural
    micro-tremor (neither dead-flat nor unstable).
    """
    y, sr = _resample_mono(y, sr)
    if y.size < sr * 0.15:
        return {"pitch_score": 0.5, "f0_jitter": 0.0, "f0_voiced_ratio": 0.0}

    # YIN is much faster than probabilistic YIN (pyin) while still yielding a
    # frame-wise F0 track suitable for jitter-style statistics (live pipeline).
    f0_hz = librosa.yin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
        frame_length=2048,
        hop_length=HOP_LENGTH,
    )
    valid = np.isfinite(f0_hz) & (f0_hz > 0)
    voiced_ratio = float(np.mean(valid)) if valid.size else 0.0

    if np.sum(valid) < 5:
        return {"pitch_score": 0.5, "f0_jitter": 0.0, "f0_voiced_ratio": voiced_ratio}

    f0_v = f0_hz[valid]
    d = np.diff(np.log2(f0_v + 1e-6))  # log-semitone deltas, scale-invariant
    jitter = float(np.std(d))

    # Heuristic: very small jitter → possibly synthetic smoothness; huge → unstable / poor estimate
    # Map jitter to [0,1] with a soft bump around typical conversational values.
    jitter_target = 0.02
    pitch_score = float(np.exp(-((jitter - jitter_target) ** 2) / (2 * 0.015**2)))
    pitch_score = 0.2 + 0.8 * pitch_score  # avoid hard zeros on edge cases
    pitch_score = float(np.clip(pitch_score, 0.0, 1.0))

    return {
        "pitch_score": pitch_score,
        "f0_jitter": jitter,
        "f0_voiced_ratio": voiced_ratio,
    }


def extract_breathing_silence(y: np.ndarray, sr: int) -> Dict[str, float]:
    """
    Breathing and pause structure.

    Natural conversational speech contains irregular silence runs (breaths,
    phrase boundaries) with heavy-tailed durations. Highly periodic silences or
    near-absent pauses can indicate concatenative/TTS timing or aggressive
    denoising. We use RMS-based VAD frames, then measure silence ratio and
    the coefficient of variation of silence run lengths.
    """
    y, sr = _resample_mono(y, sr)
    frame_length = 512
    hop = HOP_LENGTH
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop)[0]
    db = librosa.amplitude_to_db(rms + 1e-10, ref=np.max)
    # Adaptive threshold: a few dB below session peak RMS envelope
    thresh = np.percentile(db, 15)
    silent = db < (thresh + 3.0)

    silence_ratio = float(np.mean(silent))

    # Run lengths of True (silent) segments
    runs: List[int] = []
    c = 0
    for v in silent:
        if v:
            c += 1
        elif c > 0:
            runs.append(c)
            c = 0
    if c > 0:
        runs.append(c)

    if not runs:
        cov_runs = 0.0
    else:
        arr = np.array(runs, dtype=np.float64)
        cov_runs = float(arr.std() / (arr.mean() + 1e-6))

    # Prefer moderate silence ratio (not all noise, not single continuous block) and varied run lengths
    ratio_term = 1.0 - abs(silence_ratio - 0.25) / 0.25
    ratio_term = float(np.clip(ratio_term, 0.0, 1.0))
    cov_term = float(np.tanh(cov_runs / 2.0))
    breathing_score = 0.5 * ratio_term + 0.5 * cov_term
    breathing_score = float(np.clip(breathing_score, 0.0, 1.0))

    return {
        "breathing_score": breathing_score,
        "silence_ratio": silence_ratio,
        "silence_run_cov": cov_runs,
    }


def extract_mfcc_profile(y: np.ndarray, sr: int) -> Dict[str, float]:
    """
    MFCC trajectory shape (cepstral domain).

    Vocoders and neural codecs often leave tell-tales in short-time cepstral
    dynamics: suppressed or overly regular delta / delta-delta energy compared
    with live speech recorded in a real channel. We summarize MFCC-Δ and
    MFCC-Δ² RMS and spectral contrast in the mel domain as artifact proxies.
    """
    y, sr = _resample_mono(y, sr)
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=20, n_fft=N_FFT, hop_length=HOP_LENGTH, htk=True
    )
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    delta_rms = float(np.sqrt(np.mean(delta**2)))
    delta2_rms = float(np.sqrt(np.mean(delta2**2)))

    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)) ** 2
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr, hop_length=HOP_LENGTH)
    contrast_mean = float(np.mean(contrast))

    # Map to [0,1]: moderate delta activity and contrast — extremes penalized softly
    d_score = float(np.tanh(delta_rms / 15.0))
    d2_score = float(np.tanh(delta2_rms / 10.0))
    c_score = float(np.tanh(contrast_mean / 25.0))
    mfcc_score = 0.4 * d_score + 0.3 * d2_score + 0.3 * c_score
    mfcc_score = float(np.clip(mfcc_score, 0.0, 1.0))

    return {
        "mfcc_score": mfcc_score,
        "mfcc_delta_rms": delta_rms,
        "mfcc_delta2_rms": delta2_rms,
        "spectral_contrast_mean": contrast_mean,
    }


def extract_noise_profile(y: np.ndarray, sr: int) -> Dict[str, float]:
    """
    Background / channel noise character.

    Studio-clean synthesis or replay through a single device chain can reduce
    natural ambient variability and alter the noise floor statistics. We use
    spectral flatness (tonality vs noise-like) and high-frequency energy share
    relative to the full band as simple live-vs-clean cues (heuristic, not
    definitive on their own).
    """
    y, sr = _resample_mono(y, sr)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)) ** 2
    flatness = librosa.feature.spectral_flatness(S=S)[0]
    flat_mean = float(np.mean(flatness))

    mel = librosa.feature.melspectrogram(
        S=S, sr=sr, n_mels=64, fmax=sr // 2, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel + 1e-10)
    freqs = librosa.mel_frequencies(n_mels=64, fmin=0.0, fmax=sr // 2)
    hf_mask = freqs >= 4000
    lf_mask = freqs < 4000
    hf_e = float(np.mean(np.exp(mel_db[hf_mask] / 20.0))) if np.any(hf_mask) else 0.0
    lf_e = float(np.mean(np.exp(mel_db[lf_mask] / 20.0))) if np.any(lf_mask) else 1.0
    hf_ratio = hf_e / (lf_e + 1e-8)

    # Live speech often has measurable HF content and non-degenerate flatness distribution
    flat_score = float(np.tanh(flat_mean * 8.0))
    hf_score = float(np.tanh(hf_ratio))
    noise_score = 0.55 * flat_score + 0.45 * hf_score
    noise_score = float(np.clip(noise_score, 0.0, 1.0))

    return {
        "noise_score": noise_score,
        "spectral_flatness_mean": flat_mean,
        "hf_energy_ratio": hf_ratio,
    }


class ASVspoofLiteFusion:
    """
    Placeholder countermeasure (CM) inspired by ASVspoof-style fusion.

    Full LCNN / RawNet2 / AASIST models consume raw waveforms or learned
    front-ends and require trained checkpoints. This class implements the same
    *interface* you would use for ONNX/Torch inference: ``predict_proba`` maps
    a fixed-length feature vector to P(human) in [0, 1].

    The weights below are hand-set for reasonable mid-range behavior on mixed
    content; replace with learned parameters from a real CM when available.
    """

    MODEL_NAME = "asvspoof_lite_fusion_v1"

    def __init__(self) -> None:
        # Feature order: pitch, breathing, mfcc, noise (each already in [0,1])
        self._weights = np.array([1.1, 0.9, 1.2, 1.0], dtype=np.float64)
        self._bias = -1.85

    def predict_proba(self, feature_vector: np.ndarray) -> float:
        """Return probability that the clip is live human speech."""
        z = float(np.dot(self._weights, feature_vector) + self._bias)
        # logistic
        p = 1.0 / (1.0 + np.exp(-z))
        return float(np.clip(p, 0.0, 1.0))


class RawNet2Placeholder:
    """
    Stub wrapper for a RawNet2-style raw-waveform CM.

    Use this hook to load a TorchScript or ONNX RawNet2 (or similar) model and
    replace ``forward``. For now, ``forward`` returns None so the pipeline
    falls back to ``ASVspoofLiteFusion`` only.
    """

    def __init__(self, checkpoint_path: Optional[str] = None) -> None:
        self.checkpoint_path = checkpoint_path

    def forward(self, y: np.ndarray, sr: int) -> Optional[float]:
        """If integrated, return P(human) from the neural CM; else None."""
        return None


def analyze_voice(
    y: np.ndarray,
    sr: int,
    *,
    max_duration_sec: float = 5.0,
    use_deep_cm: bool = False,
    rawnet: Optional[RawNet2Placeholder] = None,
) -> VoiceAnalysisResult:
    """
    Run full feature extraction and fusion.

    Parameters
    ----------
    y
        Audio waveform (any sample rate; resampled internally).
    sr
        Sample rate of ``y``.
    max_duration_sec
        Use only the first N seconds for features (keeps STFT / YIN cost
        bounded for live verification).
    use_deep_cm
        When True and ``rawnet.forward`` returns a value, blend with fusion score.
    rawnet
        Optional neural CM wrapper.

    Returns
    -------
    VoiceAnalysisResult
        Final ``voice_score`` and per-subsystem breakdown for API consumers.
    """
    y, sr = _resample_mono(y, sr)
    if y.size == 0:
        raise ValueError("Empty audio buffer.")
    if max_duration_sec > 0:
        cap = int(sr * max_duration_sec)
        if y.size > cap:
            y = y[:cap]

    pitch = extract_pitch_stability(y, sr)
    breath = extract_breathing_silence(y, sr)
    mfcc = extract_mfcc_profile(y, sr)
    noise = extract_noise_profile(y, sr)

    vec = np.array(
        [
            pitch["pitch_score"],
            breath["breathing_score"],
            mfcc["mfcc_score"],
            noise["noise_score"],
        ],
        dtype=np.float64,
    )

    fusion = ASVspoofLiteFusion()
    p_fusion = fusion.predict_proba(vec)

    p_deep: Optional[float] = None
    if use_deep_cm and rawnet is not None:
        p_deep = rawnet.forward(y, sr)

    if p_deep is not None:
        voice_score = float(0.35 * p_deep + 0.65 * p_fusion)
    else:
        voice_score = p_fusion

    feature_breakdown = {
        "pitch": pitch["pitch_score"],
        "breathing": breath["breathing_score"],
        "noise": noise["noise_score"],
        "mfcc_artifacts": mfcc["mfcc_score"],
    }

    raw_features: Dict[str, float] = {}
    for block in (pitch, breath, mfcc, noise):
        for k, v in block.items():
            if k.endswith("_score"):
                continue
            raw_features[k] = float(v)

    return VoiceAnalysisResult(
        voice_score=float(np.clip(voice_score, 0.0, 1.0)),
        feature_breakdown=feature_breakdown,
        raw_features=raw_features,
        model_name=fusion.MODEL_NAME if p_deep is None else f"{fusion.MODEL_NAME}+rawnet_stub",
    )


def result_to_dict(result: VoiceAnalysisResult) -> Dict[str, Any]:
    """JSON-serializable dict for FastAPI responses."""
    return {
        "voice_score": result.voice_score,
        "feature_breakdown": result.feature_breakdown,
        "raw_features": result.raw_features,
        "model_name": result.model_name,
    }
