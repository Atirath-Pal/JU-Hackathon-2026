"""
HumanSeal Module 4 — FastAPI server for voice anti-spoofing.

POST /verify-voice accepts either a WAV upload (multipart) or JSON with
base64-encoded audio bytes.
"""

from __future__ import annotations

import base64
import io
from typing import Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from voice_analyzer import analyze_voice, result_to_dict

app = FastAPI(
    title="HumanSeal Voice Anti-Spoofing",
    description="Real-time voice liveness / anti-spoofing scoring for HumanSeal.",
    version="1.0.0",
)


class VoiceVerifyB64Request(BaseModel):
    """JSON body when sending inline audio."""

    audio_b64: str = Field(..., description="Base64-encoded WAV (or raw PCM with raw_* fields).")
    format: str = Field(default="wav", description="wav | raw")
    sample_rate: Optional[int] = Field(default=None, description="Required when format=raw.")
    channels: int = Field(default=1, ge=1, le=2)


def _load_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes to (y, sr) using soundfile via librosa."""
    import librosa

    y, sr = librosa.load(io.BytesIO(data), sr=None, mono=False)
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    return y.astype(np.float32), int(sr)


def _decode_request_audio(body: VoiceVerifyB64Request) -> tuple[np.ndarray, int]:
    try:
        raw = base64.b64decode(body.audio_b64, validate=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64: {exc}") from exc

    fmt = (body.format or "wav").lower().strip()
    if fmt == "wav":
        return _load_wav_bytes(raw)
    if fmt == "raw":
        if body.sample_rate is None:
            raise HTTPException(status_code=400, detail="sample_rate required for format=raw")
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if body.channels == 2:
            if pcm.size % 2 != 0:
                raise HTTPException(status_code=400, detail="raw stereo buffer length must be even")
            pcm = pcm.reshape(-1, 2).mean(axis=1)
        return pcm, int(body.sample_rate)

    raise HTTPException(status_code=400, detail="format must be 'wav' or 'raw'")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "module": "voice_anti_spoofing"}


@app.post("/verify-voice")
async def verify_voice(request: Request) -> JSONResponse:
    """
    Verify voice liveness / anti-spoofing.

    - **JSON:** ``Content-Type: application/json`` with body
      ``{"audio_b64": "...", "format": "wav"|"raw", "sample_rate": optional}``.
    - **Multipart file:** field name ``file`` (``.wav``).
    - **Multipart base64:** form field ``audio_b64`` (optional ``format``, ``sample_rate``).

    ``File`` / ``Form`` are not declared here so JSON and multipart can share one path.
    """
    try:
        ct = (request.headers.get("content-type") or "").lower()
        y: np.ndarray
        sr: int

        if "application/json" in ct:
            data = await request.json()
            body = VoiceVerifyB64Request.model_validate(data)
            y, sr = _decode_request_audio(body)
        elif "multipart/form-data" in ct:
            form = await request.form()
            upload = form.get("file")
            if upload is not None and hasattr(upload, "read"):
                raw = await upload.read()
                y, sr = _load_wav_bytes(raw)
            elif form.get("audio_b64"):
                body = VoiceVerifyB64Request(
                    audio_b64=str(form["audio_b64"]),
                    format=str(form.get("format") or "wav"),
                    sample_rate=int(form["sample_rate"]) if form.get("sample_rate") not in (None, "") else None,
                    channels=int(form.get("channels") or 1),
                )
                y, sr = _decode_request_audio(body)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Multipart: send field 'file' (wav) or 'audio_b64'.",
                )
        else:
            raise HTTPException(
                status_code=415,
                detail="Use Content-Type application/json or multipart/form-data.",
            )

        result = analyze_voice(y, sr)
        return JSONResponse(content=result_to_dict(result))
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
