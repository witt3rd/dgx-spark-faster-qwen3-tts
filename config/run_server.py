"""
Wrapper around faster-qwen3-tts's openai_server.py that injects additional
API endpoints for compatibility with OpenWebUI and SillyTavern.

Endpoints added:
  GET /v1/models        - Lists available voices (OpenWebUI primary discovery)
  GET /v1/audio/voices  - Lists available voices (OpenWebUI fallback)
  GET /v1/audio/models  - Lists available voices (OpenWebUI fallback)
  GET /speakers         - Lists speaker IDs (SillyTavern)
  OPTIONS /{path}       - Pre-flight CORS handler

Startup:
  CUDA graphs are warmed up on server start so the first real request
  does not pay the 7-8s graph-compilation penalty.

LOCAL EXTENSION (Forge, 2026-06-13): precomputed .pt voice support.
  The upstream wrapper only knows ref_audio (WAV) + ref_text voices. But the
  qwen_tts engine natively accepts a precomputed `voice_clone_prompt`
  (List[VoiceClonePromptItem]) — the same object Animus serializes into its
  `<NAME>.pt` voice files. So any .pt dropped in /config/pt_voices/ is
  registered as a voice and used bit-exact (no WAV round-trip, no re-encode).
  Intercept is at the model-method level so the baked-in openai_server.py is
  untouched: if ref_audio looks like a .pt path, we load it and pass
  voice_clone_prompt= instead.
"""

import asyncio
import logging
import sys
import json
import os
import glob
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

# Point Python to the app directory inside the container
sys.path.append("/app/examples")
import openai_server

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Precomputed .pt voice support (local extension)
# ---------------------------------------------------------------------------

PT_VOICES_DIR = "/config/pt_voices"
_PT_PROMPT_CACHE = {}


def _load_pt_prompt(pt_path, device=None):
    """Load an Animus-style .pt voice into List[VoiceClonePromptItem].

    The .pt is {"items": [ {ref_code, ref_spk_embedding, x_vector_only_mode,
    icl_mode, ref_text}, ... ]} — exactly the qwen_tts VoiceClonePromptItem
    fields. Same engine on both sides, so this is a direct load.
    """
    import torch
    from qwen_tts import VoiceClonePromptItem

    cache_key = (pt_path, str(device))
    if cache_key in _PT_PROMPT_CACHE:
        return _PT_PROMPT_CACHE[cache_key]

    payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    items = []
    for d in payload["items"]:
        ref_code = d.get("ref_code")
        if ref_code is not None and not torch.is_tensor(ref_code):
            ref_code = torch.tensor(ref_code)
        ref_spk = d["ref_spk_embedding"]
        if not torch.is_tensor(ref_spk):
            ref_spk = torch.tensor(ref_spk)
        if device is not None:
            if ref_code is not None:
                ref_code = ref_code.to(device)
            ref_spk = ref_spk.to(device)
        items.append(VoiceClonePromptItem(
            ref_code=ref_code,
            ref_spk_embedding=ref_spk,
            x_vector_only_mode=bool(d.get("x_vector_only_mode", False)),
            icl_mode=bool(d.get("icl_mode", True)),
            ref_text=d.get("ref_text"),
        ))
    _PT_PROMPT_CACHE[cache_key] = items
    return items


def _model_device(model_wrapper):
    """Best-effort device of the underlying model."""
    for attr in ("device",):
        dev = getattr(model_wrapper, attr, None)
        if dev is not None:
            return dev
    inner = getattr(model_wrapper, "model", None)
    if inner is not None:
        dev = getattr(inner, "device", None)
        if dev is not None:
            return dev
        try:
            return next(inner.parameters()).device
        except Exception:
            pass
    return None


def _install_pt_interceptor():
    """Wrap the model's clone methods so a .pt ref_audio path is loaded as a
    precomputed voice_clone_prompt. Patched on the class (in the
    faster_qwen3_tts package) before openai_server.main() instantiates it.
    openai_server imports the class lazily inside main(), so we patch the
    canonical class object the package exports — same object, so the patch
    lands on the eventual instance."""
    import faster_qwen3_tts
    FQ = faster_qwen3_tts.FasterQwen3TTS

    def _wrap(orig):
        def wrapped(self, *args, **kwargs):
            ref_audio = kwargs.get("ref_audio")
            if isinstance(ref_audio, str) and ref_audio.endswith(".pt"):
                items = _load_pt_prompt(ref_audio, device=_model_device(self))
                kwargs.pop("ref_audio", None)
                kwargs.pop("ref_text", None)  # the prompt items carry their own ref_text
                kwargs["voice_clone_prompt"] = items
            return orig(self, *args, **kwargs)
        return wrapped

    FQ.generate_voice_clone_streaming = _wrap(FQ.generate_voice_clone_streaming)
    FQ.generate_voice_clone = _wrap(FQ.generate_voice_clone)
    logger.info("Installed .pt voice interceptor on FasterQwen3TTS clone methods")


def _discover_pt_voices():
    """Return {name: {ref_audio: <pt path>, ref_text, language}} for /config/pt_voices/*.pt"""
    out = {}
    for pt in sorted(glob.glob(os.path.join(PT_VOICES_DIR, "*.pt"))):
        name = os.path.splitext(os.path.basename(pt))[0]
        try:
            items = _load_pt_prompt(pt)  # cpu, just to read ref_text
            ref_text = (items[0].ref_text or "") if items else ""
        except Exception as exc:
            logger.warning("Failed to read .pt voice %s: %s", pt, exc)
            continue
        out[name] = {"ref_audio": pt, "ref_text": ref_text, "language": "English"}
    return out


# Install the interceptor now (before openai_server.main instantiates the model)
_install_pt_interceptor()

# Hook uvicorn.run so we can inject .pt voices into openai_server.voices AFTER
# main() has loaded voices.json + the model, but BEFORE the server serves.
_PT_VOICES = _discover_pt_voices()
_orig_uvicorn_run = openai_server.uvicorn.run


def _patched_uvicorn_run(*a, **k):
    if _PT_VOICES:
        openai_server.voices.update(_PT_VOICES)
        logger.info("Registered %d precomputed .pt voice(s): %s",
                    len(_PT_VOICES), list(_PT_VOICES.keys()))
    return _orig_uvicorn_run(*a, **k)


openai_server.uvicorn.run = _patched_uvicorn_run


def _do_warmup():
    """Run one short generation to compile CUDA graphs before serving requests."""
    model = openai_server.tts_model
    voices = openai_server.voices
    default_voice = openai_server.default_voice

    if model is None or not voices or default_voice is None:
        logger.warning("Warmup skipped: model or voices not ready")
        return

    voice_cfg = voices.get(default_voice, {})
    ref_audio = voice_cfg.get("ref_audio")
    if not ref_audio:
        logger.warning("Warmup skipped: no ref_audio on default voice")
        return

    logger.info("Warming up CUDA graphs (first request will be fast)...")
    try:
        for _ in model.generate_voice_clone_streaming(
            text="Warmup.",
            language=voice_cfg.get("language", "Auto"),
            ref_audio=ref_audio,
            ref_text=voice_cfg.get("ref_text", ""),
            chunk_size=12,
            non_streaming_mode=True,
        ):
            pass
        logger.info("CUDA warmup complete — server ready.")
    except Exception as exc:
        logger.warning("Warmup failed (non-fatal): %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _do_warmup)
    yield


# Attach lifespan to the existing FastAPI app
openai_server.app.router.lifespan_context = lifespan

# Load generated voices (json) + merge the .pt voices for discovery responses
try:
    with open('/config/voices.json', 'r') as f:
        voices_data = json.load(f)
except FileNotFoundError:
    voices_data = {}
for _name in _PT_VOICES:
    voices_data.setdefault(_name, {})

# Build reusable response payloads
_voice_list = [{'id': v, 'object': 'model', 'created': 1686935002, 'owned_by': 'qwen'} for v in voices_data.keys()]
_models_response = {'object': 'list', 'data': _voice_list}

# OpenWebUI model discovery (primary)
@openai_server.app.get('/v1/models')
async def list_models():
    return _models_response

# OpenWebUI voice discovery fallbacks
@openai_server.app.get('/v1/audio/voices')
async def list_audio_voices():
    return _models_response

@openai_server.app.get('/v1/audio/models')
async def list_audio_models():
    return _models_response

# SillyTavern speaker endpoint
@openai_server.app.get('/speakers')
async def get_speakers():
    return list(voices_data.keys())

# Pre-flight OPTIONS handler to prevent 404s
@openai_server.app.options('/{path:path}')
async def options_handler(path: str):
    return JSONResponse(content={'status': 'ok'})

if __name__ == '__main__':
    openai_server.main()
