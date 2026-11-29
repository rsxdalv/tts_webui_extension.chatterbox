"""Chatterbox on the OpenAI API, served from the engine's own process.

Registered by ``register()`` below, from the engine's own process (tts-webui sets
OPENAI_PROXY_HOST when it starts the engine).

Behaviour kept from the in-process adapter of the OpenAI TTS API extension
(services/adapters.py ``_chatterbox_adapter``) and its fixes:

- the voice is the reference clip (``audio_prompt_path``); "random" or no voice means
  no reference clip;
- a preset (resolved before the request gets here) names its reference clip and
  language in ``params`` (``audio_prompt_path``, ``language_id``): those win over the
  ``voice`` argument, which must never override a preset's explicit clip;
- ``chunked`` defaults to True; every other ``params`` key goes to the engine as is;
- ``speed`` is not used: the engine's ``tts`` has no such parameter.

``_stream_fn`` serves requests with ``stream: true`` (the in-process adapter's
``_chatterbox_streaming_adapter``): a streamed WAV, the header with the first chunk's
sample rate and then 16-bit PCM for every chunk the engine's ``tts_stream`` yields. The
engine yields one piece of audio per text chunk, not per token, so ``chunked`` defaults
to True here too: without it the whole text is one chunk and nothing is streamed.
"""

import os

from tts_webui.utils.get_path_from_root import get_path_from_root

MODEL = "chatterbox"

VOICES_RELATIVE = "voices/chatterbox"  # what clients and presets use as the voice value
VOICES_DIR = get_path_from_root("voices", "chatterbox")


def _resolve(path):
    """A relative reference clip is found from the tts-webui root when the engine
    process does not run there."""
    if not path or os.path.isabs(path) or os.path.exists(path):
        return path
    rooted = get_path_from_root(path)
    return rooted if os.path.exists(rooted) else path


def _audio_prompt_path(voice, params):
    """The reference clip: a preset's own ``audio_prompt_path`` first (removed from
    ``params``), else the voice, with "random" and no voice meaning none."""
    if "audio_prompt_path" in params:
        path = params.pop("audio_prompt_path")
    else:
        path = voice
    if path is None or path == "random":
        return None
    return _resolve(path)


def _tts_fn(model, text, voice, speed, params):
    from tts_webui_extension.chatterbox.api import tts

    params = dict(params or {})
    audio_prompt_path = _audio_prompt_path(voice, params)
    params.setdefault("chunked", True)
    return tts(text, audio_prompt_path=audio_prompt_path, **params)


def _stream_fn(model, text, voice, speed, params):
    from tts_webui_extension.chatterbox.api import tts_stream

    from tts_webui_extension.openai_tts_api.harness import wav_stream

    params = dict(params or {})
    audio_prompt_path = _audio_prompt_path(voice, params)
    params.setdefault("chunked", True)
    return wav_stream(tts_stream(text, audio_prompt_path=audio_prompt_path, **params))


def _voices_fn(model):
    voices = [{"label": "Random", "value": "random"}]
    try:
        names = sorted(f for f in os.listdir(VOICES_DIR) if f.endswith(".wav"))
    except OSError:
        return voices
    voices.extend(
        {"label": name.replace(".wav", ""), "value": f"{VOICES_RELATIVE}/{name}"}
        for name in names
    )
    return voices


def register():
    """Serves Chatterbox on the tts-webui OpenAI API from this process. Does nothing unless
    tts-webui started the engine with OPENAI_PROXY_HOST set (inside the Gradio host there
    is no such server)."""
    if not os.environ.get("OPENAI_PROXY_HOST"):
        return
    try:
        import inspect

        from tts_webui_extension.openai_tts_api.harness import setup_oai_server

        # host is passed on purpose: older harness releases default to 0.0.0.0, which would
        # serve the model, without a key, to every device on the network.
        kwargs = {}
        if "stream_fn" in inspect.signature(setup_oai_server).parameters:
            kwargs["stream_fn"] = _stream_fn  # stream: true answered as a streamed WAV
        setup_oai_server(
            tts_fn=_tts_fn, get_voices_fn=_voices_fn, model=MODEL, host="127.0.0.1", **kwargs
        )
    except Exception as e:
        print(f"Error registering the Chatterbox API adapter: {e}")
        print("Chatterbox will not be available on the OpenAI API.")
