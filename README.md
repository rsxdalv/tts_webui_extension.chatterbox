# Chatterbox extension for TTS WebUI
[TTS WebUI](https://github.com/rsxdalv/tts-webui) extension for [Chatterbox](https://github.com/resemble-ai/chatterbox)

## Pauses

`[pause:500]` in the text adds 500 ms of silence (`[pause:1.5s]` is in seconds), at most 60 s a tag and 10 minutes a
text. The text is cut at the tags and each stretch is generated on its own, on the page, in the Gradio tab and on the
OpenAI API.
