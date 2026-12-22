# Chatterbox extension for TTS WebUI
[TTS WebUI](https://github.com/rsxdalv/tts-webui) extension for [Chatterbox](https://github.com/resemble-ai/chatterbox)

## Using your own weights

By default the model is downloaded from Hugging Face ([ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox)) on first use.
To load files you already have, put them in a folder under the TTS WebUI folder. A link to a folder elsewhere works too, as do links to the files.

| Folder | Files | Used by |
|---|---|---|
| `data/models/chatterbox/english` | `ve.safetensors`, `t3_cfg.safetensors`, `s3gen.safetensors`, `tokenizer.json`, `conds.pt` (optional) | English TTS, Voice Conversion (needs only `s3gen.safetensors`) |
| `data/models/chatterbox/multilingual` | `ve.pt`, `t3_mtl23ls_v2.safetensors`, `s3gen.pt`, `grapheme_mtl_merged_expanded_v1.json`, `conds.pt` (optional) | Multilingual TTS |

* The file names must be the ones above. A finetune with another name needs a link with the expected name.
* `conds.pt` is the built-in voice. Without it, choose a reference audio.
* The folder applies everywhere the model is used, the OpenAI API included. If a file is missing, you get an error and nothing is downloaded.
* If the model is already loaded, unload it after changing the folder.
* The first time it loads, Multilingual also fetches two Chinese text files that are not part of the folder: word segmentation data from GitHub (kept in `~/.pkuseg`; loading fails without it) and a 2 MB mapping file from Hugging Face (`Cangjie5_TC.json`; if that fails, only Chinese is affected).

## Pauses

`[pause:500]` in the text adds 500 ms of silence (`[pause:1.5s]` is in seconds), at most 60 s a tag and 10 minutes a
text. The text is cut at the tags and each stretch is generated on its own, on the page, in the Gradio tab and on the
OpenAI API.
