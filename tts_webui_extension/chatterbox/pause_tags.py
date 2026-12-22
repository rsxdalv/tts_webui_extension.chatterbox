"""[pause:500] in the text: no model knows the tag, so the text is cut at it, each stretch
is generated on its own and silence is put between them. The same tags as the speech API of
TTS WebUI's Go core (core/internal/pausetags)."""

import re

MAX_PAUSE = 60.0  # seconds, one tag
MAX_TOTAL = 600.0  # seconds, all tags of a text

# [pause:500] and [pause:500ms] are milliseconds, [pause:1.5s] is seconds.
_TAG = re.compile(r"\[pause:\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s)?\s*\]", re.IGNORECASE)


def split_pause_tags(text):
    """The stretches of text to speak (str) and the pauses between them (float, seconds).

    A text without a tag comes back as it is. A stretch with no letter or digit (the "."
    after a tag) is not spoken, and pauses that meet are added up.
    """
    if not _TAG.search(text):
        return [text]

    parts = []

    def say(stretch):
        stretch = stretch.strip()
        if any(c.isalnum() for c in stretch):
            parts.append(stretch)

    end, total = 0, 0.0
    for tag in _TAG.finditer(text):
        say(text[end : tag.start()])
        end = tag.end()
        seconds = float(tag[1])
        if (tag[2] or "").lower() != "s":
            seconds /= 1000
        if seconds > MAX_PAUSE:
            raise ValueError("a pause tag is at most 60 seconds ([pause:60000])")
        total += seconds
        if total > MAX_TOTAL:
            raise ValueError("the pause tags add up to more than 10 minutes")
        if not seconds:
            continue
        if parts and isinstance(parts[-1], float):
            parts[-1] += seconds
        else:
            parts.append(seconds)
    say(text[end:])
    return parts
