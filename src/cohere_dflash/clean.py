"""Reject clips that are not speech in their language, from the target's transcript of them.

YODAS files videos under a language by their captions, so music, silence and other languages are common.
"""

import zlib

NEAR = ("hi", "ur", "ru", "tr", "id", "ro", "sv", "cs", "ca", "la", "tl", "ms", "uk", "hu", "da", "fi", "no",
        "bn", "ta", "te", "th", "fa", "he")
LANGS = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
SLOWEST = {"zh": 1.0, "ja": 1.5, "ko": 1.5}      # characters a second; 4 for the others
MOST_REPEATED = {"ar": 3.0, "el": 3.0}           # UTF-8 bytes to compressed bytes; 2.4 for the others


def problem(text, lang, seconds):
    """Why a clip is unfit, or None."""
    import py3langid

    if len(text) < SLOWEST.get(lang, 4.0) * seconds:
        return "sparse"
    b = text.encode()
    if len(b) / len(zlib.compress(b)) > MOST_REPEATED.get(lang, 2.4):
        return "repeats"
    if not getattr(problem, "ready", False):
        py3langid.set_languages([*LANGS, *NEAR])
        problem.ready = True
    return None if py3langid.classify(text)[0] == lang else "language"
