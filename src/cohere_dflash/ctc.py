"""The no-training baseline: propose from the CTC head's best path. `python -m cohere_dflash.ctc TARGET SPLIT`.

The best path is collapsed to text, matched to the output so far by its last letters (case and punctuation
ignored), and what follows the match is tokenized with the decoder's tokenizer and proposed.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from .dataset import MODES, Features
from .evaluate import report, walk
from .target import target_dir

BLANK = 14964


def best_path(frames):
    return [x for i, x in enumerate(frames) if (i == 0 or frames[i - 1] != x) and x != BLANK]


def letters(text):
    """The text's letters and digits, casefolded, with each one's index in the text."""
    pairs = [(c, i) for i, ch in enumerate(text) for c in ch.casefold() if c.isalnum()]
    return "".join(c for c, _ in pairs), [i for _, i in pairs]


def proposals(tokens, text, tok, slots):
    """Proposals after each token of a transcript, given the CTC text."""
    flat, index = letters(text)
    out, at = [], 0
    for i in range(len(tokens)):
        said, _ = letters(tok.decode(tokens[: i + 1]))
        if said:
            # the longest suffix, at most 12 letters, found close to the last match
            for n in range(min(12, len(said)), 1, -1):
                j = flat.find(said[-n:], max(0, at - 6), at + 60 + n)
                if j >= 0:
                    at = j + n
                    break
        rest = text[index[at - 1] + 1 if at else 0 :] if flat else ""
        ids = tok.encode(rest, add_special_tokens=False).ids if rest.strip() else []
        if rest[:1] == " " and ids and tok.id_to_token(ids[0]) == "▁":
            ids = ids[1:]
        out.append((ids + [3])[:slots])
    return out


def main():
    name, split = sys.argv[1:3]
    d = target_dir(name)
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    align = Tokenizer.from_file(str(d / "alignment_tokenizer/tokenizer.json"))
    total = defaultdict(lambda: [0, 0])
    for r, _, _ in Features(name, split).items:
        text = align.decode(best_path(r["ctc"]))
        for mode in MODES:
            w = walk(r["tokens"][mode], proposals(r["tokens"][mode], text, tok, 15))
            e = total[r["pack"], r["lang"], mode]
            e[0] += sum(w)
            e[1] += len(w)
    report(total)
    out = Path("outputs/eval")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}-ctc-{split}.json").write_text(json.dumps({"/".join(k): v for k, v in total.items()}, indent=1))


if __name__ == "__main__":
    main()
