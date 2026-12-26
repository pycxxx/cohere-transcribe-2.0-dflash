"""List the test clips whose words also occur in training: `python -m cohere_dflash.overlap TARGET`.

Separate speakers are not enough: Common Voice has many people read the same sentences, and the same recording can be
on YouTube twice. A clip is listed if its whole text is in a training clip's, or if at least SHARE of its runs of RUN
tokens are in training. The transcripts compared are TARGET's own; needs its train and test labels. `Features`
leaves the listed clips out.
"""

import json
import sys
from collections import defaultdict

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from .cuda.model import TARGETS
from .dataset import OVERLAP, Features, rows

RUN = 12
SHARE = 0.1


def runs(r):
    t = r["tokens"]["verbatim"]
    return [tuple(t[i : i + RUN]) for i in range(len(t) - RUN)]


def main():
    name = sys.argv[1]
    repo, revision = TARGETS[name]
    tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=revision))

    def text(r):
        return "".join(c for c in tok.decode(r["tokens"]["verbatim"]).casefold() if c.isalnum())

    test, wanted = [r for r, *_ in Features(name, "test", overlap=True).items], defaultdict(set)
    for r in test:
        wanted[r["lang"]].update(runs(r))
    texts, seen = defaultdict(list), defaultdict(set)
    for r in rows(name, "train"):
        texts[r["lang"]].append(text(r))
        seen[r["lang"]].update(wanted[r["lang"]].intersection(runs(r)))
    texts = {k: "|".join(v) for k, v in texts.items()}

    def known(r):
        x = runs(r)
        return text(r) in texts.get(r["lang"], "") or sum(g in seen[r["lang"]] for g in x) >= SHARE * max(len(x), 1)

    found = [[r["pack"], r["clip"]] for r in test if known(r)]
    OVERLAP.write_text(json.dumps(found, indent=0))
    for pack in sorted({p for p, _ in found}):
        print(pack, sum(p == pack for p, _ in found), "of", sum(r["pack"] == pack for r in test))


if __name__ == "__main__":
    main()
