"""List the test clips whose sentence also occurs in training: `python -m cohere_dflash.overlap TARGET`.

Separate speakers are not enough: Common Voice has many people read the same sentences. The transcripts compared
are TARGET's own; needs its train and test labels. `Features` leaves the listed clips out of both targets' tests.
"""

import json
import sys
from collections import defaultdict

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from .cuda.model import TARGETS
from .dataset import OVERLAP, Features


def main():
    name = sys.argv[1]
    repo, revision = TARGETS[name]
    tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=revision))

    def text(r):
        return "".join(c for c in tok.decode(r["tokens"]["verbatim"]).casefold() if c.isalnum())

    train = defaultdict(list)
    for r, *_ in Features(name, "train").items:
        train[r["lang"]].append(text(r))
    train = {k: "|".join(v) for k, v in train.items()}
    test = [r for r, *_ in Features(name, "test", overlap=True).items]
    found = [[r["pack"], r["clip"]] for r in test if text(r) in train[r["lang"]]]
    OVERLAP.write_text(json.dumps(found, indent=0))
    for pack in sorted({p for p, _ in found}):
        print(pack, sum(p == pack for p, _ in found), "of", sum(r["pack"] == pack for r in test))


if __name__ == "__main__":
    main()
