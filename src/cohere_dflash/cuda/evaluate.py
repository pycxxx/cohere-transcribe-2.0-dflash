"""Accept length of drafts on an NVIDIA GPU: `python -m cohere_dflash.cuda.evaluate TARGET SPLIT OUT.json DRAFT ...`.

DRAFT is a directory or a Hugging Face repository.
"""

import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from ..accept import ratio
from ..dataset import Features
from .model import Target, load
from .train import evaluate


def main():
    name, split, out, drafts = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4:]
    target, data, result = Target(name, encoder=False), Features(name, split), {}
    for d in drafts:
        draft = load(d if Path(d).exists() else snapshot_download(d)).to(target.device)
        few = evaluate(target, draft, data, slots=7)
        total = evaluate(target, draft, data)
        result[d] = {"/".join(k): v for k, v in total.items()}
        result[d + "@7"] = {"/".join(k): v for k, v in few.items()}
        print(d, split, f"{ratio(total):.3f}", f"with 7 proposals {ratio(few):.3f}", flush=True)
        for kind, spoken in (("read", False), ("spontaneous", True)):
            t = {k: v for k, v in total.items() if k[0].startswith(("yodas", "vox", "peoples")) == spoken}
            if t:
                print(" ", kind, f"{ratio(t):.3f}", {la: round(ratio(t, lang=la), 2) for la in sorted({k[1] for k in t})},
                      flush=True)
    out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
