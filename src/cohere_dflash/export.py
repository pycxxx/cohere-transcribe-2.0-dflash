"""Write drafts in the published format: `export fixture` or `export checkpoint NAME CKPT OUT`."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import soundfile as sf
from huggingface_hub import snapshot_download

from .decode import draft_pass
from .draft import Draft, default_config, load, save
from .target import TARGETS, Target, features, greedy

FIXTURE_LAYERS = {"2b": ([4, 7], [1, 3, 6]), "nano": ([3], [0, 2])}      # target_layers, context_layers


def write_parity(name: str, path: Path):
    """Reference tensors in FP32 from the stored BF16 weights, on a clip of the release."""
    target = Target(name, dtype=mx.float32)
    draft = load(path, dtype=mx.float32)
    repo, revision = TARGETS[name]
    d = snapshot_download(repo, revision=revision, allow_patterns=["tests/*"])
    clip = d + "/tests/audio/en_us-1671__row_000110.wav"
    mel, n = features([sf.read(clip, dtype="float32")[0]])
    enc, lengths, _ = target.encoder(mel, n)
    enc = target.decoder.encoder_bridge(enc)[:, : lengths[0].item()]
    prompt = target.prompt("en", "verbatim")
    ids = greedy(target, enc, lengths, mx.array([prompt]))[0]
    dec, layers, out = target.decoder, draft.config["target_layers"], {}
    cross = dec.cross(enc)
    for case, count in (("first", 1), ("middle", len(ids) // 2)):
        seq = prompt + ids[: count - 1]
        outputs = []
        dec(mx.array([seq]), cross, None, outputs=outputs)
        a, p, context = ids[count - 1], len(seq), draft.context_kv(draft.features(outputs))
        prop, z, logits = draft_pass(target, draft, a, p, context, cross, draft.config["num_proposals"])
        order = mx.argsort(-logits[0], axis=-1)[:, : draft.config["selector"]["top_k"]]
        t = {
            "anchor_id": mx.array([a]), "anchor_position": mx.array([p]),
            "anchor_embed": dec.embedding(mx.array([a]))[0], "hidden": z[0],
            "candidate_ids": order.astype(mx.int32),
            "candidate_logits": mx.take_along_axis(logits[0], order, axis=-1),
            "proposal": prop[0].astype(mx.int32),
        }
        for i, m in enumerate(draft.config["context_layers"]):
            t[f"target_output.{i}"] = outputs[m][0]
        for j, m in enumerate(layers):
            t[f"self_k.{j}"], t[f"self_v.{j}"] = (x[0] for x in context[j])
            t[f"cross_k.{j}"], t[f"cross_v.{j}"] = (x[0] for x in cross[m])
        out |= {f"{case}.{k}": mx.contiguous(v) for k, v in t.items()}
    mx.save_safetensors(str(path / "parity.safetensors"), out)


def fixture(name: str, path: Path):
    mx.random.seed(0)
    config = json.loads((Target(name, encoder=False).dir / "config.json").read_text())
    draft = Draft(default_config(name, config, *FIXTURE_LAYERS[name]))
    draft.warm_start(Target(name, encoder=False).decoder)
    draft.selector.next_embed = mx.random.normal(draft.selector.next_embed.shape) * 0.1
    save(draft, path)
    write_parity(name, path)


def main():
    if sys.argv[1:2] == ["fixture"]:
        for name in TARGETS:
            fixture(name, Path("outputs/fixtures") / name)
    elif sys.argv[1:2] == ["checkpoint"]:
        name, ckpt, out = sys.argv[2:5]
        save(load(Path(ckpt)), Path(out))
        write_parity(name, Path(out))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
