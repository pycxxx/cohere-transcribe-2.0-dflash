"""Train a draft: `python -m cohere_dflash.train TARGET RUN_DIR --layers 1,3 --context 0,1,2,3 --steps N`.

The target is frozen; labels are its own greedy tokens. A run resumes from RUN_DIR/last when it exists.
"""

import argparse
import json
import math
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from . import gpu
from .dataset import Features
from .draft import Draft, default_config, save
from .evaluate import evaluate, ratio
from .target import Target, cross_mask


def loss_fn(draft, ctx, weight_scale):
    emb, pos, rows, cross_kv, cm, anchors, labels, valid, table = ctx
    slots = labels.shape[-1]
    z = draft.hidden_packed(emb, pos, draft.context_kv(rows), cross_kv, cm, slots)
    base = z.astype(mx.bfloat16) @ table.T
    prev = mx.concatenate([anchors[..., None], labels[..., :-1]], axis=-1)
    g = draft.selector.prev_embed[prev] * draft.selector.gate_proj(z)
    full = base + g @ draft.selector.next_embed.T
    w = valid * mx.exp(-mx.arange(slots) / weight_scale)
    norm = mx.maximum(w.sum(), 1)

    def ce(x):
        return (nn.losses.cross_entropy(x.astype(mx.float32), labels) * w).sum() / norm

    hit = ((mx.argmax(full, axis=-1) == labels) * valid).sum((0, 1)) / mx.maximum(valid.sum((0, 1)), 1)
    return ce(full) + 0.3 * ce(base), hit


def prepare(target, draft, loaded, rng, blocks, slots):
    """Run the target once over a batch and pick `blocks` anchors per clip."""
    bridged, lengths, ids, counts, plen = loaded
    dec, layers = target.decoder, draft.config["target_layers"]
    cross, cm = dec.cross(bridged), cross_mask(lengths, bridged.shape[1])
    outputs = []
    dec(ids, cross, cm, outputs=outputs)
    b, width = ids.shape
    # An anchor is any generated token but EOS.
    pick = np.stack([rng.integers(0, max(1, c - 1), blocks) for c in counts])
    pos = plen + pick
    at = pos[..., None] + 1 + np.arange(slots)
    end = (plen + counts)[:, None, None]
    valid = mx.array((at < end).astype(np.float32))
    at = mx.array(np.minimum(at, width - 1))
    pos, rows = mx.array(pos), mx.arange(b)[:, None]
    anchors = ids[rows, pos]
    labels = ids[rows[..., None], at]
    ctx = (dec.embedding(anchors), pos, draft.features(outputs), [cross[m] for m in layers], cm, anchors,
           labels, valid, dec.embedding.weight)
    return tree_map(mx.stop_gradient, ctx)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("target")
    a.add_argument("run", type=Path)
    a.add_argument("--layers", default="1,3", help="target layers the draft's start from")
    a.add_argument("--context", default="0,1,2,3", help="target layers whose outputs are its context")
    a.add_argument("--slots", type=int, default=15)
    a.add_argument("--rank", type=int, default=256)
    a.add_argument("--steps", type=int, default=4000)
    a.add_argument("--lr", type=float, default=6e-4)
    a.add_argument("--warmup", type=int, default=200)
    a.add_argument("--blocks", type=int, default=16)
    a.add_argument("--frames", type=int, default=5000)
    a.add_argument("--decay", type=float, default=10.0, help="slot s weighs exp(-s / decay)")
    a.add_argument("--wd", type=float, default=0.01)
    a.add_argument("--split", default="train")
    a.add_argument("--eval-every", type=int, default=1000)
    a.add_argument("--limit", type=int, help="train on the first N clips only")
    a.add_argument("--packs", type=lambda x: x.split(","), help="train on these packs only")
    a = a.parse_args()

    mx.random.seed(0)
    target = Target(a.target, encoder=False)
    layers, context = ([int(x) for x in y.split(",")] for y in (a.layers, a.context))
    draft = Draft(default_config(a.target, target.config, layers, context, a.slots, a.rank))
    draft.warm_start(target.decoder)
    data = Features(a.target, a.split, a.packs)
    dev = Features(a.target, "dev" if a.split == "train" else a.split)
    if a.limit:
        data.items = data.items[: a.limit]
        dev = data
    schedule = optim.join_schedules(
        [optim.linear_schedule(1e-7, a.lr, a.warmup),
         optim.cosine_decay(a.lr, max(1, a.steps - a.warmup), a.lr * 0.02)], [a.warmup])
    opt = optim.AdamW(schedule, betas=[0.9, 0.98], eps=1e-8, weight_decay=a.wd, bias_correction=True)
    opt.init(draft.trainable_parameters())
    a.run.mkdir(parents=True, exist_ok=True)
    (a.run / "args.json").write_text(json.dumps(vars(a) | {"clips": len(data.items)}, default=str, indent=1))
    step, best, last = 0, 0.0, a.run / "last"
    if (last / "state.json").exists():
        st = json.loads((last / "state.json").read_text())
        step, best = st["step"], st["best"]
        draft.load_weights(str(last / "model.safetensors"))
        opt.state = tree_unflatten(list(mx.load(str(last / "opt.safetensors")).items()))
        print("resumed at", step, flush=True)
    log = open(a.run / "log.txt", "a")

    def say(*x):
        print(*x, flush=True)
        print(*x, file=log, flush=True)

    say(sum(v.size for _, v in tree_flatten(draft.parameters())), "parameters,", len(data.items), "clips")
    state = [draft.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def update(ctx):
        (loss, hit), grads = nn.value_and_grad(draft, partial(loss_fn, weight_scale=a.decay))(draft, ctx)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(draft, grads)
        return loss, hit, gnorm

    def checkpoint():
        tmp = a.run / "last.tmp"
        save(draft, tmp, mx.float32)
        mx.save_safetensors(str(tmp / "opt.safetensors"), dict(tree_flatten(opt.state)))
        (tmp / "state.json").write_text(json.dumps({"step": step, "best": best}))
        last.mkdir(exist_ok=True)
        for f in ("model.safetensors", "config.json", "opt.safetensors", "state.json"):
            (tmp / f).replace(last / f)

    sums, seen, start = [], 0, time.time()
    seen_batches, epoch = 0, 0
    while step < a.steps:
        for batch in data.batches(epoch, a.frames):
            seen_batches += 1
            if seen_batches <= step:       # resumed: skip what the run has seen
                continue
            if step >= a.steps:
                break
            start += gpu.wait()
            rng = np.random.default_rng(seen_batches)
            ctx = prepare(target, draft, data.load(batch), rng, a.blocks, a.slots)
            loss, hit, gnorm = update(ctx)
            mx.eval(loss, hit, gnorm, state)
            step += 1
            seen += len(batch)
            sums.append((loss.item(), np.array(hit), gnorm.item()))
            if not math.isfinite(sums[-1][0]):
                raise SystemExit(f"loss is not finite at step {step}")
            if step % 100 == 0:
                dt = time.time() - start     # pauses excluded
                h = np.mean([x[1] for x in sums], axis=0)
                say(f"step {step} epoch {epoch} loss {np.mean([x[0] for x in sums]):.3f} "
                    f"gnorm {np.mean([x[2] for x in sums]):.2f} hit@slot "
                    + " ".join(f"{h[i]:.2f}" for i in range(0, a.slots, 2))
                    + f" | {seen / dt:.0f} clips/s {dt / 100 * 1000:.0f} ms/step "
                    f"{mx.get_peak_memory() / 1e9:.1f} GB")
                sums, seen, start = [], 0, time.time()
                mx.clear_cache()
            if step % a.eval_every == 0 or step == a.steps:
                accept = ratio(evaluate(target, draft, dev))
                say(f"step {step} dev accept {accept:.3f}")
                if accept > best:
                    best = accept
                    save(draft, a.run / "best", mx.float32)
                checkpoint()
                start = time.time()
        epoch += 1
    say("done, best dev accept", round(best, 3))


if __name__ == "__main__":
    main()
