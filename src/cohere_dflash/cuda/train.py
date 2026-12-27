"""`train.py` on an NVIDIA GPU: `python -m cohere_dflash.cuda.train TARGET RUN_DIR --layers 3,7 --steps N`.

The same loss, schedule, batches and anchors. A run resumes from RUN_DIR/last when it exists. Checkpoints are
FP32 with the MLX names; `python -m cohere_dflash.export checkpoint` turns one into a published draft.
"""

import argparse
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint as recompute

from ..accept import ratio, walk
from ..dataset import MODES, Features
from .model import Draft, Target, cross_mask, default_config, load, past, save

CLIPS = 4       # whose logits are in memory at once
ROWS = 1024     # the same in a test, in blocks


def to_device(arrays, device, dtype):
    q, s, frames, ids, counts, plen = arrays
    bridged = (torch.from_numpy(q).to(device).float() * torch.from_numpy(s).to(device)).to(dtype)
    return bridged, torch.from_numpy(frames).to(device), torch.from_numpy(ids).long().to(device), counts, plen


@torch.no_grad()
def prepare(target, draft, loaded, rng, blocks, slots):
    """Run the target once over a batch and pick `blocks` anchors per clip."""
    bridged, lengths, ids, counts, plen = loaded
    dec, dev, (b, width) = target.decoder, ids.device, ids.shape
    cross, cm = dec.cross(bridged), cross_mask(lengths, bridged.shape[1])
    outputs = []
    hs, cache = dec(ids, cross, cm, outputs)
    # An anchor is any generated token but EOS.
    pos = plen + np.stack([rng.integers(0, max(1, c - 1), blocks) for c in counts])
    at = pos[..., None] + 1 + np.arange(slots)
    valid = torch.from_numpy(at < (plen + counts)[:, None, None]).to(dev).float()
    at, pos = torch.from_numpy(np.minimum(at, width - 1)).to(dev), torch.from_numpy(pos).to(dev)
    rows = torch.arange(b, device=dev)[:, None]
    anchors = ids[rows, pos]
    return (hs[rows, pos - 1].float(), dec.embedding(anchors).float(), pos, past(draft, cache, outputs),
            [cross[m] for m in draft.config["target_layers"]], cm, anchors, ids[rows[..., None], at], valid,
            dec.embedding.weight)


def loss_fn(draft, ctx, decay):
    h, emb, pos, self_kv, cross_kv, cm, anchors, labels, valid, table = ctx
    slots = labels.shape[-1]
    z = draft.hidden_packed(h, emb, pos, self_kv, cross_kv, cm, slots)
    prev = torch.cat([anchors[..., None], labels[..., :-1]], -1)
    w = valid * torch.exp(-torch.arange(slots, device=z.device) / decay)

    def part(z, prev, labels, valid, w):
        def ce(x):
            return (F.cross_entropy(x.float().flatten(0, -2), labels.flatten(), reduction="none") * w.flatten()).sum()

        base = full = F.linear(z, table)
        if draft.options["selector"]:
            sel = draft.selector
            full = base + F.linear(sel.prev_embed[prev] * sel.gate_proj(z), sel.next_embed)
        hits = ((full.argmax(-1) == labels) * valid).sum((0, 1))
        return ce(full) + (0.3 * ce(base) if draft.options["selector"] else 0), hits.detach()

    # Logits over the vocabulary are the largest arrays, so a few clips at a time, made again for the gradient.
    parts = [recompute(part, *x, use_reentrant=False, preserve_rng_state=False)
             for x in zip(*(v.split(CLIPS) for v in (z, prev, labels, valid, w)))]
    loss, hits = (sum(x) for x in zip(*parts))
    return loss / w.sum().clamp_min(1), hits / valid.sum((0, 1)).clamp_min(1)


@torch.no_grad()
def evaluate(target, draft, data, blocks=48, slots=None):
    """{(pack, lang, mode): [tokens, passes]}, as `evaluate.evaluate`."""
    slots = slots or draft.config["num_proposals"]
    layers, dec = draft.config["target_layers"], target.decoder
    total, order = defaultdict(lambda: [0, 0]), sorted(range(len(data.items)), key=lambda i: data.items[i][0]["frames"])
    for s in range(0, len(order), 24):
        for mode in MODES:
            batch = [(i, mode) for i in order[s : s + 24]]
            bridged, lengths, ids, counts, plen = to_device(data.arrays(batch), target.device, target.dtype)
            cross, cm = dec.cross(bridged), cross_mask(lengths, bridged.shape[1])
            outputs = []
            hs, cache = dec(ids, cross, cm, outputs)
            seen = past(draft, cache, outputs)
            if draft.options["context_layers"]:
                seen = seen.float()
            parts, longest = [], int(counts.max())
            for a in range(0, longest, blocks):
                pos = plen + torch.arange(a, min(a + blocks, longest), device=ids.device)
                anchors = ids[:, pos]
                z = draft.hidden_packed(hs[:, pos - 1].float(), dec.embedding(anchors).float(),
                                        pos.expand(len(batch), -1), seen,
                                        [cross[m] for m in layers], cm, slots).flatten(0, 1)
                chosen = [draft.select(y, dec.logits(y), t)
                          for y, t in zip(z.split(ROWS), anchors.flatten().split(ROWS))]
                parts.append(torch.cat(chosen).reshape(len(batch), -1, slots))
            for (i, _), p in zip(batch, torch.cat(parts, 1).cpu().numpy()):
                r = data.items[i][0]
                w, e = walk(r["tokens"][mode], p), total[r["pack"], r["lang"], mode]
                e[0] += sum(w)
                e[1] += len(w)
    return total


def main():
    a = argparse.ArgumentParser()
    a.add_argument("target")
    a.add_argument("run", type=Path)
    a.add_argument("--layers", default="3,7")
    a.add_argument("--slots", type=int, default=15)
    a.add_argument("--rank", type=int, default=128)
    a.add_argument("--steps", type=int, default=20000)
    a.add_argument("--lr", type=float, default=6e-4)
    a.add_argument("--warmup", type=int, default=200)
    a.add_argument("--blocks", type=int, default=16)
    a.add_argument("--frames", type=int, default=5000)
    a.add_argument("--decay", type=float, default=10.0, help="slot s weighs exp(-s / decay)")
    a.add_argument("--wd", type=float, default=0.01)
    a.add_argument("--eval-every", type=int, default=1000)
    a.add_argument("--log-every", type=int, default=100)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--conv", action="store_true")
    a.add_argument("--context", help="target layers whose outputs are fused, instead of their K/V")
    a.add_argument("--no-cross", action="store_true", help="the draft does not see the encoder's output")
    a.add_argument("--dflash", type=int, choices=(1, 2), help="z-lab's design: a masked, bidirectional block and fused "
                   "context; 1 has no selector, 2 adds the convolution")
    a.add_argument("--init", type=Path, help="start from this draft instead of the target's layers")
    a = a.parse_args()

    torch.manual_seed(a.seed)
    target = Target(a.target, encoder=False)
    layers = [int(x) for x in a.layers.split(",")]
    if a.init:
        draft = load(a.init)
        assert draft.config["target_layers"] == layers
    else:
        options = {"conv": a.conv, "cross": not a.no_cross,
                   "context_layers": a.context and [int(x) for x in a.context.split(",")]}
        if a.dflash:
            options |= {"masked": True, "bidirectional": True, "conv": a.dflash == 2, "selector": a.dflash == 2}
            assert a.context
        plain = not (a.conv or a.context or a.no_cross)
        draft = Draft(default_config(a.target, target.config, layers, a.slots, a.rank, **({} if plain else options)))
        draft.warm_start(target.decoder)
    draft.to(target.device)
    data, dev = Features(a.target, "train"), Features(a.target, "dev")
    opt = torch.optim.AdamW(draft.parameters(), lr=a.lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=a.wd, fused=True)

    def lr(step):
        if step < a.warmup:
            return 1e-7 + (a.lr - 1e-7) * step / a.warmup
        t = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
        return a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t)))

    a.run.mkdir(parents=True, exist_ok=True)
    (a.run / "args.json").write_text(json.dumps(vars(a) | {"clips": len(data.items)}, default=str, indent=1))
    step, best, last = 0, 0.0, a.run / "last"
    if (last / "state.pt").exists():
        st = torch.load(last / "state.pt", map_location="cpu", weights_only=True)
        step, best = st["step"], st["best"]
        draft.load_state_dict(load_file(last / "model.safetensors"))
        opt.load_state_dict(st["opt"])
        del st
        print("resumed at", step, flush=True)
    log = open(a.run / "log.txt", "a")

    def say(*x):
        print(*x, flush=True)
        print(*x, file=log, flush=True)

    def checkpoint():
        tmp = a.run / "last.tmp"
        save(draft, tmp, torch.float32)
        torch.save({"step": step, "best": best, "opt": opt.state_dict()}, tmp / "state.pt")
        last.mkdir(exist_ok=True)
        for f in ("model.safetensors", "config.json", "state.pt"):
            (tmp / f).replace(last / f)

    def stream():
        """(batch number, arrays), skipping what a resumed run has seen."""
        n, epoch = 0, 0
        while True:
            for batch in data.batches(epoch + 1000 * a.seed, a.frames):
                n += 1
                if n > step:
                    yield n, epoch, batch
            epoch += 1

    say(sum(p.numel() for p in draft.parameters()), "parameters,", len(data.items), "clips")
    sums, seen, start, src = [], 0, time.time(), stream()
    with ThreadPoolExecutor(4) as pool:
        def submit():
            n, epoch, batch = next(src)
            return n, epoch, len(batch), pool.submit(data.arrays, batch)

        first = step
        queue = [submit() for _ in range(min(8, a.steps - step))]
        while queue:
            n, epoch, size, job = queue.pop(0)
            if first + 8 < a.steps and n + 8 <= a.steps:
                queue.append(submit())
            ctx = prepare(target, draft, to_device(job.result(), target.device, target.dtype),
                          np.random.default_rng((a.seed, n) if a.seed else n), a.blocks, a.slots)
            for g in opt.param_groups:
                g["lr"] = lr(step)
            with torch.autocast(target.device, torch.bfloat16):
                loss, hit = loss_fn(draft, ctx, a.decay)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
            opt.step()
            step, seen = n, seen + size
            sums.append((loss.detach(), hit, gnorm))
            if step % a.log_every == 0:
                x, h, g = (torch.stack(v).float().mean(0) for v in zip(*sums))
                if not math.isfinite(x.item()):
                    raise SystemExit(f"loss is not finite before step {step}")
                dt = time.time() - start
                say(f"step {step} epoch {epoch} loss {x.item():.3f} gnorm {g.item():.2f} hit@slot "
                    + " ".join(f"{h[i].item():.2f}" for i in range(0, a.slots, 2))
                    + f" | {seen / dt:.0f} clips/s {dt / len(sums) * 1000:.0f} ms/step "
                    f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
                sums, seen, start = [], 0, time.time()
            if step % a.eval_every == 0 or step == a.steps:
                accept = ratio(evaluate(target, draft, dev))
                say(f"step {step} dev accept {accept:.3f}")
                if accept > best:
                    best = accept
                    save(draft, a.run / "best", torch.float32)
                checkpoint()
                start = time.time()
    say("done, best dev accept", round(best, 3))


if __name__ == "__main__":
    main()
