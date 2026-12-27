"""Speculative decoding of one clip, exactly as `docs/draft-format.md` describes."""

import mlx.core as mx

from .target import EOS


def speculate(target, draft, bridged, prompt, max_new=448, slots=None, propose=None):
    """bridged: [1, T, D], no padding. Returns (tokens, tokens committed by each verification pass).

    `propose(output, count)` replaces the draft when given (the CTC baseline uses it).
    """
    dec = target.decoder
    cross = dec.cross(bridged)
    slots = slots or draft.config["num_proposals"]
    outputs = []
    hs, cache = dec(mx.array([prompt]), cross, None, outputs=outputs)
    context = draft.context_kv(draft.features(outputs))
    p = len(prompt)
    a = mx.argmax(dec.logits(hs[:, -1]), axis=-1).item()
    out, accepts = [a], []
    while a != EOS and len(out) < max_new:
        if propose is not None:
            d = propose(out, slots)
        else:
            d = draft_pass(target, draft, a, p, context, cross, slots)[0][0].tolist()
        outputs = []
        hs, cache = dec(mx.array([[a, *d]]), cross, None, cache, outputs)
        t = mx.argmax(dec.logits(hs), axis=-1)[0].tolist()
        n = 0
        while n < len(d) and d[n] == t[n]:
            n += 1
        new = t[: n + 1]
        if EOS in new:
            new = new[: new.index(EOS) + 1]
        new = new[: max_new - len(out)]
        out += new
        accepts.append(len(new))
        rows = draft.context_kv(draft.features(outputs)[:, : n + 1], p)
        context = [tuple(mx.concatenate(x, axis=2) for x in zip(*kv)) for kv in zip(context, rows)]
        a, p = t[n], p + n + 1
        cache = [(k[:, :, :p], v[:, :, :p]) for k, v in cache]
        if new[-1] == EOS:
            break
    return out, accepts


def draft_pass(target, draft, a, p, context, cross, slots):
    """Proposals after anchor `a` at position `p`; context: the draft's own K/V of the p tokens before it."""
    dec = target.decoder
    anchor = mx.array([a])
    z = draft.hidden(dec.embedding(anchor), p, context, [cross[m] for m in draft.config["target_layers"]], slots)
    logits = dec.logits(z)
    return draft.select(z, logits, anchor), z, logits
