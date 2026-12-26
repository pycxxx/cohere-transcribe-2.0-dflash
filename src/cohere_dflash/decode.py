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
    hs, cache = dec(mx.array([prompt]), cross, None)
    p = len(prompt)
    h = hs[:, -1]
    a = mx.argmax(dec.logits(h), axis=-1).item()
    out, accepts = [a], []
    while a != EOS and len(out) < max_new:
        if propose is not None:
            d = propose(out, slots)
        else:
            d = draft_pass(target, draft, a, p, h, cache, cross, slots)[0][0].tolist()
        hs, cache = dec(mx.array([[a, *d]]), cross, None, cache)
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
        h, a, p = hs[:, n], t[n], p + n + 1
        cache = [(k[:, :, :p], v[:, :, :p]) for k, v in cache]
        if new[-1] == EOS:
            break
    return out, accepts


def draft_pass(target, draft, a, p, h, cache, cross, slots):
    dec, layers = target.decoder, draft.config["target_layers"]
    anchor = mx.array([a])
    z = draft.hidden(h, dec.embedding(anchor), mx.array([p]), [cache[m] for m in layers],
                     [cross[m] for m in layers], mx.ones((1, 1, 1, p), mx.bool_), None, slots)
    logits = dec.logits(z)
    return draft.select(z, logits, anchor), z, logits
