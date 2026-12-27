# Draft format, version 2

A draft proposes up to `K = num_proposals` tokens in one forward pass; the target
verifies them in one pass. It is [DFlash 2](https://inco.ai/blog/dflash2/) with
cross-attention: a masked block whose rows see each other, context fused from several of
the target's layers, a small dynamic convolution around every sublayer, and a selector.
The draft's layers also attend to the target's encoder output, through the cross K/V that
the target has already cached.

Version 1, which had no convolution and read the target's self-attention K/V as it was,
is in this file at commit `e64ac06`.

The reference implementation is `src/cohere_dflash/draft.py` (model) and
`src/cohere_dflash/decode.py` (the loop).

## Files

| File | Contents |
| --- | --- |
| `config.json` | The fields below |
| `model.safetensors` | The weights, all BF16 |
| `parity.safetensors` | Inputs and reference outputs, FP32 and I32 |
| `README.md` | The model card (published drafts only) |

## config.json

| Field | Meaning |
| --- | --- |
| `model_type` | `cohere_asr_v2_dflash` |
| `format_version` | `2`; refuse any other |
| `target.repo`, `target.revision` | The target checkpoint the draft was trained on |
| `target.model_type`, `target.num_hidden_layers` | `cohere_asr_v2`; 8 for the 2B, 4 for Nano. Refuse a target that differs |
| `target_layers` | One 0-based target decoder layer `m[j]` per draft layer `j`: the layer whose cross-attention K/V it reads |
| `context_layers` | The `n` target decoder layers, 0-based, whose outputs are the draft's context, in the order `fc` takes them |
| `num_hidden_layers` | `L`, the number of draft layers, `len(target_layers)` |
| `num_proposals` | `K`, the most tokens one draft pass proposes. An engine may use fewer (below) |
| `conv.taps`, `conv.group` | 2; 16, the channels that share a dynamic coefficient |
| `hidden_size` D, `num_attention_heads` H, `num_key_value_heads` G, `head_dim` d, `intermediate_size` F, `rms_norm_eps`, `rope_theta`, `vocab_size` V | Equal to the target decoder's: 1024, 8, 4, 128, 3072, 2.44140625e-10, 10000, 16384 |
| `eos_token_id` | 3 |
| `selector.top_k` C, `selector.rank` R | Candidates per slot, and the width of the selector |

`L`, `target_layers` and `context_layers` differ between drafts; an engine should read them, not
assume them.

## Tensors

Matrices are stored `[outputs, inputs]`, as in the target checkpoint. No tensor has a bias.

| Name | Shape |
| --- | --- |
| `mask_embed` | `[D]` |
| `fc.weight` | `[D, n D]` |
| `hidden_norm.weight` | `[D]` |
| `layers.{j}.self_norm.weight` | `[D]` |
| `layers.{j}.self_attention.{q_proj,o_proj}.weight` | `[D, D]` |
| `layers.{j}.self_attention.{k_proj,v_proj}.weight` | `[G d, D]` |
| `layers.{j}.self_attention.{q_norm,k_norm}.weight` | `[d]` |
| `layers.{j}.cross_norm.weight` | `[D]` |
| `layers.{j}.cross_attention.{q_proj,o_proj}.weight` | `[D, D]` |
| `layers.{j}.cross_attention.q_norm.weight` | `[d]` |
| `layers.{j}.ffn_norm.weight` | `[D]` |
| `layers.{j}.ffn.{gate_proj,up_proj}.weight` | `[F, D]` |
| `layers.{j}.ffn.down_proj.weight` | `[D, F]` |
| `convs.{j}.{self,cross,ffn}.base_kernel` | `[2, 2, D]`: stage, tap, channel |
| `convs.{j}.{self,cross,ffn}.kernel_projection.weight` | `[4 D / 16, D]` |
| `final_norm.weight` | `[D]` |
| `selector.prev_embed`, `selector.next_embed` | `[V, R]` |
| `selector.gate_proj.weight` | `[R, D]` |

Shared with the target and not stored: the token embedding `E` (`[V, D]`,
unscaled), which is also the output head.

## Context

The draft keeps self K/V of its own for every committed token before the anchor. They are
made from the target's work, in the pass that runs those tokens:

```
f    = concat(output of target layer m at the token's row, for m in context_layers)    # [n D]
c    = rms(fc @ f, hidden_norm)
K[j] = rope(rms(k_proj c, k_norm))     # with layer j's own projections, at the token's position
V[j] = v_proj c
```

The output of a target layer is the residual stream after it, before any final norm.
`rms(x, w) = w * x / sqrt(mean(x^2) + rms_norm_eps)`, as in the target.

## Draft pass

State when a draft pass starts:

- `a`: the **anchor**, the last committed token. The target has not consumed it.
- `p`: the anchor's position; the context covers positions `0 .. p-1`, the prompt included.

A pass with `S <= K` proposals has a block of `S + 1` rows, at positions `p .. p + S`:

```
x[0] = E[a];  x[1 .. S] = mask_embed
for j in 0 .. L-1:                             # m = target_layers[j]
    y    = rms(x, self_norm)
    x   += conv(j, self, y, attention over concat(K[j], own k), concat(V[j], own v))
    y    = rms(x, cross_norm)
    x   += conv(j, cross, y, attention over the target's cross K/V of layer m)
    y    = rms(x, ffn_norm)
    x   += conv(j, ffn, y, down_proj(silu(gate_proj .) * up_proj .))
z[s]      = rms(x[s + 1], final_norm)          # row 0 gives no proposal
logits[s] = E @ z[s]
```

In self-attention every row sees the whole context and **all rows of the block**, those
after it too; `q` and `k` are normed, then rotated at the row's position. Cross-attention
has a normed `q`, no RoPE, and sees every valid encoder frame. The block's own `k` and `v`
are dropped after the pass.

QK norm is per head over `d`; RoPE is the target's (rotate-half, `rope_theta`),
applied after QK norm; attention is scaled by `d^-0.5`; `G` K/V heads each serve
`H / G` consecutive query heads. The target's cached cross keys are normed already.
`o_proj` is part of both attentions above.

### Convolution

`conv(j, n, y, f)` wraps a sublayer `f`. Its coefficients come from the normed input `y`
for both stages, before any convolution:

```
g      = kernel_projection @ y[i], as [2 stages, 2 taps, D / 16], each value repeated for its 16 channels
k[s,t] = base_kernel[s, t] + g[s, t]
u[i]   = y[i] * k[0,0] + y[i-1] * k[0,1]       # stage 0, on the input
w      = f(u)
out[i] = w[i] * k[1,0] + w[i-1] * k[1,1]       # stage 1, on the output, before the residual
```

`k` is row `i`'s own in both terms, and the row before row 0 is zero.

Since rows see later ones, a pass with fewer proposals is **not** the first rows of a
longer one: choose `S` before the pass. An engine is free to choose it for every pass.

### Selector

Slot `s` proposes the token for position `p + 1 + s`. The selector walks the slots in order:

```
prev = a
for s in 0 .. S-1:
    cand  = the C tokens with the highest logits[s]
    g     = selector.prev_embed[prev] * (selector.gate_proj @ z[s])     # [R]
    score = logits[s][cand] + selector.next_embed[cand] @ g             # [C]
    prev  = proposal[s] = cand[argmax score]
```

`gate_proj @ z` is one matrix product for all slots; only the walk is sequential.
Ties go to any candidate: proposals never change the output, only the speed.

## Decoding loop

```
prefill the target with the prompt (P tokens, positions 0 .. P-1); context = that of all P rows
a = argmax(logits at P-1);  p = P
output = [a]
while a != EOS and len(output) < limit:
    d[0 .. S-1] = draft pass (a, p)
    run the target on [a, d[0], .., d[S-1]] at positions p .. p+S, appending K/V
    t[i] = argmax of the target's logits at row i, i = 0 .. S
    n = the largest count with d[i] == t[i] for every i < n
    new = t[0 .. n]                            # n accepted tokens and one of the target's
    cut new after the first EOS, and at the limit; append it to output
    keep the target's K/V for positions 0 .. p+n; drop the rest
    append the context of rows 0 .. n
    a = t[n];  p = p + n + 1
```

- The first draft pass needs nothing special: the prefill supplies the context and `a`.
- A draft may propose EOS. If EOS is among the committed tokens, decoding ends
  there and later tokens are dropped.
- Every committed token is an argmax of the target, so the output is the target's
  greedy output, up to the rounding differences between a wide and a one-row pass.
- When fewer than `S` tokens can still be committed, `S` may be cut.

**Accept length** in this repository is `n + 1` (committed tokens per
verification pass, the target's own included), averaged as tokens / passes.
The token from the prefill is not counted; EOS is.

## parity.safetensors

FP32 results from the stored BF16 weights, on a real clip and the pinned target.
Cases are prefixed `first.` (right after the prefill) and `middle.`.

| Tensor | Shape | |
| --- | --- | --- |
| `anchor_id`, `anchor_position` | `[1]` I32 | `a`, `p` |
| `anchor_embed` | `[D]` | `E[a]` |
| `target_output.{i}` | `[p, D]` | The output of target layer `context_layers[i]` |
| `self_k.{j}`, `self_v.{j}` | `[G, p, d]` | The draft layer's context K/V, made from them |
| `cross_k.{j}`, `cross_v.{j}` | `[H, T, d]` | The target's K/V that draft layer `j` reads; all `T` frames are valid |
| `hidden` | `[K, D]` | `z`, for `S = K` |
| `candidate_ids`, `candidate_logits` | `[K, C]` I32, FP32 | In descending order of logit |
| `proposal` | `[K]` I32 | The selector's path |

Compare `hidden` and `candidate_logits` with a relative tolerance fit for the
engine's precision, and `proposal` exactly when running in FP32.

## Fixtures

`outputs/fixtures/{2b,nano}` hold drafts in this format that were never trained:
warm-started from the target's layers, with random selector weights. They exercise
every tensor but propose poorly. Create them with
`uv run python -m cohere_dflash.export fixture`.
