# Draft format, version 1

A draft proposes up to `K = num_proposals` tokens in one forward pass; the target
verifies them in one pass. The draft is a few of the target's own kind of decoder
layers. It has **no context pass**: its self-attention reads K/V the target has
already cached, and its cross-attention reads the target's cached cross K/V.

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
| `format_version` | `1`; refuse any other |
| `target.repo`, `target.revision` | The target checkpoint the draft was trained on |
| `target.model_type`, `target.num_hidden_layers` | `cohere_asr_v2`; 8 for the 2B, 4 for Nano. Refuse a target that differs |
| `target_layers` | One 0-based target decoder layer `m[j]` per draft layer `j`: the layer whose K/V it reads |
| `num_hidden_layers` | `L`, the number of draft layers, `len(target_layers)` |
| `num_proposals` | `K`, the most tokens one draft pass proposes. An engine may use fewer (below) |
| `hidden_size` D, `num_attention_heads` H, `num_key_value_heads` G, `head_dim` d, `intermediate_size` F, `rms_norm_eps`, `rope_theta`, `vocab_size` V | Equal to the target decoder's: 1024, 8, 4, 128, 3072, 2.44140625e-10, 10000, 16384 |
| `eos_token_id` | 3 |
| `selector.top_k` C, `selector.rank` R | Candidates per slot, and the width of the selector |

`L` and `target_layers` differ between drafts; an engine should read them, not
assume them.

## Tensors

Matrices are stored `[outputs, inputs]`, as in the target checkpoint. No tensor has a bias.

| Name | Shape |
| --- | --- |
| `slot_embed` | `[K, D]` |
| `context_proj.weight` | `[D, 2D]` |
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
| `final_norm.weight` | `[D]` |
| `selector.prev_embed`, `selector.next_embed` | `[V, R]` |
| `selector.gate_proj.weight` | `[R, D]` |

Shared with the target and not stored: the token embedding `E` (`[V, D]`,
unscaled), which is also the output head.

## Draft pass

State when a draft pass starts:

- `a`: the **anchor**, the last committed token. The target has not consumed it.
- `p`: the anchor's position; the target's self K/V cover positions `0 .. p-1`,
  the prompt included.
- `h`: the target's hidden state at position `p-1` **after its final norm**, the
  vector whose logits produced `a`.

`rms(x, w) = w * x / sqrt(mean(x^2) + rms_norm_eps)`, as in the target. For slots
`s = 0 .. S-1`, `S <= K`:

```
c    = context_proj @ concat(h, E[a])          # one row, shared by the slots
x[s] = c + slot_embed[s]
for j in 0 .. L-1:                             # m = target_layers[j]
    y    = rms(x, self_norm)
    q, k = rope(rms(q_proj y, q_norm)), rope(rms(k_proj y, k_norm))   # slot s is at position p + s
    v    = v_proj y
    K, V = concat(target self K/V of layer m at 0 .. p-1, own k, v)
    x   += o_proj attention(q, K, V)           # slot s sees all p target rows and own rows 0 .. s
    y    = rms(x, cross_norm)
    q    = rms(q_proj y, q_norm)               # no RoPE
    x   += o_proj attention(q, target cross K/V of layer m)           # every valid encoder frame
    y    = rms(x, ffn_norm)
    x   += down_proj(silu(gate_proj y) * up_proj y)
z[s]      = rms(x[s], final_norm)
logits[s] = E @ z[s]
```

QK norm is per head over `d`; RoPE is the target's (rotate-half, `rope_theta`),
applied after QK norm; attention is scaled by `d^-0.5`; `G` K/V heads each serve
`H / G` consecutive query heads. The target's cached keys are the ones the target
itself uses: normed and rotated for self-attention, normed for cross-attention.

The slots are causal, so slot `s` never depends on later slots. Running fewer
slots gives exactly the first rows of the full pass, and an engine is free to
choose `S <= K` per pass.

### Selector

Slot `s` proposes the token for position `p + 1 + s`. The slots' logits are
independent of one another; the selector then walks them in order:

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
prefill the target with the prompt (P tokens, positions 0 .. P-1)
a = argmax(logits at P-1);  h = final-normed hidden state at P-1;  p = P
output = [a]
while a != EOS and len(output) < limit:
    d[0 .. S-1] = draft pass (a, p, h)
    run the target on [a, d[0], .., d[S-1]] at positions p .. p+S, appending K/V
    t[i] = argmax of the target's logits at row i, i = 0 .. S
    n = the largest count with d[i] == t[i] for every i < n
    new = t[0 .. n]                            # n accepted tokens and one of the target's
    cut new after the first EOS, and at the limit; append it to output
    keep the target's K/V for positions 0 .. p+n; drop the rest
    h = the target's final-normed hidden state at row n;  a = t[n];  p = p + n + 1
```

- The first draft pass needs nothing special: the prefill supplies `h` and `a`.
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
| `target_hidden`, `anchor_embed` | `[D]` | `h`, `E[a]` |
| `self_k.{j}`, `self_v.{j}` | `[G, p, d]` | Target K/V that draft layer `j` reads |
| `cross_k.{j}`, `cross_v.{j}` | `[H, T, d]` | The same for cross-attention; all `T` frames are valid |
| `hidden` | `[K, D]` | `z` |
| `candidate_ids`, `candidate_logits` | `[K, C]` I32, FP32 | In descending order of logit |
| `proposal` | `[K]` I32 | The selector's path |

Compare `hidden` and `candidate_logits` with a relative tolerance fit for the
engine's precision, and `proposal` exactly when running in FP32.

## Fixtures

`outputs/fixtures/{2b,nano}` hold drafts in this format that were never trained:
warm-started from the target's layers, with random selector weights. They exercise
every tensor but propose poorly. Create them with
`uv run python -m cohere_dflash.export fixture`.
