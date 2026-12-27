"""The draft model. `docs/draft-format.md` is the contract; keep the two in step."""

import json
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .target import TARGETS, DecoderLayer, RMSNorm, heads, rope

FORMAT_VERSION = 2
MASK = 254      # <|spltoken33|>, which the target never uses
GROUP = 16      # channels that share a dynamic coefficient


def default_config(name: str, target_config: dict, target_layers: list[int], context_layers: list[int],
                   num_proposals: int = 15, rank: int = 256) -> dict:
    repo, revision = TARGETS[name]
    d = target_config["decoder_config"]
    return {
        "model_type": "cohere_asr_v2_dflash",
        "format_version": FORMAT_VERSION,
        "target": {"repo": repo, "revision": revision, "model_type": "cohere_asr_v2",
                   "num_hidden_layers": d["num_hidden_layers"]},
        "target_layers": target_layers,
        "context_layers": context_layers,
        "num_hidden_layers": len(target_layers),
        "num_proposals": num_proposals,
        "hidden_size": d["hidden_size"],
        "num_attention_heads": d["num_attention_heads"],
        "num_key_value_heads": d["num_key_value_heads"],
        "head_dim": d["head_dim"],
        "intermediate_size": d["intermediate_size"],
        "hidden_act": "silu",
        "rms_norm_eps": d["rms_norm_eps"],
        "rope_theta": d["rope_parameters"]["rope_theta"],
        "vocab_size": d["vocab_size"],
        "eos_token_id": 3,
        "conv": {"taps": 2, "group": GROUP},
        "selector": {"top_k": 16, "rank": rank},
        "dtype": "bfloat16",
    }


class Selector(nn.Module):
    def __init__(self, vocab: int, dims: int, rank: int):
        super().__init__()
        self.prev_embed = mx.random.normal((vocab, rank)) * rank**-0.5
        self.next_embed = mx.zeros((vocab, rank))
        self.gate_proj = nn.Linear(dims, rank, bias=False)

    def bias(self, prev, z, cand):
        """The score added to each candidate: prev [...], z [..., D], cand [..., C]."""
        g = self.prev_embed[prev] * self.gate_proj(z)
        return (self.next_embed[cand] * g[..., None, :]).sum(-1)


class Conv(nn.Module):
    """DFlash 2's two-tap dynamic depthwise convolution around one sublayer.

    Stage 0 acts on the sublayer's normed input, stage 1 on its output before the residual. Both take their
    coefficients from the normed input: a base weight per channel and a linear correction per 16 channels.
    """

    def __init__(self, dims: int):
        super().__init__()
        self.base_kernel = mx.stack([mx.ones((2, dims)), mx.zeros((2, dims))], axis=1)     # [stage, tap, D]
        self.kernel_projection = nn.Linear(dims, 4 * dims // GROUP, bias=False)
        self.kernel_projection.weight = mx.zeros_like(self.kernel_projection.weight)

    def dynamic(self, y):
        return self.kernel_projection(y).reshape(*y.shape[:-1], 2, 2, -1)

    def __call__(self, x, dynamic, stage: int):
        """x: [..., rows, D]; a block's first row has no row before it."""
        before = mx.concatenate([mx.zeros_like(x[..., :1, :]), x[..., :-1, :]], axis=-2)
        k = mx.repeat(dynamic[..., stage, :, :], GROUP, axis=-1) + self.base_kernel[stage]
        return x * k[..., 0, :] + before * k[..., 1, :]


class Draft(nn.Module):
    """DFlash 2 with cross-attention: a block is the anchor's row and one mask token's row per proposal."""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        d, eps, s = config["hidden_size"], config["rms_norm_eps"], config["selector"]
        self.mask_embed = mx.zeros(d)
        self.fc = nn.Linear(d * len(config["context_layers"]), d, bias=False)
        self.hidden_norm = RMSNorm(d, eps)
        self.layers = [DecoderLayer(config, cross_kv=False) for _ in config["target_layers"]]
        self.convs = [{n: Conv(d) for n in ("self", "cross", "ffn")} for _ in self.layers]
        self.final_norm = RMSNorm(d, eps)
        self.selector = Selector(config["vocab_size"], d, s["rank"])
        self.freeze(recurse=False, keys="mask_embed")

    def warm_start(self, decoder):
        """Start as the target's own layers."""
        d, ms = self.config["hidden_size"], self.config["target_layers"]
        self.mask_embed = decoder.embedding.weight[MASK].astype(mx.float32)
        for mine, m in zip(self.layers, ms):
            theirs = dict(tree_flatten(decoder.layers[m].parameters()))
            mine.load_weights([(k, theirs[k].astype(mx.float32)) for k, _ in tree_flatten(mine.parameters())])
        self.final_norm.weight = decoder.final_norm.weight.astype(mx.float32)
        # Target layer m reads K/V from its input, the output of layer m - 1, through its self_norm.
        self.hidden_norm.weight = sum(decoder.layers[m].self_norm.weight.astype(mx.float32) for m in ms) / len(ms)
        self.fc.weight = mx.concatenate([mx.eye(d) * float(m + 1 in ms) for m in self.config["context_layers"]], axis=1)

    def features(self, outputs):
        """The target layers' outputs that the context reads, side by side."""
        return mx.concatenate([outputs[m] for m in self.config["context_layers"]], axis=-1)

    def context_kv(self, features, offset=0):
        """Each layer's own K/V of committed tokens: target rows [B, P, n D], the first at position `offset`."""
        c, out = self.hidden_norm(self.fc(features)), []
        for layer in self.layers:
            a = layer.self_attention
            k = rope(a.k_norm(heads(a.k_proj(c), a.kv)).transpose(0, 2, 1, 3), offset)
            out.append((k, heads(a.v_proj(c), a.kv).transpose(0, 2, 1, 3)))
        return out

    def start(self, anchor_embed, slots):
        """The block's input rows [..., 1 + slots, D] for anchor_embed [..., D]."""
        d = anchor_embed.shape[-1]
        mask = mx.broadcast_to(self.mask_embed.astype(anchor_embed.dtype), (*anchor_embed.shape[:-1], slots, d))
        return mx.concatenate([anchor_embed[..., None, :], mask], axis=-2)

    def around(self, j, name, y, f, block):
        """Sublayer f of normed input y, between the two convolution stages."""
        conv, shape = self.convs[j][name], y.shape
        y = y.reshape(block)
        k = conv.dynamic(y)
        return conv(f(conv(y, k, 0).reshape(shape)).reshape(block), k, 1).reshape(shape)

    def run(self, x, attend, self_kv, cross_kv, mask, cross_mask, block):
        """The layers over rows x, which are blocks of shape `block`."""
        def attention(y, a, pk, pv):
            q, k, v = attend(a, y)
            k = mx.concatenate([pk.astype(k.dtype), k], axis=2)
            v = mx.concatenate([pv.astype(v.dtype), v], axis=2)
            return a.attend(q, k, v, mask)

        for j, (layer, (pk, pv), (ck, cv)) in enumerate(zip(self.layers, self_kv, cross_kv)):
            x = x + self.around(j, "self", layer.self_norm(x),
                                partial(attention, a=layer.self_attention, pk=pk, pv=pv), block)
            x = x + self.around(j, "cross", layer.cross_norm(x),
                                partial(layer.cross_attention, k=ck, v=cv, mask=cross_mask), block)
            x = x + self.around(j, "ffn", layer.ffn_norm(x), layer.ffn, block)
        return self.final_norm(x)

    def hidden(self, anchor_embed, position: int, self_kv, cross_kv, slots: int):
        """One block after `position` committed tokens, whose `context_kv` is self_kv; the reference pass.

        anchor_embed: [1, D]. Returns the proposals' hidden states after the final norm, [1, slots, D].
        """
        x = self.start(anchor_embed, slots)
        at = mx.array([position])
        return self.run(x, lambda a, y: a.qkv(y, at), self_kv, cross_kv, None, None, x.shape)[:, 1:]

    def hidden_packed(self, anchor_embed, positions, self_kv, cross_kv, cross_mask, slots: int):
        """`hidden` for N blocks of each of B clips that share the clip's K/V, as training needs.

        anchor_embed: [B, N, D]; positions: [B, N]; self_kv[j]: [B, G, P, hd], where a block sees only
        the rows before its anchor. Returns [B, N, slots, D].
        """
        x = self.start(anchor_embed, slots)
        block = b, n, rows, d = x.shape
        past = mx.arange(self_kv[0][0].shape[2])[None, None] < positions[..., None]
        i = mx.arange(n * rows) // rows
        mask = mx.concatenate([mx.repeat(past, rows, axis=1),
                               mx.broadcast_to(i[:, None] == i[None], (b, n * rows, n * rows))], axis=-1)[:, None]

        def attend(a, y):
            # RoPE counts from each block's anchor, so rotate block by block.
            qkv = a.qkv(y.reshape(b * n, rows, d), positions.reshape(-1))
            return (z.reshape(b, n, z.shape[1], rows, -1).transpose(0, 2, 1, 3, 4)
                    .reshape(b, z.shape[1], n * rows, -1) for z in qkv)

        z = self.run(x.reshape(b, n * rows, d), attend, self_kv, cross_kv, mask, cross_mask, block)
        return z.reshape(block)[:, :, 1:]

    def select(self, z, logits, anchor):
        """Greedy path through the top candidates. z [N, S, D], logits [N, S, V], anchor [N] -> [N, S]."""
        c = self.config["selector"]["top_k"]
        cand = mx.argpartition(-logits, c - 1, axis=-1)[..., :c]
        base = mx.take_along_axis(logits, cand, axis=-1)
        prev, out = anchor, []
        for s in range(z.shape[1]):
            score = base[:, s] + self.selector.bias(prev, z[:, s], cand[:, s])
            prev = mx.take_along_axis(cand[:, s], mx.argmax(score, axis=-1)[:, None], axis=-1)[:, 0]
            out.append(prev)
        return mx.stack(out, axis=1)


def save(draft: Draft, path: Path, dtype=mx.bfloat16):
    path.mkdir(parents=True, exist_ok=True)
    weights = {k: v.astype(dtype) for k, v in tree_flatten(draft.parameters())}
    mx.save_safetensors(str(path / "model.safetensors"), weights, metadata={"format": "mlx"})
    (path / "config.json").write_text(json.dumps(draft.config, indent=2) + "\n")


def load(path: Path, dtype=None) -> Draft:
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    if config["format_version"] != FORMAT_VERSION:
        raise ValueError(f"format_version {config['format_version']}, expected {FORMAT_VERSION}")
    draft = Draft(config)
    weights = mx.load(str(path / "model.safetensors"))
    draft.load_weights([(k, v if dtype is None else v.astype(dtype)) for k, v in weights.items()])
    return draft
