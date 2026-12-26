"""The draft model. `docs/draft-format.md` is the contract; keep the two in step."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .target import TARGETS, DecoderLayer, RMSNorm

FORMAT_VERSION = 1


def default_config(name: str, target_config: dict, target_layers: list[int], num_proposals: int = 15,
                   selector_rank: int = 128) -> dict:
    repo, revision = TARGETS[name]
    d = target_config["decoder_config"]
    return {
        "model_type": "cohere_asr_v2_dflash",
        "format_version": FORMAT_VERSION,
        "target": {"repo": repo, "revision": revision, "model_type": "cohere_asr_v2",
                   "num_hidden_layers": d["num_hidden_layers"]},
        "target_layers": target_layers,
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
        "selector": {"top_k": 16, "rank": selector_rank},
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


class Draft(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        d, k = config["hidden_size"], config["num_proposals"]
        self.slot_embed = mx.zeros((k, d))
        self.context_proj = nn.Linear(2 * d, d, bias=False)
        self.layers = [DecoderLayer(config, cross_kv=False) for _ in config["target_layers"]]
        self.final_norm = RMSNorm(d, config["rms_norm_eps"])
        s = config["selector"]
        self.selector = Selector(config["vocab_size"], d, s["rank"])

    def warm_start(self, decoder):
        """Start as the target's own layers, with the anchor's embedding as every slot's input."""
        d = self.config["hidden_size"]
        self.context_proj.weight = mx.concatenate([mx.zeros((d, d)), mx.eye(d)], axis=1)
        self.slot_embed = mx.random.normal(self.slot_embed.shape) * 1e-3
        for mine, m in zip(self.layers, self.config["target_layers"]):
            theirs = dict(tree_flatten(decoder.layers[m].parameters()))
            mine.load_weights([(k, theirs[k].astype(mx.float32)) for k, _ in tree_flatten(mine.parameters())])
        self.final_norm.weight = decoder.final_norm.weight.astype(mx.float32)

    def hidden(self, h, anchor_embed, positions, self_kv, cross_kv, self_mask, cross_mask, slots: int):
        """One block per row.

        h, anchor_embed: [N, D]; positions: [N], the anchor's position; self_kv[j]: the K/V of target layer
        target_layers[j], [N, KV, P, hd]; self_mask: [N, 1, 1, P], true for positions before the anchor.
        Returns the slots' hidden states after the final norm, [N, slots, D].
        """
        x = self.context_proj(mx.concatenate([h, anchor_embed], axis=-1))[:, None] + self.slot_embed[:slots]
        n, own = x.shape[0], mx.arange(slots)[None] <= mx.arange(slots)[:, None]
        own = mx.broadcast_to(own[None, None], (n, 1, slots, slots))
        past = mx.broadcast_to(self_mask, (n, 1, slots, self_mask.shape[-1]))
        mask = mx.concatenate([past, own], axis=-1)
        for layer, (pk, pv), (ck, cv) in zip(self.layers, self_kv, cross_kv):
            q, k, v = layer.self_attention.qkv(layer.self_norm(x), positions)
            k = mx.concatenate([pk.astype(k.dtype), k], axis=2)
            v = mx.concatenate([pv.astype(v.dtype), v], axis=2)
            x = x + layer.self_attention.attend(q, k, v, mask)
            x = x + layer.cross_attention(layer.cross_norm(x), ck, cv, cross_mask)
            x = x + layer.ffn(layer.ffn_norm(x))
        return self.final_norm(x)

    def hidden_packed(self, h, anchor_embed, positions, self_kv, cross_kv, cross_mask, slots: int):
        """`hidden` for N blocks of each of B clips that share the clip's K/V, as training needs.

        h, anchor_embed: [B, N, D]; positions: [B, N]; self_kv[j]: [B, G, P, hd], where a block sees only
        the rows before its anchor. Returns [B, N, slots, D].
        """
        b, n, d = h.shape
        x = self.context_proj(mx.concatenate([h, anchor_embed], axis=-1))[:, :, None] + self.slot_embed[:slots]
        x = x.reshape(b, n * slots, d)
        p = self_kv[0][0].shape[2]
        past = mx.repeat(mx.arange(p)[None, None] < positions[..., None], slots, axis=1)
        i = mx.arange(n * slots)
        own = (i[:, None] // slots == i[None] // slots) & (i[None] <= i[:, None])
        mask = mx.concatenate([past, mx.broadcast_to(own[None], (b, *own.shape))], axis=-1)[:, None]
        for layer, (pk, pv), (ck, cv) in zip(self.layers, self_kv, cross_kv):
            # RoPE counts from each block's anchor, so rotate block by block.
            y = layer.self_norm(x).reshape(b * n, slots, d)
            q, k, v = layer.self_attention.qkv(y, positions.reshape(-1))
            q, k, v = (a.reshape(b, n, a.shape[1], slots, -1).transpose(0, 2, 1, 3, 4)
                       .reshape(b, a.shape[1], n * slots, -1) for a in (q, k, v))
            k = mx.concatenate([pk.astype(k.dtype), k], axis=2)
            v = mx.concatenate([pv.astype(v.dtype), v], axis=2)
            x = x + layer.self_attention.attend(q, k, v, mask)
            x = x + layer.cross_attention(layer.cross_norm(x), ck, cv, cross_mask)
            x = x + layer.ffn(layer.ffn_norm(x))
        return self.final_norm(x).reshape(b, n, slots, d)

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
