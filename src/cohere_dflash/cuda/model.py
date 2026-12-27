"""The frozen target and the draft in PyTorch, for NVIDIA GPUs.

A port of `target.py` and `draft.py` with the same module names, so a draft saved here loads there.
`tests/test_cuda.py` compares the two. Nothing in this package may import MLX.
"""

import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

# Kept equal to `target.TARGETS` by tests/test_cuda.py.
TARGETS = {
    "2b": ("CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201"),
    "nano": ("CohereLabs/cohere-transcribe-2.0-nano", "d99838e261282b5198596c33d7a106ca66230ff0"),
}
EOS = 3
DEVICE = "cuda" if torch.cuda.is_available() else "mps"      # MPS only to try the pipeline out
FORMAT_VERSION = 2


class RMSNorm(nn.Module):
    def __init__(self, dims, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dims))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x.float(), self.weight.shape, self.weight.float(), self.eps).to(x.dtype)


def angles(positions, d, theta=10000.0):
    """cos and sin for `rope`, to share between layers."""
    freq = theta ** (-torch.arange(0, d, 2, device=positions.device, dtype=torch.float32) / d)
    a = positions.float()[..., None] * freq
    if a.ndim == 3:
        a = a[:, None]
    return a.cos(), a.sin()


def rope(x, positions):
    """x [B, H, T, d]; positions [T] or [B, T], or their `angles`."""
    c, s = positions if isinstance(positions, tuple) else angles(positions, x.shape[-1])
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1).to(x.dtype)


def heads(x, n):
    return x.unflatten(-1, (n, -1)).transpose(1, 2)


def attention(q, k, v, mask):
    if k.shape[1] != q.shape[1]:
        r = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
    y = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=mask)
    return y.transpose(1, 2).flatten(2)


class SwiGLU(nn.Module):
    def __init__(self, dims, inner, bias):
        super().__init__()
        self.gate_proj = nn.Linear(dims, inner, bias=bias)
        self.up_proj = nn.Linear(dims, inner, bias=bias)
        self.down_proj = nn.Linear(inner, dims, bias=bias)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Subsampler(nn.Module):
    def __init__(self, c):
        super().__init__()
        ch = c["subsampling_conv_channels"]
        self.conv0 = nn.Conv2d(1, ch, 3, 2, 1)
        self.dw = nn.ModuleList(nn.Conv2d(ch, ch, 3, 2, 1, groups=ch) for _ in range(2))
        self.pw = nn.ModuleList(nn.Conv2d(ch, ch, 1) for _ in range(2))
        self.out = nn.Linear(ch * c["num_mel_bins"] // 8, c["hidden_size"])

    def forward(self, mel, lengths):
        def mask(x, n):
            return x * (torch.arange(x.shape[2], device=x.device) < n[:, None])[:, None, :, None]

        x, n = mask(mel[:, None], lengths), (lengths - 1) // 2 + 1
        x = F.silu(mask(self.conv0(x), n))
        for dw, pw in zip(self.dw, self.pw):
            n = (n - 1) // 2 + 1
            x = F.silu(mask(pw(mask(dw(x), n)), n))
        return self.out(x.transpose(1, 2).flatten(2)), n


class EncoderBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, eps, inner, k = c["hidden_size"], c["rms_norm_eps"], c["intermediate_size"], c["conv_kernel_size"]
        self.h = c["num_attention_heads"]
        for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
            setattr(self, n, RMSNorm(d, eps))
        self.feed_forward1, self.feed_forward2 = SwiGLU(d, inner, True), SwiGLU(d, inner, True)
        self.linear_q, self.linear_k, self.linear_v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.linear_out = nn.Linear(d, d)
        self.q_norm, self.k_norm = RMSNorm(d // self.h, eps), RMSNorm(d // self.h, eps)
        self.pointwise_conv1 = nn.Linear(d, 2 * d)
        self.depthwise_conv = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.bn_scale, self.bn_shift = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d))
        self.pointwise_conv2 = nn.Linear(d, d)

    def forward(self, x, attn_mask, frame_mask, pos):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        y = self.norm_self_att(x)
        q = rope(self.q_norm(heads(self.linear_q(y), self.h)), pos)
        k = rope(self.k_norm(heads(self.linear_k(y), self.h)), pos)
        x = x + self.linear_out(attention(q, k, heads(self.linear_v(y), self.h), attn_mask))
        y = F.glu(self.pointwise_conv1(self.norm_conv(x)), -1) * frame_mask
        y = self.depthwise_conv(y.transpose(1, 2)).transpose(1, 2)
        x = x + self.pointwise_conv2(F.silu(y * self.bn_scale + self.bn_shift))
        return x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))


class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pre_encode = Subsampler(c)
        self.layers = nn.ModuleList(EncoderBlock(c) for _ in range(c["num_hidden_layers"]))
        self.final_norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])

    def forward(self, mel, lengths):
        x, n = self.pre_encode(mel, lengths)
        pos = torch.arange(x.shape[1], device=x.device)
        valid = pos < n[:, None]
        for layer in self.layers:
            x = layer(x, valid[:, None, None], valid[..., None], pos)
        return self.final_norm(x), n


class SelfAttention(nn.Module):
    def __init__(self, d, h, kv, hd, eps):
        super().__init__()
        self.h, self.kv = h, kv
        self.q_proj = nn.Linear(d, h * hd, bias=False)
        self.k_proj, self.v_proj = nn.Linear(d, kv * hd, bias=False), nn.Linear(d, kv * hd, bias=False)
        self.o_proj = nn.Linear(h * hd, d, bias=False)
        self.q_norm, self.k_norm = RMSNorm(hd, eps), RMSNorm(hd, eps)

    def qkv(self, x, positions):
        return (rope(self.q_norm(heads(self.q_proj(x), self.h)), positions),
                rope(self.k_norm(heads(self.k_proj(x), self.kv)), positions), heads(self.v_proj(x), self.kv))

    def attend(self, q, k, v, mask):
        return self.o_proj(attention(q, k, v, mask))


class CrossAttention(nn.Module):
    def __init__(self, d, h, hd, eps, kv=True):
        super().__init__()
        self.h = h
        self.q_proj, self.o_proj = nn.Linear(d, h * hd, bias=False), nn.Linear(h * hd, d, bias=False)
        self.q_norm = RMSNorm(hd, eps)
        if kv:
            self.k_proj, self.v_proj = nn.Linear(d, h * hd, bias=False), nn.Linear(d, h * hd, bias=False)
            self.k_norm = RMSNorm(hd, eps)

    def keys_values(self, enc):
        return self.k_norm(heads(self.k_proj(enc), self.h)), heads(self.v_proj(enc), self.h)

    def forward(self, x, k, v, mask):
        return self.o_proj(attention(self.q_norm(heads(self.q_proj(x), self.h)), k, v, mask))


class DecoderLayer(nn.Module):
    def __init__(self, c, cross_kv=True):
        super().__init__()
        d, h, hd, eps = c["hidden_size"], c["num_attention_heads"], c["head_dim"], c["rms_norm_eps"]
        self.self_norm = RMSNorm(d, eps)
        self.self_attention = SelfAttention(d, h, c["num_key_value_heads"], hd, eps)
        self.cross_norm = RMSNorm(d, eps)
        self.cross_attention = CrossAttention(d, h, hd, eps, cross_kv)
        self.ffn_norm = RMSNorm(d, eps)
        self.ffn = SwiGLU(d, c["intermediate_size"], False)


class Decoder(nn.Module):
    def __init__(self, c, encoder_dims):
        super().__init__()
        self.embedding = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.encoder_bridge = nn.Linear(encoder_dims, c["hidden_size"], bias=False)
        self.layers = nn.ModuleList(DecoderLayer(c) for _ in range(c["num_hidden_layers"]))
        self.final_norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])

    def cross(self, bridged):
        return [layer.cross_attention.keys_values(bridged) for layer in self.layers]

    def forward(self, ids, cross, cross_mask, outputs=None):
        """Hidden states after the final norm, and every layer's self K/V. Appends the layers' outputs to `outputs`."""
        x, pos, cache = self.embedding(ids), torch.arange(ids.shape[1], device=ids.device), []
        mask = pos[None] <= pos[:, None]
        for layer, (ck, cv) in zip(self.layers, cross):
            q, k, v = layer.self_attention.qkv(layer.self_norm(x), pos)
            cache.append((k, v))
            x = x + layer.self_attention.attend(q, k, v, mask)
            x = x + layer.cross_attention(layer.cross_norm(x), ck, cv, cross_mask)
            x = x + layer.ffn(layer.ffn_norm(x))
            if outputs is not None:
                outputs.append(x)
        return self.final_norm(x), cache

    def step(self, ids, pos, at, cache, cross, cross_mask):
        """One token a row at position `pos`, with its `angles`, written into the fixed-size `cache`."""
        x = self.embedding(ids[:, None])
        for layer, (k, v), (ck, cv) in zip(self.layers, cache, cross):
            q, k[:, :, pos : pos + 1], v[:, :, pos : pos + 1] = layer.self_attention.qkv(layer.self_norm(x), at)
            x = x + layer.self_attention.attend(q, k[:, :, : pos + 1], v[:, :, : pos + 1], None)
            x = x + layer.cross_attention(layer.cross_norm(x), ck, cv, cross_mask)
            x = x + layer.ffn(layer.ffn_norm(x))
        return self.final_norm(x[:, 0])

    def logits(self, h):
        return F.linear(h.to(self.embedding.weight.dtype), self.embedding.weight)


class Target:
    def __init__(self, name, device=DEVICE, dtype=torch.bfloat16, encoder=True):
        self.name, self.device, self.dtype = name, device, dtype
        repo, revision = TARGETS[name]
        self.dir = Path(snapshot_download(repo, revision=revision, allow_patterns=[
            "model.safetensors", "config.json", "tokenizer.json"]))
        self.config = json.loads((self.dir / "config.json").read_text())
        ec, dc = self.config["encoder_config"], self.config["decoder_config"]
        raw = load_file(self.dir / "model.safetensors")
        pre = "transf_decoder._decoder."
        self.decoder = Decoder(dc, ec["hidden_size"])
        self.decoder.load_state_dict({k[len(pre):].replace("embedding.token_embedding", "embedding"): v
                                      for k, v in raw.items() if k.startswith(pre)})
        self.decoder.to(device, dtype).eval().requires_grad_(False)
        self.encoder = None
        if encoder:
            self.encoder = Encoder(ec)
            self.encoder.load_state_dict(encoder_weights(raw))
            self.encoder.to(device, dtype).eval().requires_grad_(False)
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(self.dir / "tokenizer.json"))

    def prompt(self, language, mode):
        t = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", f"<|{mode}|>", f"<|{language or 'unklang'}|>"]
        ids = [self.tokenizer.token_to_id(x) for x in t]
        assert None not in ids, (t, ids)
        return ids


def encoder_weights(raw):
    seq = {"0": "conv0", "2": "dw.0", "3": "pw.0", "5": "dw.1", "6": "pw.1"}
    out, bn = {}, {}
    for k, v in raw.items():
        if not k.startswith("encoder."):
            continue
        k = k[len("encoder."):]
        if k.startswith("pre_encode.conv."):
            _, _, i, leaf = k.split(".")
            out[f"pre_encode.{seq[i]}.{leaf}"] = v
        elif ".batch_norm." in k:
            layer, leaf = k.split(".conv.batch_norm.")
            bn.setdefault(layer, {})[leaf] = v.float()
        elif ".conv." in k:
            out[k.replace(".conv.", ".")] = v if v.ndim != 3 or "depthwise" in k else v[..., 0]
        else:
            out[k.replace(".self_attn.", ".")] = v
    for layer, b in bn.items():
        scale = b["weight"] / torch.sqrt(b["running_var"] + 1e-5)
        out[layer + ".bn_scale"], out[layer + ".bn_shift"] = scale, b["bias"] - b["running_mean"] * scale
    return out


def cross_mask(lengths, frames):
    return (torch.arange(frames, device=lengths.device) < lengths[:, None])[:, None, None]


LOOP = 64


def looping(tail):
    """Rows whose last LOOP tokens repeat with a period of at most 16."""
    return torch.stack([(tail[:, n:] == tail[:, :-n]).all(1) for n in range(1, 17)]).any(0)


@torch.inference_mode()
def greedy(target, bridged, lengths, prompts, max_new=448):
    """Batched greedy decoding; returns token lists that end with EOS unless cut or stuck in a loop."""
    dec, p = target.decoder, prompts.shape[1]
    cross, cm = dec.cross(bridged), cross_mask(lengths, bridged.shape[1])
    h, first = dec(prompts, cross, cm)
    cache = [tuple(torch.cat([x, x.new_zeros(*x.shape[:2], max_new, x.shape[3])], 2) for x in kv) for kv in first]
    nxt = dec.logits(h[:, -1]).argmax(-1)
    out, done, stuck = [nxt], nxt == EOS, torch.zeros_like(nxt, dtype=torch.bool)
    cos, sin = angles(torch.arange(p + max_new, device=nxt.device), cache[0][0].shape[-1])
    for i in range(1, max_new):
        j = p + i - 1
        nxt = dec.logits(dec.step(nxt, j, (cos[j : j + 1], sin[j : j + 1]), cache, cross, cm)).argmax(-1)
        nxt = nxt.masked_fill(done, EOS)
        done = done | (nxt == EOS)
        out.append(nxt)
        if i % 16 == 0:
            if len(out) >= LOOP:
                stuck |= looping(torch.stack(out[-LOOP:], 1)) & ~done
                done = done | stuck
            if done.all():
                break
    seqs = torch.stack(out, 1).tolist()
    seqs = [s[: s.index(EOS) + 1] if EOS in s else s for s in seqs]
    return [s[:-1] if bad and s[-1] == EOS else s for s, bad in zip(seqs, stuck.tolist())]


def features(waves, device=DEVICE):
    """Log-mel features of 16 kHz mono clips of at most 35 s, computed on `device`."""
    from transformers.models.cohere_asr.feature_extraction_cohere_asr import EPSILON, CohereAsrFeatureExtractor

    f = CohereAsrFeatureExtractor()
    n = torch.tensor([len(w) for w in waves])
    assert n.max() <= f.max_audio_clip_s * f.sampling_rate, "clips must be at most 35 s"
    x = torch.zeros(len(waves), int(n.max()))
    for i, w in enumerate(waves):
        x[i, : len(w)] = torch.from_numpy(np.asarray(w, np.float32))
    x = f._apply_dither(x, n).to(device)
    n = n.to(device)
    x = torch.cat([x[:, :1], x[:, 1:] - f.preemphasis * x[:, :-1]], 1)
    x = x.masked_fill(torch.arange(x.shape[1], device=device) >= n[:, None], 0.0)
    mel = f._torch_extract_fbank_features(x, device)
    n = n // f.hop_length
    m = (torch.arange(mel.shape[1], device=device) < n[:, None])[..., None]
    mean = (mel * m).sum(1, keepdim=True) / n[:, None, None]
    std = (((mel * m - mean) ** 2 * m).sum(1, keepdim=True) / (n - 1)[:, None, None]).sqrt()
    return (mel - mean) / (std + EPSILON) * m, n


# What differs between the designs compared by colab/ablation.py; a config with "ablation" is one of the others.
# `masked`: the block is the anchor's row and one mask token's row per proposal, as in DFlash.
FIRST = {"conv": False, "context_layers": None, "cross": True, "bidirectional": False, "masked": False,
         "selector": True}      # format version 1
DESIGN = {"conv": True, "cross": True, "bidirectional": True, "masked": True, "selector": True}
MASK = 254      # <|spltoken33|>, which the target never uses
GROUP = 16      # channels that share a dynamic coefficient


def default_config(name, target_config, target_layers, num_proposals=15, rank=128, **options):
    """The same `config.json` as `draft.default_config` writes, unless the options are not DESIGN's."""
    repo, revision = TARGETS[name]
    d = target_config["decoder_config"]
    options = FIRST | options
    context = options["context_layers"]
    published = context and options == DESIGN | {"context_layers": context}
    return {
        "model_type": "cohere_asr_v2_dflash",
        "format_version": FORMAT_VERSION if published else 1,
        "target": {"repo": repo, "revision": revision, "model_type": "cohere_asr_v2",
                   "num_hidden_layers": d["num_hidden_layers"]},
        "target_layers": target_layers,
        **({"context_layers": context} if published else {}),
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
        **({"conv": {"taps": 2, "group": GROUP}} if published else {}),
        "selector": {"top_k": 16, "rank": rank},
        "dtype": "bfloat16",
        **({} if published else {"ablation": options}),
    }


class Selector(nn.Module):
    def __init__(self, vocab, dims, rank):
        super().__init__()
        self.prev_embed = nn.Parameter(torch.randn(vocab, rank) * rank**-0.5)
        self.next_embed = nn.Parameter(torch.zeros(vocab, rank))
        self.gate_proj = nn.Linear(dims, rank, bias=False)


class Conv(nn.Module):
    """DFlash 2's two-tap dynamic depthwise convolution around one sublayer.

    Stage 0 acts on the sublayer's normed input, stage 1 on its output before the residual. Both take their
    coefficients from the normed input: a base weight per channel and a linear correction per 16 channels.
    """

    def __init__(self, dims):
        super().__init__()
        self.base_kernel = nn.Parameter(torch.stack([torch.ones(2, dims), torch.zeros(2, dims)], 1))   # [stage, tap, D]
        self.kernel_projection = nn.Linear(dims, 4 * dims // GROUP, bias=False)
        nn.init.zeros_(self.kernel_projection.weight)

    def dynamic(self, y):
        return self.kernel_projection(y).unflatten(-1, (2, 2, -1))

    def forward(self, x, dynamic, stage):
        """x: [..., rows, D]"""
        before = F.pad(x[..., :-1, :], (0, 0, 1, 0))
        k = dynamic[..., stage, :, :].repeat_interleave(GROUP, -1) + self.base_kernel[stage]
        return x * k[..., 0, :] + before * k[..., 1, :]


class Draft(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d, k, s = config["hidden_size"], config["num_proposals"], config["selector"]
        o = self.options = (FIRST | config.get("ablation", {}) if config["format_version"] == 1
                            else DESIGN | {"context_layers": config["context_layers"]})
        if o["masked"]:
            self.register_buffer("mask_embed", torch.zeros(d))
        else:
            self.slot_embed = nn.Parameter(torch.zeros(k, d))
            self.context_proj = nn.Linear(2 * d, d, bias=False)
        self.layers = nn.ModuleList(DecoderLayer(config, cross_kv=False) for _ in config["target_layers"])
        self.final_norm = RMSNorm(d, config["rms_norm_eps"])
        if o["selector"]:
            self.selector = Selector(config["vocab_size"], d, s["rank"])
        if not o["cross"]:
            for layer in self.layers:
                del layer.cross_norm, layer.cross_attention
        if o["conv"]:
            names = ("self", "cross", "ffn") if o["cross"] else ("self", "ffn")
            self.convs = nn.ModuleList(nn.ModuleDict({n: Conv(d) for n in names}) for _ in self.layers)
        if o["context_layers"]:
            self.fc = nn.Linear(d * len(o["context_layers"]), d, bias=False)
            self.hidden_norm = RMSNorm(d, config["rms_norm_eps"])

    def context_kv(self, features):
        """DFlash 2's context: each layer's own K/V of the fused target rows [B, P, n D]."""
        c = self.hidden_norm(self.fc(features))
        at = angles(torch.arange(c.shape[1], device=c.device), self.config["head_dim"])
        return [(rope(a.k_norm(heads(a.k_proj(c), a.kv)), at), heads(a.v_proj(c), a.kv))
                for a in (layer.self_attention for layer in self.layers)]

    def around(self, j, name, y, f, block):
        """Sublayer f of normed input y, between the two convolution stages if there are any."""
        if not self.options["conv"]:
            return f(y)
        conv, shape = self.convs[j][name], y.shape
        y = y.reshape(block)
        k = conv.dynamic(y)
        return conv(f(conv(y, k, 0).reshape(shape)).reshape(block), k, 1).reshape(shape)

    @torch.no_grad()
    def warm_start(self, decoder):
        """Start as the target's own layers, with the anchor's embedding as every slot's input."""
        d = self.config["hidden_size"]
        if self.options["masked"]:
            self.mask_embed.copy_(decoder.embedding.weight[MASK])
        else:
            self.context_proj.weight.copy_(torch.cat([torch.zeros(d, d), torch.eye(d)], 1))
            self.slot_embed.normal_(std=1e-3)
        for mine, m in zip(self.layers, self.config["target_layers"]):
            theirs = decoder.layers[m].state_dict()
            mine.load_state_dict({k: theirs[k] for k in mine.state_dict()})
        self.final_norm.weight.copy_(decoder.final_norm.weight)
        if self.options["context_layers"]:
            # Target layer m reads K/V from its input, the output of layer m - 1, through its self_norm.
            ms = self.config["target_layers"]
            self.hidden_norm.weight.copy_(sum(decoder.layers[m].self_norm.weight.float() for m in ms) / len(ms))
            read = [float(m + 1 in ms) for m in self.options["context_layers"]]
            self.fc.weight.copy_(torch.cat([torch.eye(d) * x for x in read], 1))

    def hidden_packed(self, h, anchor_embed, positions, self_kv, cross_kv, cross_mask, slots):
        """As `draft.Draft.hidden_packed`: N blocks of each of B clips, returns [B, N, slots, D].

        `self_kv` is the target's cached K/V, or `features` if the draft makes its own.
        """
        if self.options["context_layers"]:
            self_kv = self.context_kv(self_kv)
        b, n, d = h.shape
        if self.options["masked"]:
            x = torch.cat([anchor_embed[:, :, None], self.mask_embed.expand(b, n, slots, d)], 2)
            slots += 1
        else:
            x = self.context_proj(torch.cat([h, anchor_embed], -1))[:, :, None] + self.slot_embed[:slots]
        x = x.reshape(b, n * slots, d)
        p, i = self_kv[0][0].shape[2], torch.arange(n * slots, device=h.device)
        past = (torch.arange(p, device=h.device) < positions[..., None]).repeat_interleave(slots, 1)
        own = i[:, None] // slots == i // slots
        if not self.options["bidirectional"]:
            own = own & (i <= i[:, None])
        mask = torch.cat([past, own.expand(b, -1, -1)], -1)[:, None]
        # RoPE counts from each block's anchor.
        at = (positions[..., None] + torch.arange(slots, device=h.device)).reshape(b, -1)
        block = (b, n, slots, d)

        def attend(y, a, pk, pv):
            q, k, v = a.qkv(y, at)
            return a.attend(q, torch.cat([pk.to(k.dtype), k], 2), torch.cat([pv.to(v.dtype), v], 2), mask)

        for j, layer in enumerate(self.layers):
            x = x + self.around(j, "self", layer.self_norm(x),
                                partial(attend, a=layer.self_attention, pk=self_kv[j][0], pv=self_kv[j][1]), block)
            if self.options["cross"]:
                k, v = cross_kv[j]
                x = x + self.around(j, "cross", layer.cross_norm(x),
                                    partial(layer.cross_attention, k=k, v=v, mask=cross_mask), block)
            x = x + self.around(j, "ffn", layer.ffn_norm(x), layer.ffn, block)
        return self.final_norm(x).reshape(b, n, slots, d)[:, :, int(self.options["masked"]):]

    def select(self, z, logits, anchor):
        """Greedy path through the top candidates. z [N, S, D], logits [N, S, V], anchor [N] -> [N, S]."""
        if not self.options["selector"]:
            return logits.argmax(-1)
        base, cand = logits.float().topk(self.config["selector"]["top_k"], -1)
        gate, prev, out = self.selector.gate_proj(z.to(self.final_norm.weight.dtype)), anchor, []
        for s in range(z.shape[1]):
            g = self.selector.prev_embed[prev] * gate[:, s]
            score = base[:, s] + (self.selector.next_embed[cand[:, s]] * g[:, None]).sum(-1)
            prev = cand[:, s].gather(1, score.argmax(-1, keepdim=True))[:, 0]
            out.append(prev)
        return torch.stack(out, 1)


def past(draft, cache, outputs):
    """What the draft reads of the committed tokens: the target's K/V, or its layers' outputs side by side."""
    layers = draft.options["context_layers"]
    return torch.cat([outputs[m] for m in layers], -1) if layers else [cache[m] for m in draft.config["target_layers"]]


def save(draft, path, dtype=torch.bfloat16):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().to("cpu", dtype).contiguous() for k, v in draft.state_dict().items()},
              path / "model.safetensors", metadata={"format": "mlx"})
    (path / "config.json").write_text(json.dumps(draft.config, indent=2) + "\n")


def load(path):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    if config["format_version"] not in (1, FORMAT_VERSION):
        raise ValueError(f"format_version {config['format_version']}, expected {FORMAT_VERSION}")
    draft = Draft(config)
    draft.load_state_dict(load_file(path / "model.safetensors"))
    return draft.float()
