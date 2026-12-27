"""Cohere Transcribe 2 (2B and Nano) in MLX: the frozen target of the drafts.

Follows `cohere_asr_v2` of transformers 5.27.1 (Apache-2.0); `tests/test_target.py`
compares the two.
"""

import functools
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download

TARGETS = {
    "2b": ("CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201"),
    "nano": ("CohereLabs/cohere-transcribe-2.0-nano", "d99838e261282b5198596c33d7a106ca66230ff0"),
}
EOS = 3


def target_dir(name: str) -> Path:
    repo, revision = TARGETS[name]
    files = ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
             "processor_config.json", "special_tokens_map.json", "chat_template.jinja",
             "alignment_tokenizer/*", "generation_config.json"]
    return Path(snapshot_download(repo, revision=revision, allow_patterns=files))


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


def rope(x, offset, theta: float = 10000.0):
    return mx.fast.rope(x, x.shape[-1], traditional=False, base=theta, scale=1.0, offset=offset)


def heads(x, n: int):
    b, t, _ = x.shape
    return x.reshape(b, t, n, -1)


class SwiGLU(nn.Module):
    def __init__(self, dims: int, inner: int, bias: bool):
        super().__init__()
        self.gate_proj = nn.Linear(dims, inner, bias=bias)
        self.up_proj = nn.Linear(dims, inner, bias=bias)
        self.down_proj = nn.Linear(inner, dims, bias=bias)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Subsampler(nn.Module):
    def __init__(self, c):
        super().__init__()
        ch, d = c["subsampling_conv_channels"], c["hidden_size"]
        self.conv0 = nn.Conv2d(1, ch, 3, 2, 1)
        self.dw = [nn.Conv2d(ch, ch, 3, 2, 1, groups=ch) for _ in range(2)]
        self.pw = [nn.Conv2d(ch, ch, 1) for _ in range(2)]
        self.out = nn.Linear(ch * c["num_mel_bins"] // 8, d)

    def __call__(self, mel, lengths):
        def mask(x, n):
            return x * (mx.arange(x.shape[1])[None] < n[:, None])[:, :, None, None].astype(x.dtype)

        x = mask(mel[..., None], lengths)
        n = (lengths - 1) // 2 + 1
        x = nn.silu(mask(self.conv0(x), n))
        for dw, pw in zip(self.dw, self.pw):
            n = (n - 1) // 2 + 1
            x = nn.silu(mask(pw(mask(dw(x), n)), n))
        b, t, f, ch = x.shape
        return self.out(x.transpose(0, 1, 3, 2).reshape(b, t, ch * f)), n


class EncoderBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, eps = c["hidden_size"], c["rms_norm_eps"]
        self.h = c["num_attention_heads"]
        for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
            setattr(self, n, RMSNorm(d, eps))
        self.feed_forward1 = SwiGLU(d, c["intermediate_size"], True)
        self.feed_forward2 = SwiGLU(d, c["intermediate_size"], True)
        self.linear_q = nn.Linear(d, d, bias=False)
        self.linear_k = nn.Linear(d, d, bias=False)
        self.linear_v = nn.Linear(d, d, bias=False)
        self.linear_out = nn.Linear(d, d)
        self.q_norm = RMSNorm(d // self.h, eps)
        self.k_norm = RMSNorm(d // self.h, eps)
        self.pointwise_conv1 = nn.Linear(d, 2 * d)
        self.depthwise_conv = nn.Conv1d(d, d, c["conv_kernel_size"], padding=c["conv_kernel_size"] // 2, groups=d)
        self.bn_scale = mx.ones((d,))
        self.bn_shift = mx.zeros((d,))
        self.pointwise_conv2 = nn.Linear(d, d)

    def __call__(self, x, attn_mask, frame_mask):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        y = self.norm_self_att(x)
        q = rope(self.q_norm(heads(self.linear_q(y), self.h)).transpose(0, 2, 1, 3), 0)
        k = rope(self.k_norm(heads(self.linear_k(y), self.h)).transpose(0, 2, 1, 3), 0)
        v = heads(self.linear_v(y), self.h).transpose(0, 2, 1, 3)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5, mask=attn_mask)
        x = x + self.linear_out(y.transpose(0, 2, 1, 3).reshape(x.shape))
        y = nn.glu(self.pointwise_conv1(self.norm_conv(x)), axis=-1) * frame_mask
        y = nn.silu(self.depthwise_conv(y) * self.bn_scale + self.bn_shift)
        x = x + self.pointwise_conv2(y)
        return x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))


class Encoder(nn.Module):
    def __init__(self, c, ctc_layer: int, ctc_vocab: int):
        super().__init__()
        self.pre_encode = Subsampler(c)
        self.layers = [EncoderBlock(c) for _ in range(c["num_hidden_layers"])]
        self.final_norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.ctc_layer = ctc_layer
        self.ctc_head = nn.Linear(c["hidden_size"], ctc_vocab)

    def __call__(self, mel, lengths, ctc: bool = False):
        x, n = self.pre_encode(mel, lengths)
        valid = mx.arange(x.shape[1])[None] < n[:, None]
        frame_mask = valid[..., None].astype(x.dtype)
        ctc_ids = None
        for i, layer in enumerate(self.layers):
            x = layer(x, valid[:, None, None, :], frame_mask)
            if ctc and i == self.ctc_layer:
                ctc_ids = mx.argmax(self.ctc_head(x), axis=-1)
        return self.final_norm(x), n, ctc_ids


class SelfAttention(nn.Module):
    def __init__(self, d, h, kv, hd, eps):
        super().__init__()
        self.h, self.kv = h, kv
        self.q_proj = nn.Linear(d, h * hd, bias=False)
        self.k_proj = nn.Linear(d, kv * hd, bias=False)
        self.v_proj = nn.Linear(d, kv * hd, bias=False)
        self.o_proj = nn.Linear(h * hd, d, bias=False)
        self.q_norm = RMSNorm(hd, eps)
        self.k_norm = RMSNorm(hd, eps)

    def qkv(self, x, offset):
        q = rope(self.q_norm(heads(self.q_proj(x), self.h)).transpose(0, 2, 1, 3), offset)
        k = rope(self.k_norm(heads(self.k_proj(x), self.kv)).transpose(0, 2, 1, 3), offset)
        return q, k, heads(self.v_proj(x), self.kv).transpose(0, 2, 1, 3)

    def attend(self, q, k, v, mask):
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5, mask=mask)
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(y.shape[0], y.shape[2], -1))


class CrossAttention(nn.Module):
    def __init__(self, d, h, hd, eps, kv: bool = True):
        super().__init__()
        self.h = h
        self.q_proj = nn.Linear(d, h * hd, bias=False)
        self.o_proj = nn.Linear(h * hd, d, bias=False)
        self.q_norm = RMSNorm(hd, eps)
        if kv:
            self.k_proj = nn.Linear(d, h * hd, bias=False)
            self.v_proj = nn.Linear(d, h * hd, bias=False)
            self.k_norm = RMSNorm(hd, eps)

    def keys_values(self, enc):
        k = self.k_norm(heads(self.k_proj(enc), self.h)).transpose(0, 2, 1, 3)
        return k, heads(self.v_proj(enc), self.h).transpose(0, 2, 1, 3)

    def __call__(self, x, k, v, mask):
        q = self.q_norm(heads(self.q_proj(x), self.h)).transpose(0, 2, 1, 3)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5, mask=mask)
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], -1))


class DecoderLayer(nn.Module):
    def __init__(self, c, cross_kv: bool = True):
        super().__init__()
        d, h, hd, eps = c["hidden_size"], c["num_attention_heads"], c["head_dim"], c["rms_norm_eps"]
        self.self_norm = RMSNorm(d, eps)
        self.self_attention = SelfAttention(d, h, c["num_key_value_heads"], hd, eps)
        self.cross_norm = RMSNorm(d, eps)
        self.cross_attention = CrossAttention(d, h, hd, eps, cross_kv)
        self.ffn_norm = RMSNorm(d, eps)
        self.ffn = SwiGLU(d, c["intermediate_size"], False)


class Decoder(nn.Module):
    def __init__(self, c, encoder_dims: int):
        super().__init__()
        self.embedding = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.encoder_bridge = nn.Linear(encoder_dims, c["hidden_size"], bias=False)
        self.layers = [DecoderLayer(c) for _ in range(c["num_hidden_layers"])]
        self.final_norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])

    def cross(self, bridged):
        """The cross-attention K/V of every layer from the bridged encoder output."""
        return [layer.cross_attention.keys_values(bridged) for layer in self.layers]

    def __call__(self, ids, cross, cross_mask, past=None, outputs=None):
        """Hidden states after the final norm, and every layer's self K/V (past included).
        `outputs`: a list that receives every layer's output."""
        x = self.embedding(ids)
        n = ids.shape[1]
        p = 0 if past is None else past[0][0].shape[2]
        mask = mx.arange(p + n)[None] <= (p + mx.arange(n))[:, None]
        cache = []
        for i, layer in enumerate(self.layers):
            q, k, v = layer.self_attention.qkv(layer.self_norm(x), p)
            if past is not None:
                k = mx.concatenate([past[i][0], k], axis=2)
                v = mx.concatenate([past[i][1], v], axis=2)
            cache.append((k, v))
            x = x + layer.self_attention.attend(q, k, v, mask)
            x = x + layer.cross_attention(layer.cross_norm(x), *cross[i], cross_mask)
            x = x + layer.ffn(layer.ffn_norm(x))
            if outputs is not None:
                outputs.append(x)
        return self.final_norm(x), cache

    def logits(self, h):
        return self.embedding.as_linear(h)


class Target:
    def __init__(self, name: str, dtype=mx.bfloat16, encoder: bool = True):
        self.name = name
        self.dir = target_dir(name)
        self.config = json.loads((self.dir / "config.json").read_text())
        ec, dc, ac = (self.config[k] for k in ("encoder_config", "decoder_config", "alignment_head_config"))
        raw = mx.load(str(self.dir / "model.safetensors"))
        self.decoder = Decoder(dc, ec["hidden_size"])
        pre = "transf_decoder._decoder."
        names = {k[len(pre):].replace("embedding.token_embedding", "embedding"): v
                 for k, v in raw.items() if k.startswith(pre)}
        self.decoder.load_weights([(k, v.astype(dtype)) for k, v in names.items()])
        self.decoder.freeze()
        self.encoder = None
        if encoder:
            layer = ac["word_timestamp_layer"]
            self.encoder = Encoder(ec, layer, ac["vocab_size"])
            self.encoder.load_weights([(k, v.astype(dtype)) for k, v in encoder_weights(raw, layer).items()])
        self.dtype = dtype
        self.tokenizer = _tokenizer(self.dir / "tokenizer.json")

    def prompt(self, language: str | None, mode: str) -> list[int]:
        t = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", f"<|{mode}|>", f"<|{language or 'unklang'}|>"]
        ids = [self.tokenizer.token_to_id(x) for x in t]
        assert None not in ids, (t, ids)
        return ids


def _tokenizer(path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def encoder_weights(raw, ctc_layer):
    out = {}
    seq = {"0": "conv0", "2": "dw.0", "3": "pw.0", "5": "dw.1", "6": "pw.1"}
    bn = {}
    for k, v in raw.items():
        if k.startswith("aux_ctc.heads."):
            out["ctc_head." + k.rsplit(".", 1)[1]] = v[..., 0] if v.ndim == 3 else v
            continue
        if not k.startswith("encoder."):
            continue
        k = k[len("encoder."):]
        if k.startswith("pre_encode.conv."):
            _, _, i, leaf = k.split(".")
            out[f"pre_encode.{seq[i]}.{leaf}"] = v.transpose(0, 2, 3, 1) if v.ndim == 4 else v
        elif ".batch_norm." in k:
            layer, leaf = k.split(".conv.batch_norm.")
            bn.setdefault(layer, {})[leaf] = v.astype(mx.float32) if leaf != "num_batches_tracked" else v
        elif ".conv." in k:
            k = k.replace(".conv.", ".")
            if v.ndim == 3:
                v = v.transpose(0, 2, 1) if "depthwise" in k else v[..., 0]
            out[k] = v
        else:
            out[k.replace(".self_attn.", ".")] = v
    for layer, b in bn.items():
        scale = b["weight"] / mx.sqrt(b["running_var"] + 1e-5)
        out[layer + ".bn_scale"] = scale
        out[layer + ".bn_shift"] = b["bias"] - b["running_mean"] * scale
    return out


def cross_mask(lengths, frames: int):
    return (mx.arange(frames)[None] < lengths[:, None])[:, None, None, :]


def greedy(target: Target, bridged, lengths, prompts, max_new: int = 448):
    """Batched greedy decoding. `prompts` is [B, P]; returns token lists that end with EOS unless cut."""
    dec = target.decoder
    cross = dec.cross(bridged)
    cm = cross_mask(lengths, bridged.shape[1])
    p = prompts.shape[1]
    total = p + max_new
    h, cache = dec(prompts, cross, cm)
    nxt = mx.argmax(dec.logits(h[:, -1]), axis=-1)
    out, done = [nxt], nxt == EOS
    cap = min(64, total)

    def grow(x, cap):
        pad = mx.zeros((*x.shape[:2], cap - x.shape[2], x.shape[3]), x.dtype)
        return mx.concatenate([x, pad], axis=2)

    step_cache = [(grow(k, cap), grow(v, cap)) for k, v in cache]
    for i in range(1, max_new):
        pos = p + i - 1
        if pos >= cap:
            cap = min(cap * 2, total)
            step_cache = [(grow(k, cap), grow(v, cap)) for k, v in step_cache]
        x = dec.embedding(nxt[:, None])
        mask = (mx.arange(cap) <= pos)[None, None, None]
        new = []
        for layer, (ck, cv), (xk, xv) in zip(dec.layers, step_cache, cross):
            q, k, v = layer.self_attention.qkv(layer.self_norm(x), pos)
            ck[:, :, pos : pos + 1] = k
            cv[:, :, pos : pos + 1] = v
            new.append((ck, cv))
            x = x + layer.self_attention.attend(q, ck, cv, mask)
            x = x + layer.cross_attention(layer.cross_norm(x), xk, xv, cm)
            x = x + layer.ffn(layer.ffn_norm(x))
        step_cache = new
        nxt = mx.where(done, EOS, mx.argmax(dec.logits(dec.final_norm(x[:, 0])), axis=-1))
        done = done | (nxt == EOS)
        out.append(nxt)
        mx.async_eval(nxt, done, step_cache)
        if i % 8 == 0 and mx.all(done).item():
            break
    seqs = mx.stack(out, axis=1).tolist()
    return [s[: s.index(EOS) + 1] if EOS in s else s for s in seqs]


@functools.cache
def _extractor():
    from transformers.models.cohere_asr.feature_extraction_cohere_asr import CohereAsrFeatureExtractor

    return CohereAsrFeatureExtractor()


def features(waves):
    """Log-mel features of 16 kHz mono float32 arrays, as the release's extractor (dither included)."""
    f = _extractor()(waves, sampling_rate=16000, return_tensors="np")
    assert len(f["input_features"]) == len(waves), "clips must be at most 35 s"
    return mx.array(f["input_features"]), mx.array(f["attention_mask"].sum(-1).astype("int32"))
