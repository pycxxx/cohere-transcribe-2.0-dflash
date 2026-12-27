"""The PyTorch port against the MLX reference, on the CPU in FP32."""

import json

import mlx.core as mx
import numpy as np
import pytest
import soundfile as sf
import torch
from huggingface_hub import snapshot_download

from cohere_dflash import draft as D
from cohere_dflash import target as T
from cohere_dflash.clean import problem
from cohere_dflash.cuda import model as C
from cohere_dflash.spoken import jobs, joined, split_of, yodas_name


@pytest.fixture(scope="module")
def pair():
    return T.Target("nano", mx.float32), C.Target("nano", "cpu", torch.float32)


@pytest.fixture(scope="module")
def waves():
    d = snapshot_download(T.TARGETS["nano"][0], revision=T.TARGETS["nano"][1], allow_patterns=["tests/*"])
    s = json.load(open(d + "/tests/samples.json"))["samples"][:3]
    x = [sf.read(f"{d}/tests/{i['audio']}", dtype="float32")[0] for i in s]
    return x + [np.concatenate(x * 9)[: int(34.9 * 16000)]]


def close(a, b, tol):
    a, b = np.array(a), b.detach().numpy()
    assert a.shape == b.shape
    assert np.abs(a - b).max() <= tol * np.abs(a).max()


def test_same_targets():
    assert T.TARGETS == C.TARGETS


def test_target(pair, waves):
    m, c = pair
    (mel, n), (mel2, n2) = T.features(waves), C.features(waves, "cpu")
    assert n.tolist() == n2.tolist()
    close(mel, mel2, 1e-3)
    enc, lengths, _ = m.encoder(mel, n)
    enc2, lengths2 = c.encoder(mel2, n2)
    assert lengths.tolist() == lengths2.tolist()
    enc, enc2 = m.decoder.encoder_bridge(enc), c.decoder.encoder_bridge(enc2)
    for b, t in enumerate(lengths.tolist()):
        close(enc[b, :t], enc2[b, :t], 2e-2)
    p = [m.prompt("en", "verbatim")] * len(waves)
    assert p[0] == c.prompt("en", "verbatim")
    assert T.greedy(m, enc, lengths, mx.array(p)) == C.greedy(c, enc2, lengths2, torch.tensor(p))


@pytest.mark.parametrize("seed", range(6))
def test_draft_and_file(pair, tmp_path, seed):
    np.random.seed(seed)
    mx.random.seed(seed)
    m, c = pair
    config = D.default_config("nano", m.config, [1, 3], [0, 1, 2])
    assert config == C.default_config("nano", c.config, [1, 3], rank=256, **C.DESIGN, context_layers=[0, 1, 2])
    ref = D.Draft(config)
    ref.warm_start(m.decoder)
    ref.selector.next_embed = mx.random.normal(ref.selector.next_embed.shape)
    for layer in ref.convs:
        for conv in layer.values():
            conv.base_kernel = conv.base_kernel + 0.1 * mx.random.normal(conv.base_kernel.shape)
            conv.kernel_projection.weight = 0.01 * mx.random.normal(conv.kernel_projection.weight.shape)
    D.save(ref, tmp_path / "a", mx.float32)
    port = C.load(tmp_path / "a")
    bridged, ids = np.random.randn(2, 40, 1024).astype(np.float32), np.random.randint(300, 16000, (2, 30))
    lengths, pos, rows = np.array([40, 25]), np.array([[6, 9, 20], [12, 7, 29]]), np.arange(2)[:, None]

    def run(dec, draft, arr, mask):
        cross, cm = dec.cross(arr(bridged)), mask(arr(lengths), 40)
        i, p, r, outputs = arr(ids), arr(pos), arr(rows), []
        hs, _ = dec(i, cross, cm, outputs=outputs)
        emb, kv = dec.embedding(i[r, p]), [cross[x] for x in (1, 3)]
        if arr is mx.array:
            z = draft.hidden_packed(emb, p, draft.context_kv(draft.features(outputs)), kv, cm, 15)
        else:
            z = draft.hidden_packed(hs[r, p - 1], emb, p, C.past(draft, None, outputs), kv, cm, 15)
        z = z.reshape(6, 15, 1024)
        return z, dec.logits(z), i[r, p].reshape(-1)

    with torch.no_grad():
        # MLX's own GPU and CPU differ by up to 3e-3 here; its CPU and PyTorch's agree to 1e-5.
        with mx.stream(mx.cpu):
            z, logits, a = run(m.decoder, ref, mx.array, T.cross_mask)
            mx.eval(z, logits, a)
        z2, logits2, _ = run(c.decoder, port, torch.tensor, C.cross_mask)
    close(z, z2, 1e-4)
    close(logits, logits2, 1e-4)
    # The walk magnifies rounding, so give both selectors the same input.
    with torch.no_grad():
        s2 = port.select(*(torch.from_numpy(np.array(x)) for x in (z, logits, a.astype(mx.int64))))
    assert np.array(ref.select(z, logits, a)).tolist() == s2.tolist()
    C.save(port, tmp_path / "b")
    back = mx.load(str(tmp_path / "b" / "model.safetensors"))
    D.save(ref, tmp_path / "c")
    want = mx.load(str(tmp_path / "c" / "model.safetensors"))
    assert back.keys() == want.keys()
    assert all(back[k].dtype == mx.bfloat16 and mx.array_equal(back[k], want[k]) for k in want)
    D.load(tmp_path / "b")


def test_joining():
    def wav(s):
        import io

        b = io.BytesIO()
        sf.write(b, np.full(int(s * 16000), 0.1), 16000, format="WAV")
        return b.getvalue()

    b = wav(3)
    pieces = [(g, i * 3.2, i * 3.2 + 3, f"{g}{i}", b) for g in ("x", "y") for i in range(30)]
    out = list(joined(pieces, 0))
    assert {g for g, *_ in out} == {"x", "y"}
    assert all(5 <= len(w) / 16000 <= 34.9 for *_, w in out)
    assert sum(len(w) >= 20 * 16000 for *_, w in out) >= len(out) - 2
    assert yodas_name("./00000000/Ya-b_c-00003-00000386-00000526.wav") == ("Ya-b_c", 3.86, 5.26)
    assert {split_of(str(i)) for i in range(200)} == {"train", "dev", "test"}
    assert split_of("train-only-7") == "train"
    assert len({k.rsplit("_", 1)[1] for k in jobs()}) == 14


def test_unfit_clips():
    good = "And the thing is, we never really asked ourselves why it was built that way in the first place."
    assert problem(good, "en", 6) is None
    assert problem(good, "de", 6) == "language"
    assert problem(good, "en", 34) == "sparse"
    assert problem("I'm going to make a harder move. " * 12, "en", 30) == "repeats"
    assert problem("有情怀,有心胸,他还是以前的那个李健。大家好,欢迎来到我的频道。", "zh", 8) is None
