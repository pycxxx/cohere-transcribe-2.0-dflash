"""The draft's two forward passes, its file format, the decoding loop and the accept walk."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from cohere_dflash.data import MAX_S, usable
from cohere_dflash.dataset import OVERLAP, Features
from cohere_dflash.decode import speculate
from cohere_dflash.draft import Draft, default_config, load, save
from cohere_dflash.evaluate import walk
from cohere_dflash.target import EOS, Target, cross_mask, greedy

FP32 = mx.float32


@pytest.fixture(scope="module")
def target():
    return Target("nano", dtype=FP32, encoder=False)


@pytest.fixture(scope="module")
def draft(target):
    mx.random.seed(1)
    d = Draft(default_config("nano", target.config, [1, 3]))
    d.warm_start(target.decoder)
    d.selector.next_embed = mx.random.normal(d.selector.next_embed.shape)
    return d


def close(a, b, tol=2e-3):
    return mx.abs(a - b).max().item() <= tol * mx.abs(b).max().item()


def test_packed_pass_is_the_reference_pass(target, draft):
    mx.random.seed(2)
    dec, layers = target.decoder, draft.config["target_layers"]
    bridged = mx.random.normal((2, 40, 1024))
    lengths = mx.array([40, 25])
    ids = mx.random.randint(300, 16000, (2, 30))
    cross, cm = dec.cross(bridged), cross_mask(lengths, 40)
    hs, cache = dec(ids, cross, cm)
    pos = mx.array([[6, 9, 20], [12, 7, 29]])
    rows = mx.arange(2)[:, None]
    emb = dec.embedding(ids[rows, pos])
    packed = draft.hidden_packed(hs[rows, pos - 1], emb, pos, [cache[m] for m in layers],
                                 [cross[m] for m in layers], cm, 15)
    for b in range(2):
        for n in range(3):
            p = pos[b, n].item()
            one = draft.hidden(
                hs[b : b + 1, p - 1], emb[b, n : n + 1], mx.array([p]),
                [tuple(x[b : b + 1, :, :p] for x in cache[m]) for m in layers],
                [tuple(x[b : b + 1] for x in cross[m]) for m in layers],
                mx.ones((1, 1, 1, p), mx.bool_), cm[b : b + 1], 15)
            assert close(packed[b, n], one[0])


def test_fewer_slots_are_a_prefix(target, draft):
    dec, layers = target.decoder, draft.config["target_layers"]
    cross = dec.cross(mx.random.normal((1, 20, 1024)))
    hs, cache = dec(mx.array([[13764, 7, 4, 5, 221, 62]]), cross, None)
    args = (hs[:, -1], dec.embedding(mx.array([500])), mx.array([6]), [cache[m] for m in layers],
            [cross[m] for m in layers], mx.ones((1, 1, 1, 6), mx.bool_), None)
    assert close(draft.hidden(*args, 5), draft.hidden(*args, 15)[:, :5])


def test_output_is_greedy_whatever_is_proposed(target, draft):
    mx.random.seed(3)
    bridged = mx.random.normal((1, 30, 1024)) * 3
    prompt = target.prompt("en", "clean")
    ref = greedy(target, bridged, mx.array([30]), mx.array([prompt]), 40)[0]

    def oracle(out, slots):
        good = ref[len(out) : len(out) + slots]
        return good[: len(good) // 2] + [77]

    for propose in (None, oracle, lambda out, slots: [EOS] * slots):
        out, accepts = speculate(target, draft, bridged, prompt, 40, propose=propose)
        assert out == ref
        assert sum(accepts) == len(ref) - 1


def test_round_trip_and_version(tmp_path, draft):
    save(draft, tmp_path)
    assert load(tmp_path).config == draft.config
    c = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps(c | {"format_version": 99}))
    with pytest.raises(ValueError):
        load(tmp_path)


def test_walk():
    tokens = [5, 6, 7, 8, 9, EOS]
    perfect = [tokens[i + 1 :] for i in range(6)]
    assert walk(tokens, perfect) == [5]
    assert walk(tokens, [[0]] * 6) == [1] * 5
    assert walk(tokens, [[6, 7, 0], [], [], [9, 0], [], []]) == [3, 2]


def test_evaluation_audio_is_not_in_training():
    def clips(split):
        return {(r["source"], r["lang"], r["clip"]) for f in Path("data/audio", split).glob("*.jsonl")
                for r in map(json.loads, open(f))}

    held = clips("test") | clips("dev")
    if not held:
        pytest.skip("no data")
    assert not held & clips("train")
    assert not clips("test") & clips("dev")


def test_sentences_seen_in_training_are_left_out_of_the_test():
    if not OVERLAP.exists() or not Path("data/features/nano/test").exists():
        pytest.skip("no data")
    drop = {tuple(x) for x in json.loads(OVERLAP.read_text())}
    kept = {(r["pack"], r["clip"]) for r, *_ in Features("nano", "test").items}
    every = {(r["pack"], r["clip"]) for r, *_ in Features("nano", "test", overlap=True).items}
    assert drop and drop <= every and kept == every - drop


def test_usable():
    assert usable(np.ones(32000, np.float32))
    assert not usable(np.zeros(32000, np.float32))
    assert not usable(np.ones(int((MAX_S + 1) * 16000), np.float32))


@pytest.mark.parametrize("path", sorted(Path("outputs").glob("*/parity.safetensors"))
                         + sorted(Path("outputs/fixtures").glob("*/parity.safetensors")), ids=str)
def test_parity_file(path):
    d, t = load(path.parent, FP32), mx.load(str(path))
    name = "nano" if d.config["target"]["repo"].endswith("nano") else "2b"
    dec, n = Target(name, FP32, encoder=False).decoder, d.config["num_hidden_layers"]
    for case in ("first", "middle"):
        g = {k[len(case) + 1 :]: v for k, v in t.items() if k.startswith(case)}
        z = d.hidden(g["target_hidden"][None], g["anchor_embed"][None], g["anchor_position"],
                     [(g[f"self_k.{j}"][None], g[f"self_v.{j}"][None]) for j in range(n)],
                     [(g[f"cross_k.{j}"][None], g[f"cross_v.{j}"][None]) for j in range(n)],
                     mx.ones((1, 1, 1, g["anchor_position"].item()), mx.bool_), None, d.config["num_proposals"])
        assert close(z[0], g["hidden"], 1e-3)
        assert (d.select(z, dec.logits(z), g["anchor_id"])[0] == g["proposal"]).all()
