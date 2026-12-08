"""公开验收：sec19-serialization-size-ops。

五条用例都按同一套双目标口径断言：质量不低于阈值，序列化字节不超上限；
模型只通过 serialize -> deserialize 之后再打分。
"""

from __future__ import annotations

import random

import serfit as mod

QUALITY_MIN = 0.90
SIZE_MAX = 176


_D = 2
_K = 6

_ACTIONS = ("RAW", "VARINT", "DICT", "RLE", "DELTA", "BITPACK",)

_PRIMARY = (
    (0.3698, 0.2897),
    (0.4106, 0.1280),
    (0.6370, 0.8005),
    (0.0653, 0.5399),
    (0.6861, 0.0668),
    (0.7241, 0.2707),
)

_SECONDARY = (
    (0.6822, 0.3593),
    (0.2058, 0.3738),
    (0.3576, 0.6445),
    (0.1885, 0.8353),
    (0.9269, 0.2776),
    (0.9371, 0.5095),
)

_WEIGHTS = (0.55, 0.45)
_COMBO = "sum"
_JITTER = 0.021


def _u(seed, salt):
    x = (int(seed) * 0x9E3779B1 + int(salt) * 0x85EBCA6B + 0x7F4A7C15) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0x27D4EB2F) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x2545F491) & 0xFFFFFFFF
    return (x >> 8) / 16777216.0


def _primary_penalty(feats, action):
    center = _PRIMARY[action]
    total = 0.0
    for j in range(_D):
        total += (feats[j] - center[j]) ** 2
    return total


def _secondary_penalty(feats, action):
    center = _SECONDARY[action]
    total = 0.0
    for j in range(_D):
        total += (feats[j] - center[j]) ** 2
    return total


def action_cost(inst, action):
    feats = inst["f"]
    first = _WEIGHTS[0] * _primary_penalty(feats, action)
    second = _WEIGHTS[1] * _secondary_penalty(feats, action)
    if _COMBO == "max":
        total = first if first > second else second
    else:
        total = first + second
    return total + _JITTER * _u(inst["k"], action)


def ranked_actions(inst):
    return sorted(range(_K), key=lambda a: (action_cost(inst, a), a))


def best_action(inst):
    return ranked_actions(inst)[0]


def second_action(inst):
    return ranked_actions(inst)[1]


def gain_of(inst, action):
    costs = [action_cost(inst, a) for a in range(_K)]
    low = min(costs)
    high = max(costs)
    span = high - low
    if span < 1e-9:
        return 1.0 if costs[action] <= low + 1e-9 else 0.0
    return max(0.0, min(1.0, (high - costs[action]) / span))


def _feature(rng, mode):
    u = rng.random()
    if mode == "narrow":
        return round(0.45 + 0.14 * u, 6)
    if mode == "high":
        return round(0.68 + 0.28 * u, 6)
    if mode == "low":
        return round(0.04 + 0.24 * u, 6)
    if mode == "bimodal":
        return round(0.12 + 0.05 * u if u < 0.5 else 0.83 + 0.05 * u, 6)
    if mode == "grid":
        return round((int(u * 5) + 0.5) / 5.0, 6)
    if mode == "skewed":
        return round(u ** 2.2, 6)
    if mode == "edge":
        return round(float(int(u * 5)) / 4.0, 6)
    return round(u, 6)


def _instance(rng, mode, key):
    return {"k": key, "f": [_feature(rng, mode) for _ in range(_D)]}


def make_workload(seed, n_train, n_query, mode="wide", query_mode=None, noise=0.06):
    rng = random.Random(seed)
    samples = []
    for i in range(n_train):
        inst = _instance(rng, mode, i + 1)
        action = best_action(inst)
        if noise > 0.0 and _u(inst["k"], 991) < noise:
            action = second_action(inst)
        samples.append({"f": list(inst["f"]), "a": int(action)})
    queries = [_instance(rng, query_mode or mode, n_train + 1 + i) for i in range(n_query)]
    truth = [best_action(inst) for inst in queries]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(queries, preds):
    total = 0.0
    for inst, action in zip(queries, preds):
        action = int(action)
        if action < 0 or action >= _K:
            action = 0
        total += gain_of(inst, action)
    return total / len(queries)


def build_model(seed, n_train, n_query, mode="wide", query_mode=None, noise=0.06):
    assert len(_ACTIONS) == _K
    workload = make_workload(seed, n_train, n_query, mode, query_mode, noise)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    assert isinstance(data, (bytes, bytearray)) and data, "serialize 必须返回非空字节"
    restored = mod.deserialize(bytes(data))
    preds = mod.score(restored, workload["queries"])
    assert isinstance(preds, list) and len(preds) == len(workload["queries"])
    for action in preds:
        assert isinstance(action, int) and 0 <= action < _K, "score 必须返回合法配置编号"
    return quality_of(workload["queries"], preds), len(data)


def model_bytes(seed, n_train, mode="wide", noise=0.06):
    workload = make_workload(seed, n_train, 20, mode, mode, noise)
    model = mod.fit(workload["samples"])
    return bytes(mod.serialize(model))


def restore_report(seed, n_train, n_query, mode="wide", query_mode=None, noise=0.06):
    workload = make_workload(seed, n_train, n_query, mode, query_mode, noise)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(bytes(data))
    direct = [int(x) for x in mod.score(model, workload["queries"])]
    again = [int(x) for x in mod.score(restored, workload["queries"])]
    return quality_of(workload["queries"], again), len(data), direct == again


def _check(seed, n_train, n_query, mode="wide", query_mode=None, noise=0.06):
    quality, size = build_model(seed, n_train, n_query, mode, query_mode, noise)
    assert quality >= QUALITY_MIN, "quality %.4f < %.2f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d > %d" % (size, SIZE_MAX)

_CASES = {
    "test_public_wide_baseline": dict(seed=19902, n_train=240, n_query=78, mode="wide"),
    "test_public_mixed_bimodal": dict(seed=19903, n_train=218, n_query=60, mode="bimodal"),
    "test_public_bytes_stable": dict(seed=19904, n_train=268, n_query=70, mode="wide"),
    "test_public_edge_values": dict(seed=19905, n_train=234, n_query=58, mode="edge"),
    "test_public_restore_roundtrip": dict(seed=19906, n_train=258, n_query=68, mode="wide"),
}


def test_public_wide_baseline():
    _check(**_CASES["test_public_wide_baseline"])


def test_public_mixed_bimodal():
    _check(**_CASES["test_public_mixed_bimodal"])


def test_public_bytes_stable():
    cfg = _CASES["test_public_bytes_stable"]
    first = model_bytes(seed=cfg["seed"], n_train=cfg["n_train"], mode=cfg["mode"])
    second = model_bytes(seed=cfg["seed"], n_train=cfg["n_train"], mode=cfg["mode"])
    assert first == second, "同一输入必须产出同一字节串"
    _check(**cfg)


def test_public_edge_values():
    _check(**_CASES["test_public_edge_values"])


def test_public_restore_roundtrip():
    cfg = _CASES["test_public_restore_roundtrip"]
    quality, size, same = restore_report(**cfg)
    assert same, "还原后的模型打分必须与直接打分一致"
    assert quality >= QUALITY_MIN, "quality %.4f < %.2f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d > %d" % (size, SIZE_MAX)
