"""记录编码选型。

按样本量决定分桶粒度，再用一张稠密小表给出配置编号。
粒度上限由序列化体积预算反推，预算内用留出法挑最合数据的分桶。
"""

from __future__ import annotations

import struct

N_ACTIONS = 6
_D = 2
_MAGIC = b"SC11"
_RANGE = struct.Struct("<" + "d" * (2 * _D))

_SIZE_MAX = 176
_HEAD = 6 + 16 * _D
# 预算内能放下的最大边长：side ** _D <= _SIZE_MAX - _HEAD
_SIDE_CAP = int((_SIZE_MAX - _HEAD) ** (1.0 / _D))


def _cell(value, low, high, side):
    if high - low <= 1e-12:
        return 0
    pos = (value - low) / (high - low)
    if pos <= 0.0:
        return 0
    if pos >= 1.0:
        return side - 1
    return int(pos * side)


def _coords(key, side):
    cells = []
    for _ in range(_D):
        cells.append(key % side)
        key //= side
    return tuple(reversed(cells))


def _build_table(rows, low, high, side):
    cells = side ** _D
    tally = {}
    overall = {}
    for feats, action in rows:
        key = 0
        for j in range(_D):
            key = key * side + _cell(feats[j], low[j], high[j], side)
        bucket = tally.setdefault(key, {})
        bucket[action] = bucket.get(action, 0) + 1
        overall[action] = overall.get(action, 0) + 1
    default = 0
    if overall:
        default = min(overall.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    table = [default] * cells
    for key in sorted(tally):
        bucket = tally[key]
        table[key] = min(bucket.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    filled = sorted(tally)
    if filled:
        spots = {key: _coords(key, side) for key in filled}
        for key in range(cells):
            if key in tally:
                continue
            mine = _coords(key, side)
            table[key] = table[
                min(filled, key=lambda other: (sum(abs(mine[j] - spots[other][j]) for j in range(_D)), other))
            ]
    return table, default


def _lookup(table, feats, low, high, side):
    key = 0
    for j in range(_D):
        key = key * side + _cell(feats[j], low[j], high[j], side)
    return table[key]


def _pick_side(rows, low, high):
    """在体积预算允许的边长里挑粒度。

    样本少时留出集太小、评估不可靠，按样本量外推；样本够时用确定性
    留出法挑命中率最高的边长，同分取更粗的粒度（更省字节、更稳）。
    """
    n = len(rows)
    if n < 100:
        return max(2, min(_SIDE_CAP, int(round((3 * max(n, 1)) ** (1.0 / _D))) or 2))
    train = [row for i, row in enumerate(rows) if i % 5 != 0]
    holdout = [row for i, row in enumerate(rows) if i % 5 == 0]
    best_side, best_hits = 2, -1
    for side in range(2, _SIDE_CAP + 1):
        table, _ = _build_table(train, low, high, side)
        hits = sum(
            1 for feats, action in holdout
            if _lookup(table, feats, low, high, side) == action
        )
        if hits > best_hits:
            best_hits, best_side = hits, side
    return best_side


def fit(samples):
    rows = []
    for sample in samples:
        rows.append(([float(x) for x in sample["f"]][:_D], int(sample["a"])))
    if rows:
        low = [min(row[0][j] for row in rows) for j in range(_D)]
        high = [max(row[0][j] for row in rows) for j in range(_D)]
    else:
        low = [0.0] * _D
        high = [1.0] * _D
    side = _pick_side(rows, low, high)
    table, default = _build_table(rows, low, high, side)
    return {"low": low, "high": high, "side": side, "table": table, "default": default}


def score(model, queries):
    low = model["low"]
    high = model["high"]
    side = model["side"]
    table = model["table"]
    out = []
    for query in queries:
        feats = [float(x) for x in query["f"]]
        out.append(int(_lookup(table, feats, low, high, side)))
    return out


def serialize(model):
    head = _MAGIC + bytes([_D, model["side"]])
    body = _RANGE.pack(*(list(model["low"]) + list(model["high"])))
    return head + body + bytes(model["table"])


def deserialize(data):
    data = bytes(data)
    if len(data) < 6 + 16 * _D or data[:4] != _MAGIC:
        raise ValueError("bad model bytes")
    dims = data[4]
    side = data[5]
    if dims != _D or side < 2:
        raise ValueError("bad layout")
    cells = side ** _D
    start = 6
    end = start + 16 * _D
    if len(data) != end + cells:
        raise ValueError("bad length")
    values = _RANGE.unpack(data[start:end])
    return {
        "low": list(values[:_D]),
        "high": list(values[_D:]),
        "side": side,
        "table": list(data[end:]),
        "default": 0,
    }
