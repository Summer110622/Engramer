"""Offline consistency checks for ver.0.03. No model downloads or network access."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results" / "v003"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check():
    q = read(OUT / "routes.csv")
    with (
        np.load(OUT / "routes.npz", allow_pickle=False) as ids,
        np.load(OUT / "scores.npz", allow_pickle=False) as scores,
    ):
        _check_loaded(q, ids, scores)


def _check_loaded(q, ids, scores):
    assert len(q) == len(scores["base_id"]) == 3776
    for method in ids.files:
        assert ids[method].tolist() == [int(r[method]) for r in q]
    cases = [
        (
            r["suite"],
            r["language"],
            r["family"],
            int(r["office"]),
            r["positive"] == "True",
            r["numeric_oos"] == "True",
            r["query"],
        )
        for r in q
    ]
    for source in ["routing", "scores"]:
        assert (
            json.loads((OUT / (source + ".json")).read_text(encoding="utf-8"))["digest"]
            == hashlib.sha256(json.dumps(cases).encode()).hexdigest()
        )
    labels = np.array([r[3] for r in cases])
    is_pos = np.array([r[4] for r in cases])
    for path, strength in [(OUT, 1), (OUT / "strength15", 1.5), (OUT / "strength20", 2)]:
        for row in read(path / "summary.csv"):
            name = row["method"]
            if name == "base":
                continue
            group = row["suite"]
            mask = np.array(
                [r[0] == group or (r[0] == "bilingual" and r[1] == group) for r in cases]
            )
            p = mask & is_pos
            n = mask & ~is_pos
            w = ids[name]
            assert np.isclose((w[p] == labels[p]).mean() * 100, float(row["route_pct"]))
            if n.any():
                assert np.isclose((w[n] >= 0).mean() * 100, float(row["false_accept_pct"]))
            # Equivalent argmax over the prior best and all eight possible labels.
            hits = flips = 0
            for seed in [11, 29, 47]:
                y = scores[f"target_{seed}"]
                z = scores["color_logits"].copy()
                idx = np.flatnonzero(w >= 0)
                mapped = w[idx]
                cols = (y[mapped, None] == scores["colors"]).argmax(1)
                z[idx, cols] += scores[row["memory"] + "_" + str(seed)][mapped] * np.float32(
                    strength
                )
                values = np.column_stack((scores["base_max"], z))
                tokens = np.column_stack(
                    (scores["base_id"], np.broadcast_to(scores["colors"], z.shape))
                ).astype(np.int64, copy=False)
                sentinel = np.iinfo(np.int64).max
                pred = np.where(values == values.max(1, keepdims=True), tokens, sentinel).min(1)
                hits += int((pred[p] == y[labels[p]]).sum())
                flips += int((pred[n] != scores["base_id"][n]).sum())
            assert np.isclose(hits * 100 / (3 * p.sum()), float(row["top1_pct"]))
            if n.any():
                assert np.isclose(flips * 100 / (3 * n.sum()), float(row["negative_flip_pct"]))
        seq = read(path / "multitoken_queries.csv")
        assert len(seq) == 432
        summary = json.loads((path / "multitoken.json").read_text(encoding="utf-8"))["scores"]
        for name, data in summary.items():
            sub = [r for r in seq if r["method"] == name and r["split"] in ("en", "ja")]
            assert len(sub) == 64
            n = sum(
                json.loads(r["generated_ids"]) == json.loads(r["expected_ids"]) for r in sub
            )
            assert data["heldout"]["exact"] == n / 64
    confirmation = read(OUT / "confirmation_queries.csv")
    assert len(confirmation) == 640
    for row in read(OUT / "confirmation.csv"):
        name = row["method"]
        sub = [q for q in confirmation if row["language"] in ("all", q["language"])]
        pos = [r for r in sub if r["positive"] == "True"]
        neg = [r for r in sub if r["positive"] == "False"]
        assert sum(r[name + "_token"] == r["target_token"] for r in pos) == int(row["top1"])
        assert sum(r[name + "_owner"] == r["office"] for r in pos) == int(row["correct_route"])
        assert sum(bool(r[name + "_owner"]) for r in neg) == int(row["false_accept"])
        assert sum(r[name + "_token"] != r["base_token"] for r in neg) == int(
            row["negative_flip"]
        )
    cap = json.loads((OUT / "capitals.json").read_text(encoding="utf-8"))
    capitals_src = (
        Path(__file__).with_name("capitals003.py").read_bytes().replace(b"\r\n", b"\n")
    )
    assert cap["script_sha256"] == hashlib.sha256(capitals_src).hexdigest()
    print(
        "OK: office scores and routes, three strengths, confirmation, continuations and capitals source"
    )


if __name__ == "__main__":
    check()
