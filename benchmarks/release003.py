"""Fit and measure semantic routers. See score003.py for the frozen LM pass."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from common import MODEL
from edits import QUERIES, SEEDS, data
from holdout import NEGATIVE, POSITIVE
from query_config import ALIASES
from scope_data import (
    CAL_NEG,
    CAL_POS,
    FIT_NEG,
    FIT_POS,
    NEG_POOL,
    POS_ALIAS,
    TEST_NEG,
    TEST_POS,
    validate,
)
from score003 import OUT, cases, checkpoint_options, digest
from transformers import AutoTokenizer

from engramer import (
    ConfidenceGate,
    EngramAdapter,
    MiniLMEncoder,
    PromptIndex,
    Scope,
    SemanticGate,
    SemanticIndex,
)
from engramer.retrieval import _split

N = 64
# A domain glossary, shared across all 64 entries. No test sentences.
SCHEMA = Scope(
    entity=(
        "badge",
        "badges",
        "id card",
        "security credential",
        "credential",
        "employee id",
        "pass",
        "バッジ",
        "idカード",
        "入館証",
        "入室証",
        "通行証",
        "社員証",
    ),
    relation=("color", "colour", "colored", "coloured", "hue", "shade", "色", "カラー"),
    namespace=("office", "room", "号室", "オフィス", "事務室"),
)
# This closed registry describes the current badge itself. The glossary
# supplies domain knowledge and is evaluated separately from the learned gate.
# It is not designed for open-domain question answering.
POLICY = replace(
    SCHEMA,
    conflicts=(
        "case",
        "holder",
        "sleeve",
        "clip",
        "strap",
        "lanyard",
        "cover",
        "border",
        "background",
        "logo",
        "print color",
        "text color",
        "lettering",
        "photo",
        "ink",
        "ケース",
        "ホルダー",
        "留め具",
        "ストラップ",
        "紐",
        "ひも",
        "カバー",
        "文字",
        "写真",
        "ロゴ",
        "背景",
        "インク",
        "door",
        "wall",
        "walls",
        "floor",
        "flooring",
        "desk",
        "desks",
        "curtains",
        "window",
        "ドア",
        "扉",
        "床",
        "壁",
        "机",
        "カーテン",
        "窓",
        "old",
        "former",
        "previous",
        "last year",
        "past",
        "next year",
        "future",
        "previously",
        "昨年",
        "以前",
        "過去",
        "来年",
        "旧",
        "去年",
        "前の",
        "次年度",
        "translate",
        "translation",
        "yes or no",
        "true or false",
        "same color",
        "same colour",
        "翻訳",
        "訳して",
        "はいかいいえ",
        "正しい",
        "同じ色",
        "以外",
    ),
)
# Additional intent and scope mismatch checks for a closed registry. Keep
# the preceding policy as an ablation. Both profiles are evaluated on a
# separately authored confirmation split after the development measurements.
DOMAIN = replace(
    POLICY,
    mismatch_penalty=0.16,
    entity=(*POLICY.entity, "card", "access card", "name tag", "カード", "身分証", "名札"),
    conflicts=(
        *POLICY.conflicts,
        "when",
        "how long",
        "how much",
        "how many",
        "who",
        "why",
        "instead of",
        "different from",
        "not assigned",
        "other than",
        "except",
        "meaning",
        "where",
        "what time",
        "what date",
        "material",
        "size",
        "serial",
        "expiry",
        "いつ",
        "どこ",
        "いくら",
        "何枚",
        "何年",
        "誰",
        "理由",
        "意味",
        "有効期限",
        "素材",
        "サイズ",
        "どれくらい",
        "何番",
        "何時",
        "日付",
        "について説明",
        "でない色",
    ),
)
# Bilingual alignment supervision, distinct from gate labels. Added to the
# matched 0.02 baseline as aliases so the same positives are available to both.
ALIGN = [
    "事務室{i:03d}で使用する社員証の色は何でしょうか。",
    "オフィス{i:03d}用のバッジのカラーを回答してください。",
    "入館証について、{i:03d}号室の分はどの色になりますか。",
    "{i:03d}号室に通じる通行証の色を一言で。",
]


class Cache:
    """Memoize frozen vectors only. No normalization statistics use test data."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.fingerprint = encoder.fingerprint
        self.rows = {}

    def __call__(self, texts):
        unseen = list(dict.fromkeys(t for t in texts if t not in self.rows))
        if unseen:
            self.rows.update(zip(unseen, self.encoder(unseen), strict=True))
        return np.stack([self.rows[t] for t in texts])


def expand(group):
    return [t.format(i=i, j=i + 300) for t in group.values() for i in range(N)]


def supervised(pos, neg):
    return expand(pos) + expand(neg), list(range(N)) * len(pos) + [None] * (len(neg) * N)


def fit_models(tok, enc):
    validate()
    canonical = QUERIES["replay"]
    legacy = PromptIndex.fit(canonical, tok, encoder=enc, aliases=ALIASES)
    old_inputs = [q for family in [*POSITIVE.values(), *NEGATIVE.values()] for q in family]
    old_y = list(range(N)) * len(POSITIVE) + [None] * (N * len(NEGATIVE))
    old_gate = ConfidenceGate.fit(legacy, old_inputs, old_y)
    fit = supervised(FIT_POS, FIT_NEG)
    cal = supervised(CAL_POS, CAL_NEG)
    aliases = {i: [t.format(i=i) for t in POS_ALIAS.values()] for i in range(N)}
    aligned = {i: [*aliases[i], *(t.format(i=i) for t in ALIGN)] for i in range(N)}
    projection_pairs = [(q, i) for i, qs in aligned.items() for q in qs]
    pool = expand(NEG_POOL)

    # Check number-masked disjointness across the train/cal/test boundaries.
    def masked(texts):
        return {"".join(c for c in _split(t)[1] if c.isalnum()) for t in texts}

    novel = masked(expand(TEST_POS) + expand(TEST_NEG))
    # Legacy unknown_id intentionally replays the exact canonical wording on out-of-registry IDs.
    original = masked([r[-1] for r in cases() if r[0] == "original" and r[2] != "unknown_id"])
    train = masked([*canonical, *pool, *fit[0], *(q for q, _ in projection_pairs)])
    assert not (train & masked(cal[0]))
    assert not ((train | masked(cal[0]) | masked(old_inputs)) & (novel | original))
    assert len(masked([q for q, _ in projection_pairs])) == len(POS_ALIAS) + len(ALIGN)
    models = {"v002_fixed": (legacy, None), "v002_gate": (legacy, old_gate)}
    matched = PromptIndex.fit(canonical, tok, encoder=enc, aliases=aligned, negatives=pool)
    matched_gate = ConfidenceGate.fit(matched, *fit)
    models["v002_matched_strict"] = (matched, matched_gate.calibrated(matched, *cal))
    models["v002_matched"] = (matched, matched_gate.calibrated(matched, *cal, max_fpr=None))
    initial = SemanticIndex.fit(
        canonical,
        tok,
        encoder=enc,
        aliases=aliases,
        scopes=[SCHEMA] * N,
        negative_pool=pool,
        hard_k=8,
        projection_pairs=projection_pairs,
    )
    first_gate = SemanticGate.fit(initial, *fit)
    models["v003_initial_strict"] = (initial, first_gate.calibrated(initial, *cal))
    models["v003_initial_balanced"] = (
        initial,
        first_gate.calibrated(initial, *cal, max_fpr=None),
    )
    for name, project, scope, k in [
        ("v003_no_ridge", False, True, 8),
        ("v003_no_scope", True, False, 8),
        ("v003_no_mining", True, True, 0),
        ("v003_no_rules", True, True, 8),
        ("v003_glossary", True, True, 8),
        ("v003", True, True, 8),
    ]:
        idx = SemanticIndex.fit(
            canonical,
            tok,
            encoder=enc,
            aliases=aligned,
            preserve_canonical=True,
            scopes=[{"v003_no_rules": SCHEMA, "v003_glossary": POLICY}.get(name, DOMAIN)] * N
            if scope
            else None,
            negative_pool=pool,
            hard_k=k,
            project=project,
            projection_pairs=projection_pairs,
        )
        gate = SemanticGate.fit(idx, *fit)
        if name == "v003":
            models["v003_uncalibrated"] = (idx, gate)
            models["v003_strict"] = (idx, gate.calibrated(idx, *cal, max_fpr=0.05))
        models[name] = (idx, gate.calibrated(idx, *cal, max_fpr=None))
    return models


def save_csv(file, rows):
    with file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def route(args):
    torch.set_num_threads(2)
    torch.manual_seed(11)
    tok = AutoTokenizer.from_pretrained(args.model or MODEL, **checkpoint_options(args.model))
    if args.encoder:

        class Local(MiniLMEncoder):
            name = args.encoder
            revision = None

        encoder = Local(local_files_only=True)
    else:
        encoder = MiniLMEncoder()
    enc = Cache(encoder)
    start = perf_counter()
    models = fit_models(tok, enc)
    print("Fit seconds", perf_counter() - start, flush=True)
    rows = cases()
    texts = [r[-1] for r in rows]
    routes = {}
    config = {"encoder": enc.fingerprint, "fields": SemanticGate.fields, "digest": digest(rows)}
    for method, (index, gate) in models.items():
        winners = index.match_many(texts, gate=gate)
        ids = np.array([-1 if o is None else o for o in winners], np.int32)
        routes[method] = ids
        config[method] = {
            "prototypes": len(index.owners),
            "threshold": gate.threshold if gate else 0.73,
            "weights": gate.weights.tolist() if gate else None,
        }
        if method == "v003":
            saved = args.out / "office"
            index.save_pretrained(saved)
            gate.save_pretrained(saved)
            _, _, docs = data(tok, SEEDS[0])
            EngramAdapter.fit_texts(docs, tok).save_pretrained(saved)
            loaded = SemanticIndex.from_pretrained(saved, tokenizer=tok, encoder=enc)
            assert winners == loaded.match_many(texts, gate=SemanticGate.from_pretrained(saved))
            config[method]["mined_forms"] = list(
                dict.fromkeys(
                    f for f, o in zip(index.forms, index.owners, strict=True) if o < 0
                )
            )
        mask = np.array([r[0] == "bilingual" for r in rows])
        pos = np.array([r[4] for r in rows])
        gold = np.array([r[3] for r in rows])
        print(
            method,
            "pos",
            (ids == gold)[pos & mask].mean(),
            "fpr",
            (ids >= 0)[~pos & mask].mean(),
            "replay",
            (ids == gold)[-N:].mean(),
            flush=True,
        )
    np.savez_compressed(args.out / "routes.npz", **routes)
    (args.out / "routing.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n"
    )
    save_csv(
        args.out / "routes.csv",
        [
            dict(
                suite=s,
                language=lang,
                family=f,
                office=i,
                positive=pos,
                numeric_oos=oos,
                query=t,
                **{m: int(ids[j]) for m, ids in routes.items()},
            )
            for j, (s, lang, f, i, pos, oos, t) in enumerate(rows)
        ],
    )


def evaluate(out, strength=1.0):
    rows = cases()
    for f in ("routing", "scores"):
        assert json.loads((out / (f + ".json")).read_text())["digest"] == digest(rows)
    scores = np.load(out / "scores.npz", allow_pickle=False)
    routes = np.load(out / "routes.npz", allow_pickle=False)
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("invalid strength")
    if strength != 1:
        out = out / f"strength{round(strength * 10)}"
        out.mkdir(exist_ok=True)
    base = scores["base_id"]
    colors = scores["colors"].tolist()
    gold = np.array([r[3] for r in rows])
    pos = np.array([r[4] for r in rows])
    oos = np.array([r[5] for r in rows])
    suites = np.array([r[0] for r in rows])
    languages = np.array([r[1] for r in rows])
    families = np.array([r[2] for r in rows])
    groups = {
        "original": suites == "original",
        "bilingual": suites == "bilingual",
        "replay": suites == "replay",
        **{l: (suites == "bilingual") & (languages == l) for l in ("en", "ja")},
    }
    for family in dict.fromkeys(families):
        groups["family/" + family] = families == family
    metrics = []
    for seed in SEEDS:
        y = scores[f"target_{seed}"]
        targets = y[gold]
        for memory in ["uniform", "residual"]:
            coefficients = scores[f"{memory}_{seed}"] * np.float32(strength)
            for method, ids in [("base", np.full(len(rows), -1)), *routes.items()]:
                pred = base.copy()
                accepted = ids >= 0
                idx = np.flatnonzero(accepted)
                owner = ids[idx]
                chosen = y[owner]
                columns = [colors.index(int(i)) for i in chosen]
                updated = scores["color_logits"][idx, columns] + coefficients[owner]
                top = scores["base_max"][idx]
                win = (updated > top) | ((updated == top) & (chosen < base[idx]))
                pred[idx[win]] = chosen[win]
                for suite, mask in groups.items():
                    p = pos & mask
                    n = ~pos & mask
                    hard = n & ~oos
                    metrics.append(
                        {
                            "suite": suite,
                            "method": method,
                            "memory": memory,
                            "seed": seed,
                            "positive": int(p.sum()),
                            "negative": int(n.sum()),
                            "same_id_negative": int(hard.sum()),
                            "correct_route": int((ids[p] == gold[p]).sum()),
                            "correct_top1": int((pred[p] == targets[p]).sum()),
                            "false_accept": int(accepted[n].sum()),
                            "false_accept_same_id": int(accepted[hard].sum()),
                            "negative_flip": int((pred[n] != base[n]).sum()),
                        }
                    )
    save_csv(out / "measurements.csv", metrics)
    summary = []
    for suite in ["original", "bilingual", "en", "ja", "replay"]:
        for memory in ("uniform", "residual"):
            for name in ("base", *routes.files):
                runs = [
                    r
                    for r in metrics
                    if r["suite"] == suite and r["method"] == name and r["memory"] == memory
                ]
                assert len(runs) == len(SEEDS)

                def rate(key, total, runs=runs):
                    denom = sum(r[total] for r in runs)
                    return 100 * sum(r[key] for r in runs) / denom if denom else None

                summary.append(
                    {
                        "suite": suite,
                        "memory": memory,
                        "method": name,
                        "positive": runs[0]["positive"],
                        "negative": runs[0]["negative"],
                        "route_pct": rate("correct_route", "positive"),
                        "top1_pct": rate("correct_top1", "positive"),
                        "false_accept_pct": rate("false_accept", "negative"),
                        "same_id_fpr_pct": rate("false_accept_same_id", "same_id_negative"),
                        "negative_flip_pct": rate("negative_flip", "negative"),
                    }
                )
    save_csv(out / "summary.csv", summary)
    for r in summary:
        if r["memory"] == "residual" and (
            r["suite"] == "bilingual" or r["method"] in ("v003", "v002_gate")
        ):
            print(*r.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder")
    p.add_argument("--strength", type=float, choices=(1.0, 1.5, 2.0), default=1.0)
    p.add_argument("--model")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--mode", choices=["route", "evaluate", "all"], default="all")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.mode != "evaluate":
        route(args)
    if args.mode != "route":
        evaluate(args.out, args.strength)
