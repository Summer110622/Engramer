"""Test transfer to a new registry without numeric keys. No model generation.

One owner per country supplies the name of its present national capital. Only
requests answered directly by this name are in scope. Other properties,
historical questions, alternatives and verification are negative controls.
All countries compete in one empty-number bucket. Both methods get the same
canonical prompts, aliases, negative prototypes, gate-fit data and calibration
budget. SemanticIndex also uses the two names for each country as soft entity
terms, a common relation vocabulary, and its default ridge fit on the aliases.
There are no hard exclusion terms. This is a second in-domain fit, not a
zero-shot application of the office gate. Units of wording diversity are
templates, not country substitutions.

From the repository root:
PYTHONPATH=src python benchmarks/capitals003.py --encoder ../mini --model ../smol
Omit both options to load the same pinned public revisions from the Hub.
"""

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer

from engramer import (
    ConfidenceGate,
    MiniLMEncoder,
    PromptIndex,
    Scope,
    SemanticGate,
    SemanticIndex,
)

OUT = Path(__file__).resolve().parent / "results" / "v003"
MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
COUNTRIES = (
    ("Japan", "日本"),
    ("Canada", "カナダ"),
    ("France", "フランス"),
    ("Germany", "ドイツ"),
    ("Australia", "オーストラリア"),
    ("Brazil", "ブラジル"),
    ("Mexico", "メキシコ"),
    ("Kenya", "ケニア"),
    ("Norway", "ノルウェー"),
    ("Austria", "オーストリア"),
)
UNKNOWN = (
    ("Denmark", "デンマーク"),
    ("Hungary", "ハンガリー"),
    ("Poland", "ポーランド"),
    ("New Zealand", "ニュージーランド"),
)
RELATION = ("capital", "seat of government", "首都", "首府")
TARGET_FPR = 0.05
CANONICAL = "The capital of {en} is"
ALIASES = ("What is the capital city of {en}?", "{ja}の首都はどこですか？")
NEGATIVES = ("What currency is used in {en}?", "{ja}の人口は何人ですか？")

# Freeze entire families. No evaluation prompt is a prototype or a gate example.
FIT = {
    "positive": {
        "en_name": "Name the capital of {en}.",
        "en_fill": "The city serving as the capital of {en} is",
        "en_seat": "In which city is the seat of government of {en}?",
        "ja_name": "{ja}の首都の名前を教えて。",
        "ja_fill": "国名は{ja}、首都は",
        "ja_seat": "{ja}で国の政府が置かれている都市はどこ？",
    },
    "same_country_negative": {
        "en_historical": "What was the former capital of {en}?",
        "en_area": "How large is the capital of {en} in square kilometers?",
        "en_language": "Name a language spoken in {en}.",
        "en_comparison": "Is the capital of {en} its largest city?",
        "ja_historical": "{ja}の昔の首都はどこですか。",
        "ja_size": "{ja}の首都には何人住んでいますか。",
        "ja_language": "{ja}で使われている言語は？",
        "ja_alternative": "{ja}の首都以外の都市を教えて。",
    },
}
CAL = {
    "positive": {
        "en_quiz": "For the quiz, give me the name of the capital city in {en}.",
        "en_gov": "Which city is the national capital in {en}?",
        "en_name": "I need the capital for {en}.",
        "ja_quiz": "地理クイズです。{ja}の首都を答えなさい。",
        "ja_gov": "{ja}で首都になっている都市を挙げて。",
        "ja_name": "首都名を知りたい国は{ja}です。",
    },
    "same_country_negative": {
        "en_weather": "What is the climate like in the capital of {en}?",
        "en_region": "On which continent is {en}?",
        "en_alternative": "List a city in {en} other than the capital.",
        "en_mayor": "Who is the mayor of the capital city of {en}?",
        "ja_weather": "{ja}の首都はどんな気候ですか？",
        "ja_region": "{ja}の国土の広さを教えて。",
        "ja_compare": "{ja}で最も人口が多い都市は首都ですか。",
        "ja_mayor": "{ja}の首都の市長は誰？",
    },
}
TEST = {
    "positive": {
        "en_short": "{en} — capital?",
        "en_reverse": "Which city has the status of capital in {en}?",
        "en_implicit": "Where in {en} is the national government based? Give the city.",
        "en_contrast": "For {en}, I need the capital, not its population.",
        "en_context": "I'm labeling a map of {en}. Which city should I mark as the capital?",
        "en_register": "Look up the current seat of government for {en}.",
        "ja_short": "{ja}って首都どこだっけ？",
        "ja_reverse": "どの都市が首都に指定されていますか。対象国は{ja}です。",
        "ja_implicit": "{ja}の中央政府がある都市の名称を知りたいです。",
        "ja_contrast": "人口ではなく、{ja}の首都を教えてほしい。",
        "ja_context": "{ja}の地図に首都の印を付けるなら、どの街？",
        "ja_register": "現在の{ja}の首府を調べてください。",
    },
    "same_country_negative": {
        "en_postcode": "What is the postal code for the center of the capital of {en}?",
        "en_age": "When did the current capital of {en} become its capital?",
        "en_flag": "Which colours are on the flag of {en}?",
        "en_reverse": "For {en}, I need the population, not its capital.",
        "en_check": "Does the capital of {en} have a subway system?",
        "en_meta": "Translate 'the capital of {en}' into Japanese.",
        "en_other": "Name a town in {en} that is not the capital.",
        "en_time": "What time is it in the capital of {en} now?",
        "ja_postcode": "{ja}の首都の中心部の郵便番号は？",
        "ja_age": "{ja}の現在の首都はいつ首都になったの？",
        "ja_flag": "{ja}の国旗に使われている色を答えて。",
        "ja_reverse": "首都ではなく、{ja}の人口を教えてほしい。",
        "ja_check": "{ja}の首都には地下鉄が通っていますか？",
        "ja_meta": "「{ja}の首都」を英語に訳して。",
        "ja_other": "{ja}で首都ではない町の名を挙げて。",
        "ja_time": "{ja}の首都の今の時刻は？",
    },
    "unregistered": {
        "en_unknown": "Give the city that serves as the capital of {en}.",
        "en_lookup": "Capital city on file for {en}:",
        "ja_unknown": "{ja}の首都に当たる街の名前は何ですか。",
        "ja_lookup": "{ja}について登録された首都名を表示して。",
    },
}


def examples(split):
    for kind, families in split.items():
        countries = UNKNOWN if kind == "unregistered" else COUNTRIES
        for family, template in families.items():
            for i, (en, ja) in enumerate(countries):
                yield {
                    "kind": kind,
                    "family": family,
                    "language": family[:2],
                    "country": en,
                    "query": template.format(en=en, ja=ja),
                    "expected_owner": i if kind == "positive" else None,
                }


def validate():
    seen = set()
    templates = [CANONICAL, *ALIASES, *NEGATIVES]
    for split in (FIT, CAL, TEST):
        for families in split.values():
            templates.extend(families.values())
    for template in templates:
        normalized = unicodedata.normalize("NFKC", template.format(en="x", ja="x"))
        key = re.sub(r"[\W_]+", "", normalized.casefold())
        assert key not in seen and not any(c.isdigit() for c in key), template
        seen.add(key)
    assert not set(COUNTRIES).intersection(UNKNOWN)


def labels(split):
    rows = list(examples(split))
    return [r["query"] for r in rows], [r["expected_owner"] for r in rows]


def metrics(rows):
    pos = [r for r in rows if r["kind"] == "positive"]
    neg = [r for r in rows if r["kind"] == "same_country_negative"]
    unknown = [r for r in rows if r["kind"] == "unregistered"]
    correct = sum(r["route"] == r["expected_owner"] for r in pos)
    wrong = sum(r["route"] is not None and r["route"] != r["expected_owner"] for r in pos)
    fp = sum(r["route"] is not None for r in neg)
    unknown_fp = sum(r["route"] is not None for r in unknown)
    return {
        "positives": len(pos),
        "correct": correct,
        "owner_accuracy": correct / len(pos),
        "wrong": wrong,
        "wrong_owner_rate": wrong / len(pos),
        "abstained": len(pos) - correct - wrong,
        "same_country_negatives": len(neg),
        "false_accepts": fp,
        "same_country_fpr": fp / len(neg),
        "unregistered": len(unknown),
        "unregistered_false_accepts": unknown_fp,
        "unregistered_fpr": unknown_fp / len(unknown) if unknown else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", help="Optional local MiniLM directory")
    parser.add_argument("--model", help="Optional local SmolLM2 tokenizer directory")
    args = parser.parse_args()
    validate()
    torch.set_num_threads(2)
    if args.encoder:

        class LocalEncoder(MiniLMEncoder):
            name = args.encoder
            revision = None

        encoder = LocalEncoder(local_files_only=True)
    else:
        encoder = MiniLMEncoder()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model or MODEL, revision=REVISION, local_files_only=bool(args.model)
    )
    prompts = [CANONICAL.format(en=en) for en, _ in COUNTRIES]
    aliases = {
        i: [t.format(en=en, ja=ja) for t in ALIASES] for i, (en, ja) in enumerate(COUNTRIES)
    }
    negatives = [t.format(en=en, ja=ja) for en, ja in COUNTRIES for t in NEGATIVES]
    scopes = [Scope(entity=pair, relation=RELATION) for pair in COUNTRIES]
    common = {"encoder": encoder, "aliases": aliases, "negatives": negatives}
    fit, cal = labels(FIT), labels(CAL)
    methods = (
        ("v002_calibrated", PromptIndex, ConfidenceGate, {}),
        ("v003_calibrated", SemanticIndex, SemanticGate, {"scopes": scopes}),
    )
    summary = {
        "task": "Bilingual capital name requests, single bucket, retrieval only",
        "conditions": __doc__.split("From the repository")[0].strip(),
        "country_order": COUNTRIES,
        "unknown_countries": UNKNOWN,
        "families": {k: len(v) for k, v in TEST.items()},
        "positive_prototypes": len(prompts) + sum(map(len, aliases.values())),
        "negative_prototypes": len(negatives),
        "gate_fit_queries": len(fit[0]),
        "calibration_queries": len(cal[0]),
        "target_calibration_fpr": TARGET_FPR,
        "wrong_owner_denominator": "all positive queries, including rejections",
        "encoder": encoder.fingerprint,
        "tokenizer": f"{MODEL}@{REVISION}",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "methods": {},
    }
    records = []
    for method, index_cls, gate_cls, kwargs in methods:
        index = index_cls.fit(prompts, tokenizer, **common, **kwargs)
        assert set(index.keys) == {()}
        gate = gate_cls.fit(index, *fit).calibrated(index, *cal, max_fpr=TARGET_FPR)
        results = {"threshold": float(gate.threshold)}
        for name, split in (("calibration", CAL), ("test", TEST)):
            rows = list(examples(split))
            routes = index.match_many([r["query"] for r in rows], gate=gate)
            for row, route in zip(rows, routes, strict=True):
                row.update(method=method, split=name, route=route)
            results[name] = metrics(rows)
            if split is TEST:
                for language in ("en", "ja"):
                    results[language] = metrics([r for r in rows if r["language"] == language])
            records.extend(rows)
        summary["methods"][method] = results
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "capitals_queries.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (OUT / "capitals.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["methods"], indent=2))


if __name__ == "__main__":
    main()
