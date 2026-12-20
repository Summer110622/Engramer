"""Optional, scope-aware semantic routing. No neural gradients or model downloads at import."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file

from .gate import ConfidenceGate
from .projection import SemanticProjection, mine_hard_negatives
from .retrieval import PromptIndex, _split, _vectors

_FILE = "semantic_index.safetensors"
_DIGIT_BEFORE_COMPAT_NO = re.compile(
    r"(?<=\d)(?=[\u00b2\u00b3\u00b9\u2070-\u209f\u00bc-\u00be\u2150-\u215e])"
)


def _separate_compat_numbers(text: str) -> str:
    if text.isascii():
        return text
    return _DIGIT_BEFORE_COMPAT_NO.sub(" ", text)


_ALNUM_NON_CJK = r"[^\W_\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
_KATAKANA = r"[\u30a0-\u30ff\uff66-\uff9f]"
_NEGATION = (
    "not",
    "no",
    "never",
    "except",
    "without",
    "instead of",
    "other than",
    "excluding",
    "isn't",
    "don't",
    "ではなく",
    "じゃなく",
    "以外",
    "を除",
    "ではない",
    "でない",
    "ないで",
)


def _normalize(s):
    return " ".join(
        unicodedata.normalize("NFKC", _separate_compat_numbers(s)).casefold().split()
    )


@lru_cache(maxsize=512)
def _pattern(terms):
    # Prevent substring matches inside alphabetic/alphanumeric words (including
    # accented letters and digit-suffixed tokens like 'no2') and inside katakana
    # compounds (e.g. 'パス' inside 'パスワード'), while allowing particle-adjacent CJK.
    parts = []
    for word in terms:
        if word == "ないで":
            parts.append(r"(?<!つ)" + re.escape(word))
            continue
        if re.match(_ALNUM_NON_CJK, word):
            prefix = rf"(?<!{_ALNUM_NON_CJK})"
        elif re.match(_KATAKANA, word):
            prefix = rf"(?<!{_KATAKANA})"
        else:
            prefix = ""
        if re.search(f"{_ALNUM_NON_CJK}$", word):
            suffix = rf"(?!{_ALNUM_NON_CJK})"
        elif re.search(f"{_KATAKANA}$", word):
            suffix = rf"(?!{_KATAKANA})"
        else:
            suffix = ""
        parts.append(prefix + re.escape(word) + suffix)
    return re.compile("|".join(parts))


def _contains(text, terms):
    return bool(terms and _pattern(terms).search(text))


@dataclass(frozen=True)
class Scope:
    """Domain terms for the expected subject, property and namespace.

    The first three fields provide soft evidence. Explicit exclude terms are vetoes.
    Use short domain terms. Conflicts are vetoes within the requested part
    of a contrast. This uses a small English/Japanese heuristic, not a parser.
    """

    entity: tuple[str, ...] = ()
    relation: tuple[str, ...] = ()
    namespace: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    mismatch_penalty: float = 0.0

    def __post_init__(self):
        if (
            isinstance(self.mismatch_penalty, bool)
            or not isinstance(self.mismatch_penalty, Real)
            or not 0 <= float(self.mismatch_penalty) <= 1
        ):
            raise ValueError("mismatch_penalty must lie in [0,1]")
        object.__setattr__(self, "mismatch_penalty", float(self.mismatch_penalty))
        for field in ("entity", "relation", "namespace", "exclude", "conflicts"):
            values = getattr(self, field)
            if not isinstance(values, (list, tuple)) or any(
                not isinstance(t, str) or not t.strip() for t in values
            ):
                raise ValueError("scope fields need lists or tuples of nonempty strings")
            object.__setattr__(self, field, tuple(dict.fromkeys(map(_normalize, values))))

    def features(self, text):
        return tuple(
            float(_contains(text, terms)) if terms else 0.5
            for terms in (self.entity, self.relation, self.namespace)
        )

    def signature(self, text):
        """Describe slot presence, not the answer or the identity of the positive row."""
        focus = _focus(text)
        return (*self.features(focus), float(_contains(focus, self.conflicts)))


_SENTENCE_SPLIT = re.compile(r"(?<!\bst)(?<!\bdr)(?<!\bmr)(?<!\bno)\.(?=\s|$)")
_LEADING_NEG = re.compile(r"^(?:not|ignore|skip|disregard|instead of|rather than)\b")


def _focus(text):
    """Conservative split for common contrasts. The complete input is still embedded."""
    if _LEADING_NEG.search(text):
        m_sent = _SENTENCE_SPLIT.search(text)
        m_punct = re.search(r"[,:;]", text)
        if m_sent and (not m_punct or m_sent.start() < m_punct.start()):
            text = text[m_sent.end() :].lstrip()
        elif m_punct:
            text = text[m_punct.end() :].lstrip()
    text = re.split(
        r"(?:[,;]\s*(?:not|rather than|instead of)|\s+(?:rather than|instead of))\b",
        text,
        maxsplit=1,
    )[0]
    ja_contrast = re.compile(r"(?:ではなくて?|じゃなくて?|でなく|を除いて)[、, ]*")
    m_ja = ja_contrast.search(text)
    if m_ja:
        marker = m_ja.group(0)
        head = text[: m_ja.start()].strip()
        tail = text[m_ja.end() :].strip()
        if not tail:
            clauses = [c.strip() for c in re.split(r"[、,]", head) if c.strip()]
            if len(clauses) >= 2:
                text = "、".join(clauses[:-1])
            else:
                text = "" if "を除いて" in marker else head
        elif re.search(r"[、,]", head):
            topic = re.split(r"[、,]", head)[:-1]
            text = f"{'、'.join(c.strip() for c in topic if c.strip())} {tail}".strip()
        else:
            text = tail
    return text.strip()


def _shingles(text):
    # Spaces and punctuation do not carry lexical evidence.
    s = "".join(c for c in text if c.isalnum())
    return {s[i : i + 2] for i in range(max(1, len(s) - 1))} if s else set()


def _overlap(left, right):
    return 2 * len(left & right) / max(1, len(left) + len(right))


class SemanticGate(ConfidenceGate):
    """L2-regularized logistic regression over interpretable retrieval features."""

    fields = (
        "intercept",
        "similarity",
        "raw_cosine",
        "owner_gap",
        "negative_cosine",
        "negative_gap",
        "log_prototypes",
        "lexical_dice",
        "prototype_variance",
        "entity",
        "relation",
        "namespace",
        "negation",
        "has_negative",
    )
    size = len(fields)
    filename = "semantic_gate.json"
    format_name = "engramer-semantic-gate-1"


class SemanticIndex(PromptIndex):
    """PromptIndex-compatible guarded router with a shared ridge projection.

    Explicit negatives are always retained. Mining operates independently inside
    each numeric bucket. Projection supervision is a sequence of (text, owner)
    pairs, separate from the classifier and calibration sets. If omitted, use aliases.
    With preserve_canonical=True an unambiguous exact normalized registration
    may bypass the learned threshold. Explicit vetoes still take precedence.
    """

    @classmethod
    def fit(
        cls,
        prompts,
        tokenizer,
        *,
        encoder,
        aliases=None,
        negatives=(),
        negative_pool=(),
        hard_k=8,
        scopes=None,
        projection_pairs=None,
        ridge=0.1,
        project=True,
        preserve_canonical=False,
    ):
        if any(isinstance(a, str) for a in (prompts, negatives, negative_pool)):
            raise TypeError("expected sequences of prompts and negative examples")
        if type(hard_k) is not int or hard_k < 0:
            raise ValueError("hard_k must be a nonnegative integer")
        prompts = list(prompts)
        if aliases is None:
            aliases = {}
        elif not isinstance(aliases, Mapping):
            raise TypeError("aliases must map canonical prompt indices to string sequences")
        if any(isinstance(v, str) for v in aliases.values()):
            raise TypeError("each alias group must be a sequence of strings")
        aliases = {k: list(v) for k, v in aliases.items()}
        scopes = [Scope()] * len(prompts) if scopes is None else list(scopes)
        if len(scopes) != len(prompts) or not all(isinstance(s, Scope) for s in scopes):
            raise ValueError("supply one Scope per prompt")
        mandatory = []
        seen_norm = set()
        for text in negatives:
            norm = _normalize(text)
            if norm not in seen_norm:
                seen_norm.add(norm)
                mandatory.append(text)
        pool = []
        for text in negative_pool:
            norm = _normalize(text)
            if norm not in seen_norm:
                seen_norm.add(norm)
                pool.append(text)
        base = PromptIndex.fit(
            prompts, tokenizer, encoder=encoder, aliases=aliases, negatives=mandatory + pool
        )
        originals = [
            p for i, prompt in enumerate(prompts) for p in (prompt, *aliases.get(i, ()))
        ]
        all_texts = originals + mandatory + pool
        forms = [_split(t)[1] for t in all_texts]
        norm_forms = [_normalize(t) for t in all_texts]
        selected = list(range(len(originals) + len(mandatory)))
        if hard_k:
            for rows in base._buckets.values():
                pos = [r for r in rows if base.owners[r] >= 0]
                neg = [r for r in rows if r >= len(forms) - len(pool)]
                if pos and neg:
                    ranked = mine_hard_negatives(base.vectors[pos], base.vectors[neg], k=hard_k)
                    selected.extend(neg[r] for r in ranked)

        projection = None
        if project:
            if projection_pairs is None:
                projection_pairs = [(a, i) for i, variants in aliases.items() for a in variants]
            # De-duplicate masked templates. Repeating a sentence for 64 IDs must
            # not multiply its statistical weight or silently dilute the ridge.
            pairs = {}
            for text, i in projection_pairs:
                if type(i) is not int or not 0 <= i < len(prompts):
                    raise ValueError("invalid owner in projection_pairs")
                key, words = _split(text)
                target_key, target = _split(prompts[i])
                if key != target_key or not words:
                    raise ValueError("projection pairs must preserve numeric identifiers")
                pairs[words, target] = None
            if pairs:
                source, target = zip(*pairs)
                x = _vectors(encoder, list(source))
                y = _vectors(encoder, list(target))
                projection = SemanticProjection.fit(x, y, ridge=ridge)
        return cls(
            base.token_ids,
            [base.keys[i] for i in selected],
            base.owners[selected],
            base.vectors[selected],
            base.vocab_hash,
            encoder,
            [forms[i] for i in selected],
            scopes,
            projection,
            [_normalize(t) for t in prompts] if preserve_canonical else None,
            norm_forms=[norm_forms[i] for i in selected],
        )

    def __init__(
        self,
        token_ids,
        keys,
        owners,
        vectors,
        vocab_hash,
        encoder,
        forms,
        scopes,
        projection,
        canonical=None,
        *,
        norm_forms=None,
    ):
        super().__init__(token_ids, keys, owners, vectors, vocab_hash, encoder)
        self.canonical = canonical
        self.forms = forms
        self._norm_forms = forms if norm_forms is None else norm_forms
        self.scopes = scopes
        self.projection = projection
        self._is_canonical = np.zeros(len(owners), dtype=bool)
        seen_owners = set()
        for idx_row, owner in enumerate(owners.tolist()):
            if owner >= 0 and owner not in seen_owners:
                seen_owners.add(owner)
                self._is_canonical[idx_row] = True
        if projection is None:
            self._projected = vectors
        else:
            # SemanticProjection maps paraphrase/query embeddings X into canonical
            # target space Y. Keep canonical rows in Y and project alias/negative rows.
            target_vecs = np.array(vectors, dtype=np.float32, copy=True)
            if (~self._is_canonical).any():
                target_vecs[~self._is_canonical] = projection(vectors[~self._is_canonical])
            self._projected = target_vecs
        self._lex = [_shingles(f) for f in forms]
        # Single-schema buckets compare all rows (including negatives) against the
        # shared schema; multi-schema buckets apply each positive owner's own penalty.
        self._signatures = {}
        self._schema = {}
        self._multi_signatures = {}
        if any(s.mismatch_penalty for s in scopes):
            for key, rows in self._buckets.items():
                schema = {scopes[owners[r]] for r in rows if owners[r] >= 0}
                if len(schema) == 1:
                    scope = schema.pop()
                    if scope.mismatch_penalty:
                        self._schema[key] = scope
                        self._signatures[key] = np.array(
                            [scope.signature(self._norm_forms[i]) for i in rows],
                            dtype=np.float32,
                        )
                elif len(schema) > 1:
                    active_rules = [s for s in schema if s.mismatch_penalty]
                    per_row = []
                    for r in rows:
                        owner = int(owners[r])
                        if owner >= 0 and scopes[owner].mismatch_penalty:
                            sig = np.asarray(
                                scopes[owner].signature(self._norm_forms[r]), dtype=np.float32
                            )
                            per_row.append((owner, [(scopes[owner], sig)]))
                        elif owner < 0 and active_rules:
                            neg_sigs = [
                                (
                                    rule,
                                    np.asarray(
                                        rule.signature(self._norm_forms[r]), dtype=np.float32
                                    ),
                                )
                                for rule in active_rules
                            ]
                            per_row.append((-1, neg_sigs))
                        else:
                            per_row.append(None)
                    self._multi_signatures[key] = per_row

    def candidates(self, texts):
        """Return eligible owner and semantic gate features. A veto cannot be overridden."""
        if isinstance(texts, str):
            raise TypeError("pass a sequence of questions")
        texts = list(texts)
        queries = [(*_split(t), _normalize(t)) for t in texts]
        unique = list(dict.fromkeys(w for key, w, _ in queries if key in self._buckets and w))
        if not unique:
            return [(None, None)] * len(queries)
        raw = _vectors(self.encoder, unique)
        projected = self.projection(raw) if self.projection is not None else raw
        encoded = dict(zip(unique, zip(raw, projected)))
        result = []
        for key, words, norm in queries:
            rows = self._buckets.get(key)
            if not rows or not words:
                result.append((None, None))
                continue
            query, mapped = encoded[words]
            owners = self.owners[rows]
            cos = np.clip(self.vectors[rows] @ query, -1, 1)
            proj = np.clip(self._projected[rows] @ mapped, -1, 1)
            # When the query literally equals a stored canonical wording, do not let
            # a paraphrase-only projection W rotate that canonical row away from 1.0.
            if self.projection is not None:
                exact_canon = np.array(
                    [self._is_canonical[r] and self._norm_forms[r] == norm for r in rows],
                    dtype=bool,
                )
                if exact_canon.any():
                    proj = np.where(exact_canon, np.maximum(cos, proj), proj)
            scores = 0.25 * cos + 0.75 * proj
            focus_norm = _focus(norm)
            if key in self._schema:
                rule = self._schema[key]
                signature = np.asarray(rule.signature(norm), dtype=np.float32)
                errors = np.abs(self._signatures[key] - signature).sum(axis=1)
                scores = np.maximum(-1, scores - rule.mismatch_penalty * errors)
            elif key in self._multi_signatures:
                scores = scores.copy()
                sig_cache = {}
                for idx_r, entry in enumerate(self._multi_signatures[key]):
                    if entry is not None:
                        _, rule_sigs = entry
                        penalties = []
                        for rule, row_sig in rule_sigs:
                            q_sig = sig_cache.get(rule)
                            if q_sig is None:
                                q_sig = np.asarray(rule.signature(norm), dtype=np.float32)
                                sig_cache[rule] = q_sig
                            err = float(np.abs(row_sig - q_sig).sum())
                            penalties.append(rule.mismatch_penalty * err)
                        scores[idx_r] = max(-1.0, float(scores[idx_r]) - min(penalties))

            # Mask explicitly vetoed positive owners before argmax so a vetoed
            # record cannot shadow an eligible runner-up in the same bucket.
            active_scores = scores
            distinct_pos = {int(o) for o in owners if o >= 0}
            vetoed = {
                o
                for o in distinct_pos
                if _contains(norm, self.scopes[o].exclude)
                or _contains(focus_norm, self.scopes[o].conflicts)
            }
            if vetoed:
                if vetoed == distinct_pos:
                    result.append((None, None))
                    continue
                active_scores = scores.copy()
                for idx_r, o in enumerate(owners.tolist()):
                    if o in vetoed:
                        active_scores[idx_r] = -np.inf

            best = int(active_scores.argmax())
            owner = int(owners[best])
            top = float(active_scores[best])
            other = active_scores[(owners != owner) & np.isfinite(active_scores)]
            gap = top - (float(other.max()) if other.size else -1.0)
            if owner < 0 or not np.isfinite(top) or top <= 0 or gap <= 1e-7:
                result.append((None, None))
                continue
            scope = self.scopes[owner]
            neg = active_scores[owners < 0]
            neg_top = float(neg.max()) if neg.size else -1.0
            mine = owners == owner
            lex = _shingles(words)
            overlap = max(_overlap(lex, self._lex[rows[i]]) for i in np.flatnonzero(mine))
            features = [
                1.0,
                top,
                float(cos[best]),
                gap,
                neg_top,
                top - neg_top,
                float(np.log1p(len(rows))),
                overlap,
                float(np.var(scores[mine])),
                *scope.features(norm),
                float(_contains(norm, _NEGATION)),
                float(bool(neg.size)),
            ]
            result.append((owner, features))
        return result

    def _trusted(self, text, owner):
        return self.canonical is not None and self.canonical[owner] == _normalize(text)

    def match_many(self, texts, *, threshold=0.73, margin=0.05, gate=None):
        if not 0 <= threshold <= 1 or not 0 <= margin <= 2:
            raise ValueError("invalid threshold or margin")
        if gate is not None and not isinstance(gate, SemanticGate):
            raise TypeError("SemanticIndex requires a SemanticGate")
        result = []
        if isinstance(texts, str):
            raise TypeError("pass a sequence of questions")
        texts = list(texts)
        for text, (owner, f) in zip(texts, self.candidates(texts), strict=True):
            if owner is None:
                result.append(None)
                continue
            # Opt-in exact replay only after ties, negative winners and explicit
            # exclusions are ruled out. Preserve every digit and its position.
            if self._trusted(text, owner):
                result.append(owner)
                continue
            accept = (
                gate.probability(f) >= gate.threshold
                if gate is not None
                else f[1] >= threshold and f[1] > 0 and f[3] > margin
            )
            result.append(owner if accept else None)
        return result

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": "engramer-semantic-1",
            "tokens": json.dumps(self.token_ids),
            "keys": json.dumps(self.keys),
            "vocab_hash": self.vocab_hash,
            "encoder": getattr(self.encoder, "fingerprint", "custom"),
            "forms": json.dumps(self.forms, ensure_ascii=False),
            "norm_forms": json.dumps(self._norm_forms, ensure_ascii=False),
            "canonical": json.dumps(self.canonical, ensure_ascii=False),
            "scopes": json.dumps([asdict(s) for s in self.scopes], ensure_ascii=False),
        }
        tensors = {"owners": self.owners, "vectors": self.vectors}
        if self.projection is not None:
            tensors["projection"] = self.projection.matrix
        save_file(tensors, path / _FILE, metadata=meta)

    @classmethod
    def from_pretrained(cls, directory, *, tokenizer, encoder):
        try:
            with safe_open(Path(directory) / _FILE, framework="numpy") as f:
                meta = f.metadata() or {}
                if meta.get("format") != "engramer-semantic-1":
                    raise ValueError("invalid semantic index")
                if meta.get("encoder") != getattr(encoder, "fingerprint", "custom"):
                    raise ValueError("index requires the same encoder")
                owners, vectors = f.get_tensor("owners"), f.get_tensor("vectors")
                projection = (
                    SemanticProjection(f.get_tensor("projection"))
                    if "projection" in list(f.keys())
                    else None
                )
        except SafetensorError as exc:
            raise ValueError("invalid semantic index") from exc
        raw_keys = json.loads(meta.get("keys", "null"))
        ids = json.loads(meta.get("tokens", "null"))
        forms = json.loads(meta.get("forms", "null"))
        raw_norm_forms = json.loads(meta["norm_forms"]) if "norm_forms" in meta else None
        raw_scopes = json.loads(meta.get("scopes", "null"))
        if (
            not isinstance(raw_keys, list)
            or not isinstance(ids, list)
            or not isinstance(forms, list)
            or (
                raw_norm_forms is not None
                and (
                    not isinstance(raw_norm_forms, list)
                    or len(raw_norm_forms) != len(forms)
                    or any(not isinstance(w, str) or not w for w in raw_norm_forms)
                )
            )
            or not isinstance(raw_scopes, list)
            or any(not isinstance(s, dict) for s in raw_scopes)
        ):
            raise ValueError("invalid semantic index data")
        keys = [tuple(key) for key in raw_keys if isinstance(key, list)]
        scopes = [Scope(**s) for s in raw_scopes]
        if (
            not ids
            or not keys
            or len(keys) != len(raw_keys)
            or len(forms) != len(keys)
            or len(scopes) != len(ids)
            or any(not isinstance(w, str) or not w for w in forms)
            or any(not isinstance(k, str) for key in keys for k in key)
            or owners.dtype != np.int64
            or owners.shape != (len(keys),)
            or owners.min() < -1
            or owners.max() >= len(ids)
            or set(owners[owners >= 0]) != set(range(len(ids)))
            or vectors.ndim != 2
            or len(vectors) != len(keys)
            or not vectors.shape[1]
            or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
            or (projection is not None and projection.matrix.shape[0] != vectors.shape[1])
            or any(
                not isinstance(row, list)
                or not row
                or any(type(i) is not int or not 0 <= i < len(tokenizer) for i in row)
                for row in ids
            )
        ):
            raise ValueError("invalid semantic index data")
        by_owner = {}
        for owner, key in zip(owners, keys, strict=True):
            if owner >= 0 and by_owner.setdefault(int(owner), key) != key:
                raise ValueError("inconsistent numeric keys for owner")
        canonical = json.loads(meta.get("canonical", "null"))
        if canonical is not None and (
            not isinstance(canonical, list)
            or len(canonical) != len(ids)
            or any(
                not isinstance(t, str) or _split(t)[0] != by_owner[i]
                for i, t in enumerate(canonical)
            )
        ):
            raise ValueError("invalid canonical prompts")
        result = cls(
            ids,
            keys,
            owners,
            vectors,
            meta["vocab_hash"],
            encoder,
            forms,
            scopes,
            projection,
            canonical,
            norm_forms=raw_norm_forms,
        )
        result._check(tokenizer)
        return result
