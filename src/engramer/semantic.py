"""Optional, scope-aware semantic routing. No neural gradients or model downloads at import."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .gate import ConfidenceGate, _sigmoid
from .projection import SemanticProjection, mine_hard_negatives
from .retrieval import PromptIndex, _split, _vectors

_FILE = "semantic_index.safetensors"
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
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


@lru_cache(maxsize=512)
def _pattern(terms):
    # Latin phrases must not match inside a word, e.g. 'rent' in 'current'.
    parts = []
    for word in terms:
        prefix = r"(?<![a-z])" if re.match("[a-z]", word) else ""
        suffix = r"(?![a-z])" if re.search("[a-z]$", word) else ""
        parts.append(prefix + re.escape(word) + suffix)
    return re.compile("|".join(parts))


def _contains(text, terms):
    return bool(terms and _pattern(terms).search(text))


def _negation_feature(text):
    # "No. 42" / "No: 42" are numbering abbreviations, not negation.
    # Keep unpunctuated "no 42 ..." conservative because it is ambiguous.
    # NFKC turns the numero sign into "No", so treat "№42" and "Nº 42" like "No. 42".
    # Consume an optional separator (including whitespace and every single-character
    # NFKC equivalent of "." or ":") before rewriting to exactly one period.
    # Do this only for explicit numero markers, not the ambiguous ordinary "no".
    text = re.sub(r"(?:\u2116|[NnＮｎ]º)(?:\s*[.:．：\u2024\ufe13\ufe52\ufe55])?", "No.", text)
    normalized = re.sub(r"(?<![a-z])no[.:]\s*(?=\d)", "number ", _normalize(text))
    return _contains(normalized, _NEGATION)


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
        if not 0 <= self.mismatch_penalty <= 1:
            raise ValueError("mismatch_penalty must lie in [0,1]")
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


def _focus(text):
    """Conservative split for common contrasts. The complete input is still embedded."""
    text = re.sub(r"^(?:not|ignore|skip|disregard)\b[^,:;.]*[,:;.]", "", text)
    text = re.split(r"[,;]\s*(?:not|rather than|instead of)\b", text, maxsplit=1)[0]
    text = re.split(r"(?:ではなくて?|じゃなくて?|でなく|を除いて)[、, ]*", text)[-1]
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

    @classmethod
    def fit_constrained(cls, index, texts, owners, *, ridge=0.01, threshold=0.5):
        """Fit with zero prototype-count weight and nonnegative lexical overlap weight.

        Changing only bucket size cannot shift the score. New competitors can
        still change the winner, margin and other evidence. lexical_dice is the
        maximum overlap over the winning owner's prototypes, so registering more
        near-duplicate aliases can still raise the score through that feature.
        Index vetoes and the optional preserve_canonical policy are unchanged.
        Ill-conditioned or nonconverged fits raise ValueError; increase ridge.
        """
        x, y = cls._training_data(index, texts, owners, ridge)
        if x.shape != (len(y), cls.size) or not np.isfinite(x).all():
            raise ValueError("expected finite semantic gate features")
        count = cls.fields.index("log_prototypes")
        lexical = cls.fields.index("lexical_dice")

        def solve(fixed):
            free = [i for i in range(cls.size) if i not in fixed]
            result = np.zeros(cls.size, dtype=np.float64)
            try:
                result[free] = cls._solve(x[:, free], y, ridge)
            except np.linalg.LinAlgError as exc:
                raise ValueError("ill-conditioned gate fit; increase ridge") from exc
            if not np.isfinite(result).all():
                raise ValueError("nonfinite gate fit; increase ridge")
            return result

        # Omit fixed coordinates from Newton solves, then restore full layout.
        w = solve({count})
        if w[lexical] < 0:
            # Strict convexity puts the constrained optimum on the boundary.
            w = solve({count, lexical})

        # Reject numerical failures instead of returning a silently nonoptimal
        # constrained fit. Count is fixed, lexical has a lower bound at zero.
        free = [i for i in range(cls.size) if i != count]
        grad = np.zeros(cls.size, dtype=np.float64)
        design = x[:, free]
        grad[free] = design.T @ (_sigmoid(design @ w[free]) - y) / len(y) + ridge * w[free]
        if w[lexical] == 0:
            grad[lexical] = min(0.0, grad[lexical])
        if not np.isfinite(grad).all() or np.linalg.norm(grad) > 1e-8:
            raise ValueError("constrained gate fit did not converge; increase ridge")
        return cls(w, threshold=threshold)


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
        aliases = aliases or {}
        if any(isinstance(v, str) for v in aliases.values()):
            raise TypeError("each alias group must be a sequence of strings")
        aliases = {k: list(v) for k, v in aliases.items()}
        scopes = [Scope()] * len(prompts) if scopes is None else list(scopes)
        if len(scopes) != len(prompts) or not all(isinstance(s, Scope) for s in scopes):
            raise ValueError("supply one Scope per prompt")
        mandatory = list(dict.fromkeys(negatives))
        seen = set(mandatory)
        pool = [text for text in dict.fromkeys(negative_pool) if text not in seen]
        base = PromptIndex.fit(
            prompts, tokenizer, encoder=encoder, aliases=aliases, negatives=mandatory + pool
        )
        originals = [
            p for i, prompt in enumerate(prompts) for p in (prompt, *aliases.get(i, ()))
        ]
        forms = [_split(t)[1] for t in originals + mandatory + pool]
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
    ):
        super().__init__(token_ids, keys, owners, vectors, vocab_hash, encoder)
        self.canonical = canonical
        self.forms = forms
        self.scopes = scopes
        self.projection = projection
        self._projected = projection(vectors) if projection is not None else vectors
        self._lex = [_shingles(f) for f in forms]
        # Only compare signatures where all eligible records share one schema.
        # Mixed schemas cannot compare a negative against a single reference.
        self._signatures = {}
        self._schema = {}
        if any(s.mismatch_penalty for s in scopes):
            for key, rows in self._buckets.items():
                schema = {scopes[owners[r]] for r in rows if owners[r] >= 0}
                if len(schema) == 1:
                    scope = schema.pop()
                    if scope.mismatch_penalty:
                        self._schema[key] = scope
                        self._signatures[key] = np.array(
                            [scope.signature(forms[i]) for i in rows], dtype=np.float32
                        )

    def candidates(self, texts):
        """Return eligible owner and semantic gate features. A veto cannot be overridden."""
        if isinstance(texts, str):
            raise TypeError("pass a sequence of questions")
        texts = list(texts)
        queries = [_split(t) for t in texts]
        unique = list(dict.fromkeys(w for key, w in queries if key in self._buckets and w))
        if not unique:
            return [(None, None)] * len(queries)
        raw = _vectors(self.encoder, unique)
        projected = self.projection(raw) if self.projection is not None else raw
        encoded = dict(zip(unique, zip(raw, projected)))
        result = []
        for original, (key, words) in zip(texts, queries, strict=True):
            rows = self._buckets.get(key)
            if not rows or not words:
                result.append((None, None))
                continue
            query, mapped = encoded[words]
            owners = self.owners[rows]
            cos = np.clip(self.vectors[rows] @ query, -1, 1)
            proj = np.clip(self._projected[rows] @ mapped, -1, 1)
            scores = 0.25 * cos + 0.75 * proj
            if key in self._schema:
                rule = self._schema[key]
                signature = np.asarray(rule.signature(words), dtype=np.float32)
                errors = np.abs(self._signatures[key] - signature).sum(axis=1)
                scores = np.maximum(-1, scores - rule.mismatch_penalty * errors)
            best = int(scores.argmax())
            owner = int(owners[best])
            top = float(scores[best])
            other = scores[owners != owner]
            gap = top - (float(other.max()) if other.size else -1.0)
            if owner < 0 or top <= 0 or gap <= 1e-7:
                result.append((None, None))
                continue
            scope = self.scopes[owner]
            if _contains(words, scope.exclude) or _contains(_focus(words), scope.conflicts):
                result.append((None, None))
                continue
            neg = scores[owners < 0]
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
                *scope.features(words),
                float(_negation_feature(original)),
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
                else f[1] >= threshold and f[3] > margin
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
            "canonical": json.dumps(self.canonical, ensure_ascii=False),
            "scopes": json.dumps([asdict(s) for s in self.scopes], ensure_ascii=False),
        }
        tensors = {"owners": self.owners, "vectors": self.vectors}
        if self.projection is not None:
            tensors["projection"] = self.projection.matrix
        save_file(tensors, path / _FILE, metadata=meta)

    @classmethod
    def from_pretrained(cls, directory, *, tokenizer, encoder):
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
        keys = [tuple(key) for key in json.loads(meta["keys"])]
        ids = json.loads(meta["tokens"])
        forms = json.loads(meta["forms"])
        scopes = [Scope(**s) for s in json.loads(meta["scopes"])]
        if (
            not ids
            or not keys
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
            or any(
                not row or any(type(i) is not int or not 0 <= i < len(tokenizer) for i in row)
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
        )
        result._check(tokenizer)
        return result
