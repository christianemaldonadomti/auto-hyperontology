"""
Auto-Hyperontology: 4-Layer Neurosymbolic Architecture (CIC-IPN / MTT Integration)
================================================================================
Strictly enforces the Orthogonality Invariant across four partitioned subspaces:
  - Layer 1 (Pi_syn):   Sidorov syntactic n-grams (sn-grams) serialized via bifurcated
                        bracket-and-comma metalanguage mu(tau), plus Gelbukh & Batyrshin's
                        Soft Cosine Similarity over a symmetric PSD matrix S.
  - Layer 2 (Pi_lf):    Kolesnikova & Mel'cuk Meaning-Text Theory (MTT) ~65 Simple Standard
                        Lexical Functions (LFs): support-verb promotion (Oper_i, Func_i,
                        Labor_ij), operator tagging (CausFunc0, LiquFunc0, Incep, Cont, Fin,
                        Magn, AntiMagn, Fact0, etc.), and symbolic-domain bypass.
  - Layer 3 (Pi_ord):   Ordinal-Cardinal Hyperedge tuple metadata & canonical merging predicate.
  - Layer 4 (Pi_arith): OEIS A000040 prime indices, pairwise-coprime Chinese Remainder Theorem
                        (CRT) congruence keys K_CRT, and prime-jump traversal (stride Delta_s = p_s).

Zero external dependencies beyond Python standard library.
"""

from __future__ import annotations

import functools
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple, Any, Callable


# =============================================================================
# LAYER 2 CATALOG: MEL'CUK'S ~65 SIMPLE STANDARD LEXICAL FUNCTIONS (IDs 1..65)
# =============================================================================
# ID 0 is reserved for "Neutral" (plain lexical relation without specialized LF operator).
MELCUK_LEXICAL_FUNCTIONS: Dict[str, int] = {
    "Neutral": 0,
    # --- Paradigmatic LFs ---
    "Syn": 1,
    "Anti": 2,
    "Conv21": 3,
    "Conv321": 4,
    "Gener": 5,
    "S0": 6,
    "S1": 7,
    "S2": 8,
    "S3": 9,
    "S_instr": 10,
    "S_loc": 11,
    "S_res": 12,
    "S_mod": 13,
    "A0": 14,
    "A1": 15,
    "A2": 16,
    "V0": 17,
    "Adv0": 18,
    "Adv1": 19,
    "Adv2": 20,
    "Mult": 21,
    "Sing": 22,
    "Cap": 23,
    "Equip": 24,
    "Centr": 25,
    "Epit": 26,
    # --- Intensity, Polarity & Evaluation Modifiers ---
    "Magn": 27,
    "AntiMagn": 28,
    "Plus": 29,
    "Minus": 30,
    "Ver": 31,
    "AntiVer": 32,
    "Bon": 33,
    "AntiBon": 34,
    # --- Syntagmatic Support Verbs ---
    "Oper1": 35,
    "Oper2": 36,
    "Oper3": 37,
    "Func0": 38,
    "Func1": 39,
    "Func2": 40,
    "Labor12": 41,
    "Labor21": 42,
    # --- Phasals (Aspectual) ---
    "Incep": 43,
    "Cont": 44,
    "Fin": 45,
    # --- Causation & Liquidation ---
    "Caus": 46,
    "CausFunc0": 47,
    "CausFunc1": 48,
    "CausOper1": 49,
    "Liqu": 50,
    "LiquFunc0": 51,
    "LiquOper1": 52,
    "Perm": 53,
    # --- Realization & Fulfillment ---
    "Real1": 54,
    "Real2": 55,
    "Fact0": 56,
    "Fact1": 57,
    "AntiFact0": 58,
    "Labreal12": 59,
    # --- Manifestation, Symptomatic, Instrumental & Spatial ---
    "Manif": 60,
    "Sympt": 61,
    "Propt": 62,
    "Instr": 63,
    "Degrad": 64,
    "Result": 65,
}

LF_ID_TO_SYMBOL: Dict[int, str] = {v: k for k, v in MELCUK_LEXICAL_FUNCTIONS.items()}

# Incompatible / opposite polarity LF pairs that must NEVER be merged canonically
_INCOMPATIBLE_LF_PAIRS = {
    frozenset({"CausFunc0", "LiquFunc0"}),
    frozenset({"Caus", "Liqu"}),
    frozenset({"CausOper1", "LiquOper1"}),
    frozenset({"Fact0", "AntiFact0"}),
    frozenset({"Ver", "AntiVer"}),
    frozenset({"Bon", "AntiBon"}),
    frozenset({"Magn", "AntiMagn"}),
    frozenset({"Plus", "Minus"}),
    frozenset({"Incep", "Fin"}),
    frozenset({"Syn", "Anti"}),
}

# Coarse LF compatibility families for Layer 3 canonical merging
_LF_FAMILY: Dict[str, str] = {
    "Caus": "CAUS",
    "CausFunc0": "CAUS",
    "CausFunc1": "CAUS",
    "CausOper1": "CAUS",
    "Liqu": "LIQU",
    "LiquFunc0": "LIQU",
    "LiquOper1": "LIQU",
    "AntiFact0": "LIQU",
    "Oper1": "SUPPORT",
    "Oper2": "SUPPORT",
    "Oper3": "SUPPORT",
    "Func0": "SUPPORT",
    "Func1": "SUPPORT",
    "Func2": "SUPPORT",
    "Labor12": "SUPPORT",
    "Labor21": "SUPPORT",
    "Neutral": "NEUTRAL",
    "Fact0": "REAL",
    "Fact1": "REAL",
    "Real1": "REAL",
    "Real2": "REAL",
    "Labreal12": "REAL",
    "Incep": "INCEP",
    "Cont": "CONT",
    "Fin": "FIN",
    "Manif": "MANIF",
    "Sympt": "MANIF",
    "Instr": "INSTR",
    "Propt": "CAUS",
    "Result": "CAUS",
    "Ver": "POS_EVAL",
    "Bon": "POS_EVAL",
    "AntiVer": "NEG_EVAL",
    "AntiBon": "NEG_EVAL",
}


def lf_classes_compatible(lf_a: str, lf_b: str) -> bool:
    """
    Layer 2/3 compatibility predicate: returns True iff two LF operators can be
    canonically merged without collapsing opposite semantic polarities.
    """
    a = (lf_a or "Neutral").strip()
    b = (lf_b or "Neutral").strip()
    if a == b:
        return True
    if frozenset({a, b}) in _INCOMPATIBLE_LF_PAIRS:
        return False
    fam_a = _LF_FAMILY.get(a, a)
    fam_b = _LF_FAMILY.get(b, b)
    if fam_a == fam_b:
        return True
    # Neutral or generic support-verb labels can merge with a more specific non-contradictory LF
    if "NEUTRAL" in (fam_a, fam_b) or "SUPPORT" in (fam_a, fam_b):
        return True
    return False


# =============================================================================
# LAYER 1 (Pi_syn): SIDOROV SN-GRAMS & GELBUKH/BATYRSHIN SOFT COSINE
# =============================================================================

_STOPWORDS_SYN = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "these",
    "those", "as", "it", "its", "or", "and", "but", "not", "el", "la", "los",
    "las", "un", "una", "de", "del", "en", "con", "por", "para", "que", "es", "son",
}

_PREP_MARKERS = {"of", "in", "on", "with", "by", "for", "from", "to", "via", "under", "during", "after", "before", "de", "en", "con", "por", "para"}
_CONJ_MARKERS = {"and", "or", "vs", "versus", "y", "o"}


def _tokenize_clause(text: str) -> List[str]:
    return [t.lower() for t in re.findall(r"[A-Za-z0-9_\-áéíóúüñÁÉÍÓÚÜÑ]+", text or "") if len(t) >= 2]


def extract_sngrams(text: str, n_max: int = 3) -> List[str]:
    """
    Extracts dependency-inspired syntactic n-grams (sn-grams, Sidorov et al.)
    serialized in bifurcated bracket-and-comma metalanguage mu(tau):
      - Linear dependency paths:   head[dep]  and  head[dep1[dep2]]
      - Bifurcated sibling trees:  head[arg1,arg2]  (e.g. verb/preposition/conjunction heads)

    Uses deterministic lightweight clause-structure heuristics so it works offline
    without requiring spaCy/Stanza models while faithfully capturing bifurcated paths.
    """
    if not text or not text.strip():
        return []

    clauses = [c.strip() for c in re.split(r"[.!?;:\n]+", text) if c.strip()]
    sngrams: List[str] = []

    for clause in clauses:
        raw_tokens = _tokenize_clause(clause)
        if not raw_tokens:
            continue

        # Build lightweight dependency links (head -> list of dependents)
        content_tokens = [t for t in raw_tokens if t not in _STOPWORDS_SYN]
        if not content_tokens:
            content_tokens = raw_tokens

        # Identify syntactic anchors: prepositions, conjunctions, and clause-central predicates
        children: Dict[str, List[str]] = {}

        # 1. Prepositional / conjunctive bifurcations in raw token stream
        for i, tok in enumerate(raw_tokens):
            if tok in _PREP_MARKERS and 0 < i < len(raw_tokens) - 1:
                left = raw_tokens[i - 1]
                right = raw_tokens[i + 1]
                if left not in _STOPWORDS_SYN and right not in _STOPWORDS_SYN:
                    children.setdefault(left, []).append(f"{tok}[{right}]")
                    sngrams.append(f"{left}[{tok}[{right}]]")
            elif tok in _CONJ_MARKERS and 0 < i < len(raw_tokens) - 1:
                left = raw_tokens[i - 1]
                right = raw_tokens[i + 1]
                if left not in _STOPWORDS_SYN and right not in _STOPWORDS_SYN:
                    pair = sorted([left, right])
                    sngrams.append(f"{tok}[{pair[0]},{pair[1]}]")

        # 2. Content-token head-dependent chains and bifurcated 3-grams
        for i in range(len(content_tokens) - 1):
            head = content_tokens[i]
            dep = content_tokens[i + 1]
            if head != dep:
                sngrams.append(f"{head}[{dep}]")
                children.setdefault(head, []).append(dep)
                if n_max >= 3 and i + 2 < len(content_tokens):
                    dep2 = content_tokens[i + 2]
                    if dep2 != dep and dep2 != head:
                        # Linear 3-gram path
                        sngrams.append(f"{head}[{dep}[{dep2}]]")
                        # Bifurcated predicate-arguments frame around middle token
                        sngrams.append(f"{dep}[{head},{dep2}]")

        # 3. Emit bifurcated multi-child frames for heads with >=2 dependents
        for head, deps in children.items():
            uniq_deps = list(dict.fromkeys(deps))
            if len(uniq_deps) >= 2 and n_max >= 3:
                sngrams.append(f"{head}[{uniq_deps[0]},{uniq_deps[1]}]")

    # Deduplicate while preserving order
    return list(dict.fromkeys(sngrams))


def normalized_edit_distance(a: str, b: str) -> float:
    """Normalized Levenshtein edit distance d_tilde_edit(a, b) in [0.0, 1.0]."""
    if a == b:
        return 0.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 1.0
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb] / float(max(la, lb))


def _sngram_token_set(s: str) -> set:
    return set(re.findall(r"[a-z0-9_áéíóúüñ]+", s.lower()))


def default_semantic_similarity(f_i: str, f_j: str) -> float:
    """
    Lightweight lexical/morphological semantic similarity sigma_sem(f_i, f_j) in [0, 1]
    combining Jaccard overlap over constituent lemmas and character 3-gram overlap.
    """
    if f_i == f_j:
        return 1.0
    toks_i = _sngram_token_set(f_i)
    toks_j = _sngram_token_set(f_j)
    if not toks_i or not toks_j:
        return 0.0
    jacc = len(toks_i & toks_j) / float(len(toks_i | toks_j))

    # Character 3-gram Jaccard for morphological variants (e.g. inhibi-t / inhibi-tion)
    g_i = {f_i[k:k+3] for k in range(max(1, len(f_i) - 2))}
    g_j = {f_j[k:k+3] for k in range(max(1, len(f_j) - 2))}
    char_jacc = len(g_i & g_j) / float(len(g_i | g_j)) if (g_i or g_j) else 0.0
    return 0.65 * jacc + 0.35 * char_jacc


def build_psd_similarity_matrix(
    features: Sequence[str],
    alpha: float = 0.5,
    semantic_fn: Optional[Callable[[str, str], float]] = None,
) -> List[List[float]]:
    """
    Constructs a symmetric, Positive Semi-Definite (PSD) feature similarity matrix S:
      S_raw[i, j] = alpha * (1 - d_tilde_edit(f_i, f_j)) + (1 - alpha) * sigma_sem(f_i, f_j)
    Guarantees PSD by normalized Gram projection:
      G = S_raw^T S_raw,  S_psd[i, j] = G[i, j] / sqrt(G[i, i] * G[j, j])
    Since G = S_raw^T S_raw is always symmetric PSD and diagonal normalization preserves PSD
    with unit diagonal S_psd[i, i] = 1.0, x^T S_psd x >= 0 holds for all x.
    """
    m = len(features)
    if m == 0:
        return []
    if m == 1:
        return [[1.0]]

    sem = semantic_fn or default_semantic_similarity
    a_w = max(0.0, min(1.0, float(alpha)))

    raw = [[0.0] * m for _ in range(m)]
    for i in range(m):
        raw[i][i] = 1.0
        for j in range(i + 1, m):
            sim_struct = 1.0 - normalized_edit_distance(features[i], features[j])
            sim_sem = sem(features[i], features[j])
            val = max(0.0, min(1.0, a_w * sim_struct + (1.0 - a_w) * sim_sem))
            raw[i][j] = val
            raw[j][i] = val

    # Gram projection: G = raw^T * raw (guaranteed symmetric PSD)
    gram = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i, m):
            s = sum(raw[k][i] * raw[k][j] for k in range(m))
            gram[i][j] = s
            gram[j][i] = s

    # Normalize diagonal to 1.0 (correlation-like PSD matrix)
    diag = [math.sqrt(max(gram[i][i], 1e-12)) for i in range(m)]
    psd = [[0.0] * m for _ in range(m)]
    for i in range(m):
        psd[i][i] = 1.0
        for j in range(i + 1, m):
            v = max(0.0, min(1.0, gram[i][j] / (diag[i] * diag[j])))
            psd[i][j] = v
            psd[j][i] = v

    return psd


@functools.lru_cache(maxsize=16384)
def sngram_feature_vector(text: str, n_max: int = 3) -> Dict[str, float]:
    """Builds a sparse feature vector over sn-grams + content unigrams for Soft Cosine."""
    sng = extract_sngrams(text or "", n_max=n_max)
    toks = [t for t in _tokenize_clause(text or "") if t not in _STOPWORDS_SYN]
    counts: Counter = Counter()
    for f in sng:
        counts[f] += 1.5  # Higher weight for structural sn-grams
    for t in toks:
        counts[t] += 1.0
    return dict(counts)


@functools.lru_cache(maxsize=32768)
def _token_trigrams(tok: str) -> frozenset:
    s = f"_{tok.lower()}_"
    return frozenset(s[i:i + 3] for i in range(max(1, len(s) - 2)))


def fast_soft_cosine_similarity(
    vec_a: Dict[str, float],
    vec_b: Dict[str, float],
    alpha: float = 0.5,
    identity_s: bool = False,
    **kwargs,
) -> float:
    if not vec_a or not vec_b:
        return 0.0
    norm_a = sum(v * v for v in vec_a.values())
    norm_b = sum(v * v for v in vec_b.values())
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    dot = 0.0
    unmatched_a = []
    for ka, va in vec_a.items():
        if ka in vec_b:
            dot += va * vec_b[ka]
        elif not identity_s:
            unmatched_a.append((ka, va, _token_trigrams(ka)))
    if not identity_s and unmatched_a:
        b_tri = [(kb, vb, _token_trigrams(kb)) for kb, vb in vec_b.items()]
        for _, va, ta in unmatched_a:
            for _, vb, tb in b_tri:
                inter = len(ta & tb)
                if inter == 0:
                    continue
                sim = inter / float(len(ta | tb))
                if sim >= 0.25:
                    dot += va * vb * sim
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    return max(0.0, min(1.0, dot / denom)) if denom > 0.0 else 0.0


def soft_cosine_similarity(
    vec_a: Dict[str, float],
    vec_b: Dict[str, float],
    alpha: float = 0.5,
    identity_s: bool = False,
    max_features: int = 48,
    **kwargs,
) -> float:
    """
    Soft Cosine Similarity using cached character-trigram similarity fallback.
    When `identity_s=True` (S = I), collapses identically to standard cosine similarity.
    """
    return fast_soft_cosine_similarity(
        vec_a=vec_a,
        vec_b=vec_b,
        alpha=alpha,
        identity_s=identity_s,
        max_features=max_features,
        **kwargs,
    )


# =============================================================================
# LAYER 2 (Pi_lf): KOLESNIKOVA / MEL'CUK LEXICAL FUNCTION CANONICALIZER
# =============================================================================

# Bilingual (EN / ES) support-verb patterns: (regex, LF_symbol)
_SUPPORT_VERB_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(?:perform(?:s|ed|ing)?|conduct(?:s|ed|ing)?|carry out|carries out|carried out|make(?:s)?|made|give(?:s)?|gave|administer(?:s|ed|ing)?|exert(?:s|ed|ing)?|pose(?:s|d)?|realiza(?:r|n|do)?|efectu[aá](?:r|n|do)?|hace(?:r|n)?|aplica(?:r|n|do)?)\s+(?:a|an|the|un|una|el|la)?\s*([a-zA-Z0-9_\-áéíóúüñ]{3,})", re.IGNORECASE), "Oper1"),
    (re.compile(r"\b(?:undergo(?:es|ing)?|underwent|receive(?:s|d|ing)?|suffer(?:s|ed|ing)?\s+from|experience(?:s|d|ing)?|somete(?:r|n)?\s+a|recibe(?:n)?|padece(?:n)?)\s+(?:a|an|the|un|una|el|la)?\s*([a-zA-Z0-9_\-áéíóúüñ]{3,})", re.IGNORECASE), "Oper2"),
    (re.compile(r"\b(?:occur(?:s|red)?|take(?:s)?\s+place|took\s+place|exist(?:s)?|arise(?:s)?|ocurre(?:n)?|tiene\s+lugar|surge(?:n)?)\s+(?:in|during|as|en|durante)?\s*(?:a|an|the|un|una)?\s*([a-zA-Z0-9_\-áéíóúüñ]{3,})", re.IGNORECASE), "Func0"),
    (re.compile(r"\b(?:subject(?:s|ed)?|expose(?:s|d)?|treat(?:s|ed)?|somete(?:n)?)\s+[a-zA-Z0-9_\-]+\s+(?:to|with|a|con)\s+(?:a|an|the|un|una)?\s*([a-zA-Z0-9_\-áéíóúüñ]{3,})", re.IGNORECASE), "Labor12"),
]

# Bilingual operator detection patterns ordered by specificity
_LF_OPERATOR_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(inhibit|inhibits|inhibited|suppress|suppresses|block|blocks|reduce|reduces|reduced|decrease|decreases|eliminate|eliminates|abolish|attenuate|attenuates|downregulate|downregulates|reverse|reverses|inhibe|suprime|bloquea|reduce|disminuye|elimina)\b", re.IGNORECASE), "LiquFunc0"),
    (re.compile(r"\b(prevent|prevents|prevented|fail|fails|failed|ineffective|contraindicated|no\s+effect|not\s+associated|impide|previene|falla|ineficaz)\b", re.IGNORECASE), "AntiFact0"),
    (re.compile(r"\b(cause|causes|caused|induce|induces|induced|trigger|triggers|activate|activates|upregulate|upregulates|promote|promotes|stimulate|stimulates|produce|produces|lead\s+to|leads\s+to|result\s+in|results\s+in|causa|induce|activa|promueve|estimula|produce|provoca)\b", re.IGNORECASE), "CausFunc0"),
    (re.compile(r"\b(initiate|initiates|begin|begins|onset|start|starts|inicia|comienza)\b", re.IGNORECASE), "Incep"),
    (re.compile(r"\b(maintain|maintains|sustain|sustains|persist|persists|continue|continues|mantiene|persiste|contin[uú]a)\b", re.IGNORECASE), "Cont"),
    (re.compile(r"\b(terminate|terminates|cease|ceases|resolve|resolves|end|ends|stop|stops|termina|cesa|resuelve)\b", re.IGNORECASE), "Fin"),
    (re.compile(r"\b(allow|allows|enable|enables|permit|permits|facilitate|facilitates|permite|habilita|facilita)\b", re.IGNORECASE), "Perm"),
    (re.compile(r"\b(present\s+with|manifest|manifests|exhibit|exhibits|show|shows|display|displays|manifiesta|presenta|exhibe)\b", re.IGNORECASE), "Manif"),
    (re.compile(r"\b(effective|efficacy|achieve|achieves|fulfill|fulfills|cure|cures|treat|treats|improve|improves|eficaz|logra|mejora|cura)\b", re.IGNORECASE), "Fact0"),
    (re.compile(r"\b(using|via|through|mediated\s+by|instrument|assay|biomarker|mediante|a\s+trav[eé]s\s+de)\b", re.IGNORECASE), "Instr"),
    (re.compile(r"\b(due\s+to|because\s+of|secondary\s+to|debido\s+a|a\s+causa\s+de)\b", re.IGNORECASE), "Propt"),
]

_LF_MODIFIER_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(significant(?:ly)?|strong(?:ly)?|severe(?:ly)?|high(?:ly)?|marked(?:ly)?|potent(?:ly)?|major|dramatic(?:ally)?|significativ[oa]|sever[oa]|alt[oa]|fuerte)\b", re.IGNORECASE), "Magn"),
    (re.compile(r"\b(mild(?:ly)?|slight(?:ly)?|weak(?:ly)?|low|minimal(?:ly)?|marginal(?:ly)?|modest(?:ly)?|leve|liger[oa]|baj[oa]|m[ií]nim[oa])\b", re.IGNORECASE), "AntiMagn"),
    (re.compile(r"\b(increase(?:s|d)?|higher|elevated|greater|more|incrementa|mayor|elevad[oa])\b", re.IGNORECASE), "Plus"),
    (re.compile(r"\b(decrease(?:s|d)?|lower|less|reduced|menor|disminuid[oa])\b", re.IGNORECASE), "Minus"),
    (re.compile(r"\b(valid|confirmed|accurate|reliable|verified|confirmad[oa]|precis[oa]|confiable)\b", re.IGNORECASE), "Ver"),
    (re.compile(r"\b(invalid|false|unreliable|spurious|falso|err[oó]neo|poco\s+confiable)\b", re.IGNORECASE), "AntiVer"),
    (re.compile(r"\b(beneficial|favorable|safe|optimal|superior|ben[eé]fic[oa]|favorable|segur[oa]|[oó]ptim[oa])\b", re.IGNORECASE), "Bon"),
    (re.compile(r"\b(adverse|toxic|harmful|detrimental|inferior|risk|advers[oa]|t[oó]xic[oa]|perjudicial)\b", re.IGNORECASE), "AntiBon"),
]

# Purely formal / symbolic detection (equations, SMILES strings, CSV/TSV rows)
_SMILES_LIKE_RE = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)\\/=#%\.]{10,}$")
_MATH_SYMBOLIC_RE = re.compile(r"^[0-9x-zA-Z\s\+\-\*/=\^\(\)\[\]\{\}_\\.,<>|]+$")


class LexicalFunctionCanonicalizer:
    """
    Layer 2 (Pi_lf) processor implementing Kolesnikova & Mel'cuk Meaning-Text Theory
    canonicalization over hyperedges and natural-language queries.
    """

    @staticmethod
    def should_bypass_lf(text: str) -> bool:
        """
        Determines whether Layer 2 MTT canonicalization should be bypassed because
        the input is purely formal symbolic notation (SMILES, raw equations, tabular rows).
        """
        if not text or not text.strip():
            return True
        stripped = text.strip()
        # SMILES chemical formula heuristic (no spaces, contains ring/bond symbols)
        if " " not in stripped and _SMILES_LIKE_RE.match(stripped) and any(ch in stripped for ch in "()=#[]"):
            return True
        # Tabular / CSV numeric row
        if ("\t" in stripped or stripped.count(",") >= 4) and len(re.findall(r"[A-Za-z]{4,}", stripped)) <= 1:
            return True
        # Pure equation without natural-language words of length >= 4
        if "=" in stripped and _MATH_SYMBOLIC_RE.match(stripped) and len(re.findall(r"[A-Za-z]{4,}", stripped)) == 0:
            return True
        return False

    def canonicalize_edge(
        self,
        relation: str,
        relation_type: str = "",
        notes: str = "",
        explicit_lf: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Canonicalizes an extracted hyperedge relation into Layer 2 MTT representation:
          - Promotes support-verb constructions (Oper1/Oper2/Func0/Labor12) to the
            predicative noun while tagging the LF operator.
          - Classifies the primary Mel'cuk LF operator & its deterministic ID (0..65).
          - Extracts intensity/evaluation LF modifiers (Magn, AntiMagn, Plus, Minus, etc.).
        """
        combined = f"{relation} {relation_type} {notes}".strip()
        if self.should_bypass_lf(combined):
            return {
                "canonical_relation": relation or "relates",
                "lf_operator": "Neutral",
                "lf_id": MELCUK_LEXICAL_FUNCTIONS["Neutral"],
                "lf_modifiers": [],
                "support_verb_promoted": False,
                "bypassed": True,
            }

        canonical_rel = (relation or "relates").strip()
        detected_lf = "Neutral"
        support_promoted = False

        # 1. Respect explicit valid LF if already supplied by Teacher LLM
        if explicit_lf and explicit_lf in MELCUK_LEXICAL_FUNCTIONS and explicit_lf != "Neutral":
            detected_lf = explicit_lf

        # 2. Support-verb promotion (Oper1, Oper2, Func0, Labor12)
        rel_clean = canonical_rel.replace("_", " ")
        for pat, lf_sym in _SUPPORT_VERB_PATTERNS:
            m = pat.search(rel_clean) or pat.search(notes or "")
            if m:
                predicative_noun = m.group(1).strip().lower()
                if predicative_noun not in _STOPWORDS_SYN and len(predicative_noun) >= 3:
                    canonical_rel = predicative_noun
                    support_promoted = True
                    if detected_lf == "Neutral":
                        detected_lf = lf_sym
                    break

        # 3. Primary operator tagging if still Neutral or generic Support
        if detected_lf in ("Neutral", "Oper1", "Oper2", "Func0", "Labor12"):
            for pat, lf_sym in _LF_OPERATOR_PATTERNS:
                if pat.search(rel_clean) or pat.search(notes or ""):
                    detected_lf = lf_sym
                    break

        # 4. Modifiers (Magn, AntiMagn, Plus, Minus, Ver, AntiVer, Bon, AntiBon)
        modifiers: List[str] = []
        for pat, mod_sym in _LF_MODIFIER_PATTERNS:
            if pat.search(combined) and mod_sym not in modifiers:
                modifiers.append(mod_sym)

        return {
            "canonical_relation": canonical_rel,
            "lf_operator": detected_lf,
            "lf_id": MELCUK_LEXICAL_FUNCTIONS.get(detected_lf, 0),
            "lf_modifiers": modifiers,
            "support_verb_promoted": support_promoted,
            "bypassed": False,
        }

    def detect_query_lf_intent(self, question: str) -> List[str]:
        """Extracts expected Mel'cuk LF operator(s) signaled by a user question."""
        if not question or self.should_bypass_lf(question):
            return []
        intents: List[str] = []
        for pat, lf_sym in _LF_OPERATOR_PATTERNS:
            if pat.search(question) and lf_sym not in intents:
                intents.append(lf_sym)
        return intents


# =============================================================================
# LAYER 4 (Pi_arith): CRT CONGRUENCE ENCODER & PRIME-JUMP TRAVERSAL
# =============================================================================

# Pairwise coprime prime moduli M_set = {m_1, m_2, m_3, m_4}
#   m_1 = 997 : structural prime product sigma(e) mod 997
#   m_2 = 97  : Mel'cuk LF ID in [0..65] < 97
#   m_3 = 31  : hyperedge cardinality kappa(e) in [0..30] < 31
#   m_4 = 13  : abstraction tier rho(e) in [0..12] < 13
# Total modulus M = 997 * 97 * 31 * 13 = 38,973,727 (fits cleanly in 32-bit int)
DEFAULT_CRT_MODULI: Tuple[int, int, int, int] = (997, 97, 31, 13)


class CRTCongruenceEncoder:
    """
    Layer 4 lossless Chinese Remainder Theorem (CRT) congruence key encoder/decoder.
    Strictly enforces the Orthogonality Invariant: each structural coordinate lives
    in its own coprime residue channel without overloading a single prime index.
    """

    def __init__(self, moduli: Tuple[int, ...] = DEFAULT_CRT_MODULI):
        # Verify pairwise coprimality
        for i in range(len(moduli)):
            for j in range(i + 1, len(moduli)):
                if math.gcd(moduli[i], moduli[j]) != 1:
                    raise ValueError(f"CRT moduli must be pairwise coprime: {moduli}")
        self.moduli = tuple(moduli)
        prod = 1
        for m in self.moduli:
            prod *= m
        self.total_modulus = prod
        self._crt_coeffs = [
            (self.total_modulus // m) * pow(self.total_modulus // m, -1, m)
            for m in self.moduli
        ]

    def encode(self, sigma_mod: int, lf_id: int, arity: int, tier: int) -> int:
        """Packs (sigma_mod, lf_id, arity, tier) losslessly into K_CRT mod M."""
        coords = (
            int(sigma_mod) % self.moduli[0],
            int(lf_id) % self.moduli[1],
            int(arity) % self.moduli[2],
            int(tier) % self.moduli[3],
        )
        key = 0
        for x_a, coeff in zip(coords, self._crt_coeffs):
            key += x_a * coeff
        return key % self.total_modulus

    def decode(self, crt_key: int) -> Tuple[int, int, int, int]:
        """Losslessly recovers (sigma_mod, lf_id, arity, tier) from K_CRT."""
        k = int(crt_key)
        return tuple(k % m for m in self.moduli)  # type: ignore[return-value]


def prime_jump_traverse(
    items: Sequence[Any],
    stride_prime: int = 3,
    max_items: Optional[int] = None,
) -> List[Any]:
    """
    Layer 4 Prime-Jump Traversal with stride Delta_s = p_s:
    Traverses `items` by stepping `(idx + stride_prime) % N`. When gcd(stride_prime, N) == 1,
    visits every element in a coprime permutation (preventing local clustering bias);
    otherwise automatically adjusts to the nearest coprime prime stride.
    """
    n = len(items)
    if n == 0:
        return []
    limit = min(n, max_items) if max_items is not None else n
    stride = max(1, int(stride_prime))
    if n > 1 and math.gcd(stride, n) != 1:
        # Pick smallest prime coprime to n
        for candidate in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43):
            if math.gcd(candidate, n) == 1:
                stride = candidate
                break
        else:
            stride = 1

    visited: List[Any] = []
    idx = 0
    for _ in range(limit):
        visited.append(items[idx])
        idx = (idx + stride) % n
    return visited
