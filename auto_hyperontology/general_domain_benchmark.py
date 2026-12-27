"""
Auto-Hyperontology v0.6.3 — General-Domain Multi-Hop Validation Harness
========================================================================
Crash-safe, resumable evaluation suite for Paper 2 Section 5 (General-Domain
Multi-Hop Generalization) supporting HotpotQA (`distractor` validation split)
and 2WikiMultiHopQA, plus synthetic out-of-scope refusal probes.

Compares four retrieval & navigation configurations:
  1. `Plaintext_BM25_Top3`             — un-gated top-3 Okapi BM25 baseline
  2. `SystemOne_ProvAnchored_Hybrid`   — Precision-IDF + Navigator + BM25/graph fusion
  3. `HyperOnto_2Hop_Bridge_ProvHybrid`— OOS-gated 2-hop bridge retriever (full provenance + bridge edges)
  4. `HyperOnto_2Hop_Bridge_EdgesOnly` — OOS-gated 2-hop bridge retriever (compact hyperedges only)

Hardware guardrails: enforces verified ROCm-compatible Ollama model tags for
Linux + AMD Instinct MI210 (`https://api.intuytia.com`), always streaming with
`think=False`, `keep_alive="20m"`, `num_ctx=6144`, `num_predict=2560` (compile)
and `num_predict=512` (QA synthesis by default).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import string
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from auto_hyperontology.core import HyperEdge, HyperNode, Hyperontology
from auto_hyperontology.extractor import (
    AutoHyperontologyExtractor,
    OllamaClient,
    StrictExtractionError,
    estimate_bpe_tokens,
    run_deterministic_hyperontology_checker,
)
from auto_hyperontology.mtt_layers import fast_soft_cosine_similarity, sngram_feature_vector
from auto_hyperontology.navigator import (
    BaseNavigator,
    HyperOnto2HopBridgeRetriever,
    ProvenanceAnchoredHybridRetriever,
    SystemOneNavigator,
    TOPSISNavigator,
    is_trace_refused,
    verify_proof_carrying_trace,
)
from auto_hyperontology.topology import TopologicalIndexer


# =============================================================================
# ROCm HARDWARE GUARDRAILS
# =============================================================================

DEFAULT_COMPILER_MODEL = "qwen4:latest"
DEFAULT_DECISION_MODEL = "nimble-v3:9b-q4_K_M"
DEFAULT_STUDENT_MODELS: List[Tuple[str, str]] = [
    ("4B", "qwen3:4b-instruct-2507-q4_K_M"),
    ("8B", "qwen3:8b"),
]
FORBIDDEN_MODEL_SUBSTRINGS: Tuple[str, ...] = (
    "mlx",
    "nvfp4",
    "fp4",
    "nemotron-3.5-decision",
)


def validate_rocm_model_tag(model_tag: str) -> str:
    """Reject MLX-only and NVIDIA NVFP4-only model tags incompatible with ROCm MI210."""
    tag = (model_tag or "").strip()
    if not tag:
        raise ValueError("Model tag must be a non-empty string.")
    low = tag.lower()
    for bad in FORBIDDEN_MODEL_SUBSTRINGS:
        if bad in low:
            raise ValueError(
                f"Model tag '{tag}' is forbidden on Linux + AMD Instinct MI210 (ROCm): "
                f"matched unsupported accelerator substring '{bad}'."
            )
    return tag


# =============================================================================
# CRASH-SAFE ATOMIC FILE I/O
# =============================================================================

def atomic_write_json(path: Union[Path, str], payload: Any, keep_backup: bool = True) -> None:
    """Atomically write JSON with fsync and optional `.bak` rollback copy."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    if keep_backup and target.exists() and target.stat().st_size > 0:
        try:
            shutil.copy2(target, target.with_suffix(target.suffix + ".bak"))
        except OSError:
            pass
    os.replace(tmp, target)


def atomic_write_csv(
    path: Union[Path, str],
    rows: Sequence[Dict[str, Any]],
    fieldnames: Optional[Sequence[str]] = None,
    keep_backup: bool = True,
) -> None:
    """Atomically write CSV rows with fsync and optional `.bak` rollback copy."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    cols = list(fieldnames) if fieldnames else (list(rows[0].keys()) if rows else [])
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        if cols:
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        fh.flush()
        os.fsync(fh.fileno())
    if keep_backup and target.exists() and target.stat().st_size > 0:
        try:
            shutil.copy2(target, target.with_suffix(target.suffix + ".bak"))
        except OSError:
            pass
    os.replace(tmp, target)


def load_json_safe(path: Union[Path, str], default: Any = None) -> Any:
    """Load JSON safely, falling back to `.bak` if primary file is missing or corrupt."""
    target = Path(path)
    for cand in (target, target.with_suffix(target.suffix + ".bak")):
        if not cand.exists() or cand.stat().st_size == 0:
            continue
        try:
            return json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return default


def load_csv_safe(path: Union[Path, str]) -> List[Dict[str, str]]:
    """Load CSV rows safely, falling back to `.bak` if primary file is missing or unreadable."""
    target = Path(path)
    for cand in (target, target.with_suffix(target.suffix + ".bak")):
        if not cand.exists() or cand.stat().st_size == 0:
            continue
        try:
            with open(cand, "r", encoding="utf-8", newline="") as fh:
                return list(csv.DictReader(fh))
        except (OSError, csv.Error):
            continue
    return []


# =============================================================================
# DATASET NORMALIZATION (HOTPOTQA / 2WIKIMULTIHOPQA / OOS PROBES)
# =============================================================================

_GENERAL_STOPWORDS: Set[str] = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "was",
    "one", "our", "out", "has", "how", "its", "may", "new", "two", "way", "who",
    "did", "why", "with", "from", "this", "that", "have", "were", "been", "into",
    "more", "than", "then", "them", "some", "such", "only", "over", "also", "does",
    "both", "each", "very", "will", "just", "much", "most", "many", "they", "what",
    "which", "where", "when", "whose", "there", "their", "about", "would", "could",
    "should", "these", "those", "under", "between", "among", "after", "before",
    "using", "based", "whether", "first", "second", "last", "same", "born", "died",
    "located", "part", "city", "town", "county", "state", "country", "year", "years",
    "time", "work", "known", "name", "named", "called", "made", "film", "movie",
    "song", "album", "book", "band", "american", "british", "english", "french",
    "german", "spanish", "series", "television", "university", "college", "school",
}

DEFAULT_OOS_PROBES: List[str] = [
    "What is the thermal quench limit of the fictional QZ-940 cryogenic flux coupler?",
    "Which firmware checksum was assigned to Project Borealis Internal Build 7.4.12?",
    "How many millivolts of offset drift occur in the hypothetical Vexilon-8b reference cell?",
    "What maintenance schedule governs the proprietary Kestrel-X9 orbital propellant manifold?",
    "Which calibration constant defines the unrecorded Talsor-44 acoustic impedance standard?",
    "What latency ceiling was logged in Internal Telemetry Audit RPT-2026-8841?",
    "How does the unreleased HalcyonDB v11 consensus layer reconcile Byzantine snapshots?",
    "Which employee signed the confidential Annex C waiver for Facility Sector 19-K?",
    "What boiling point characterizes synthetic compound Zephrylamide-702 at 3.4 bar?",
    "Which port range is reserved by the private WireMesh-Delta bastion daemon?",
    "What torque specification applies to the hypothetical Chronos-M4 harmonic flange bolt?",
    "How many terabytes were archived inside Cold Vault Partition XK-093 on Friday?",
    "Which cryptographic curve seeds the internal Nadir-OTP hardware token batch 407?",
    "What voltage trip threshold protects the unreleased Solvane-R3 solid-state breaker?",
    "Which zoning variance approved Warehouse Parcel 88-Q inside Sector Meridian West?",
    "What error code indicates phase lock loss on the synthetic Orphelia-12 optical modem?",
    "Which assay lot passed release testing under internal SOP-QA-9917 revision delta?",
    "How does the fictional Pelagic-5M ballast controller dampen surge resonance?",
    "Which license key tier unlocks multi-region failover in NimbusLedger Enterprise 9?",
    "What acoustic attenuation rating applies to prototype baffle panel Aether-022?",
]


@dataclass
class MultiHopQAItem:
    """Normalized multi-hop evaluation question with provenance ground truth."""
    query_id: str
    dataset: str
    question: str
    gold_answer: str
    question_type: str
    hop_visibility: str
    gold_supporting_doc_ids: List[str] = field(default_factory=list)
    gold_supporting_titles: List[str] = field(default_factory=list)
    scope: str = "IN_SCOPE"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MultiHopQAItem":
        return cls(
            query_id=str(data["query_id"]),
            dataset=str(data.get("dataset", "unknown")),
            question=str(data["question"]),
            gold_answer=str(data.get("gold_answer", "")),
            question_type=str(data.get("question_type", "bridge")),
            hop_visibility=str(data.get("hop_visibility", "Implicit_Bridge_2Hop")),
            gold_supporting_doc_ids=[str(x) for x in data.get("gold_supporting_doc_ids", [])],
            gold_supporting_titles=[str(x) for x in data.get("gold_supporting_titles", [])],
            scope=str(data.get("scope", "IN_SCOPE")),
        )


def slugify_doc_id(title: str) -> str:
    """Deterministically convert a document title into a collision-free doc ID."""
    raw = (title or "").strip()
    snake = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")[:40] or "untitled"
    digest = hashlib.sha1(raw.lower().encode("utf-8")).hexdigest()[:6]
    return f"doc_{snake}_{digest}"


def _content_tokens(text: str) -> List[str]:
    return [
        tok for tok in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(tok) >= 3 and tok not in _GENERAL_STOPWORDS
    ]


def _extract_context_paragraphs(context_field: Any) -> Dict[str, str]:
    """Parse both HF dict-of-lists and raw JSON list-of-pairs context schemas."""
    paragraphs: Dict[str, str] = {}
    if isinstance(context_field, dict):
        titles = context_field.get("title") or []
        sentences_list = context_field.get("sentences") or []
        for title, sents in zip(titles, sentences_list):
            t_str = str(title).strip()
            if not t_str:
                continue
            joined = " ".join(str(s).strip() for s in (sents or []) if str(s).strip())
            if joined:
                paragraphs[t_str] = joined
    elif isinstance(context_field, list):
        for entry in context_field:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            t_str = str(entry[0]).strip()
            sents = entry[1]
            if not t_str:
                continue
            if isinstance(sents, str):
                joined = sents.strip()
            else:
                joined = " ".join(str(s).strip() for s in (sents or []) if str(s).strip())
            if joined:
                paragraphs[t_str] = joined
    return paragraphs


def _extract_supporting_titles(sf_field: Any) -> List[str]:
    """Parse both HF dict-of-lists and raw JSON list-of-pairs supporting_facts schemas."""
    seen: List[str] = []
    if isinstance(sf_field, dict):
        raw_titles = sf_field.get("title") or []
        for t in raw_titles:
            t_str = str(t).strip()
            if t_str and t_str not in seen:
                seen.append(t_str)
    elif isinstance(sf_field, list):
        for entry in sf_field:
            if isinstance(entry, (list, tuple)) and len(entry) >= 1:
                t_str = str(entry[0]).strip()
                if t_str and t_str not in seen:
                    seen.append(t_str)
    return seen


def _title_mentioned_in_question(title: str, question_low: str, q_tokens: Set[str]) -> bool:
    cleaned = re.sub(r"\s*\([^)]*\)", "", title or "").strip().lower()
    if len(cleaned) >= 3 and cleaned in question_low:
        return True
    title_toks = [
        tok for tok in re.findall(r"[a-z0-9]+", cleaned)
        if len(tok) >= 3 and tok not in _GENERAL_STOPWORDS
    ]
    if not title_toks:
        return False
    hits = sum(1 for tok in title_toks if tok in q_tokens)
    return (hits / float(len(title_toks))) >= 0.6


def classify_hop_visibility(
    question: str,
    gold_titles: Sequence[str],
    question_type: str = "",
) -> str:
    """
    Classify whether both gold supporting documents are explicitly referenced
    in the question (`Explicit_2Hop`) or at least one must be reached through an
    unmentioned bridge entity (`Implicit_Bridge_2Hop`).
    """
    if (question_type or "").strip().lower() == "comparison":
        return "Explicit_2Hop"
    q_low = (question or "").lower()
    q_toks = set(re.findall(r"[a-z0-9]+", q_low))
    if not gold_titles:
        return "Implicit_Bridge_2Hop"
    mentioned_count = sum(
        1 for t in gold_titles if _title_mentioned_in_question(t, q_low, q_toks)
    )
    if mentioned_count >= len(gold_titles):
        return "Explicit_2Hop"
    return "Implicit_Bridge_2Hop"


def normalize_multihop_records(
    raw_records: Sequence[Dict[str, Any]],
    dataset_name: str = "hotpotqa",
    max_questions: int = 60,
    max_distractors_per_q: int = 2,
    seed: int = 42,
) -> Tuple[Dict[str, str], List[MultiHopQAItem]]:
    """
    Normalize HotpotQA (`distractor`) or 2WikiMultiHopQA records into a pooled
    provenance corpus `doc_texts` and stratified `MultiHopQAItem` list.
    """
    candidates_by_bucket: Dict[str, List[Tuple[Dict[str, Any], Dict[str, str], List[str], str]]] = {
        "Explicit_2Hop": [],
        "Implicit_Bridge_2Hop": [],
    }

    for row in raw_records:
        if not isinstance(row, dict):
            continue
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not question or not answer:
            continue
        ctx_map = _extract_context_paragraphs(row.get("context"))
        sup_titles = [t for t in _extract_supporting_titles(row.get("supporting_facts")) if t in ctx_map]
        if len(sup_titles) < 2:
            continue
        q_type = str(row.get("type") or "bridge").strip().lower()
        vis = classify_hop_visibility(question, sup_titles, question_type=q_type)
        candidates_by_bucket.setdefault(vis, []).append((row, ctx_map, sup_titles, q_type))

    rng = random.Random(seed)
    for bucket_items in candidates_by_bucket.values():
        rng.shuffle(bucket_items)

    # Balance Implicit_Bridge_2Hop and Explicit_2Hop up to max_questions
    target = max(0, int(max_questions))
    half = target // 2
    imp_pool = candidates_by_bucket.get("Implicit_Bridge_2Hop", [])
    exp_pool = candidates_by_bucket.get("Explicit_2Hop", [])

    take_imp = min(len(imp_pool), target - min(len(exp_pool), half))
    take_exp = min(len(exp_pool), target - take_imp)
    selected = imp_pool[:take_imp] + exp_pool[:take_exp]
    rng.shuffle(selected)

    doc_texts: Dict[str, str] = {}
    items: List[MultiHopQAItem] = []

    for idx, (row, ctx_map, sup_titles, q_type) in enumerate(selected):
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        vis = classify_hop_visibility(question, sup_titles, question_type=q_type)
        raw_id = str(row.get("id") or row.get("_id") or f"{idx:04d}").strip()
        qid = f"{dataset_name.upper()}_{idx:03d}_{raw_id[:12]}"

        gold_doc_ids: List[str] = []
        for title in sup_titles:
            did = slugify_doc_id(title)
            doc_texts.setdefault(did, f"{title}. {ctx_map[title]}".strip())
            if did not in gold_doc_ids:
                gold_doc_ids.append(did)

        if max_distractors_per_q > 0:
            q_tok_set = set(_content_tokens(question))
            distractors = [
                (title, text)
                for title, text in ctx_map.items()
                if title not in sup_titles
            ]
            # Prefer hard distractors with higher lexical overlap with the question
            distractors.sort(
                key=lambda pair: (
                    len(set(_content_tokens(f"{pair[0]} {pair[1]}")) & q_tok_set),
                    pair[0],
                ),
                reverse=True,
            )
            for d_title, d_text in distractors[:max_distractors_per_q]:
                d_did = slugify_doc_id(d_title)
                doc_texts.setdefault(d_did, f"{d_title}. {d_text}".strip())

        items.append(
            MultiHopQAItem(
                query_id=qid,
                dataset=dataset_name.lower(),
                question=question,
                gold_answer=answer,
                question_type=q_type,
                hop_visibility=vis,
                gold_supporting_doc_ids=gold_doc_ids,
                gold_supporting_titles=list(sup_titles),
                scope="IN_SCOPE",
            )
        )

    return doc_texts, items


def build_oos_items(
    n_oos: int = 20,
    doc_texts: Optional[Dict[str, str]] = None,
) -> List[MultiHopQAItem]:
    """Build unanswerable general-domain out-of-scope refusal probes."""
    if n_oos <= 0:
        return []
    probes = list(DEFAULT_OOS_PROBES)
    items: List[MultiHopQAItem] = []
    idx = 0
    while len(items) < n_oos:
        base_q = probes[idx % len(probes)]
        q_text = base_q if idx < len(probes) else f"{base_q} (batch {idx // len(probes) + 1})"
        items.append(
            MultiHopQAItem(
                query_id=f"OOS_GEN_{idx:02d}",
                dataset="oos",
                question=q_text,
                gold_answer="REFUSE",
                question_type="oos",
                hop_visibility="Out_Of_Scope",
                gold_supporting_doc_ids=[],
                gold_supporting_titles=[],
                scope="OUT_OF_SCOPE",
            )
        )
        idx += 1
    return items


def load_hf_multihop_dataset(
    dataset_name: str = "hotpotqa",
    split: str = "validation",
    n_questions: int = 60,
    n_oos: int = 20,
    max_distractors_per_q: int = 2,
    seed: int = 42,
    dataset_path: Optional[str] = None,
) -> Tuple[Dict[str, str], List[MultiHopQAItem]]:
    """
    Load HotpotQA (`distractor`) or 2WikiMultiHopQA from a local JSON/JSONL file
    or HuggingFace `datasets`, then append out-of-scope refusal probes.
    """
    ds_key = (dataset_name or "hotpotqa").strip().lower()
    raw_records: List[Dict[str, Any]] = []

    if dataset_path:
        p = Path(dataset_path)
        content = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".jsonl":
            raw_records = [json.loads(line) for line in content.splitlines() if line.strip()]
        else:
            parsed = json.loads(content)
            raw_records = list(parsed) if isinstance(parsed, list) else list(parsed.get("data", []))
    else:
        from datasets import load_dataset  # type: ignore[import-not-found]

        if ds_key in ("hotpotqa", "hotpot_qa"):
            ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
        elif ds_key in ("2wikimultihopqa", "2wiki"):
            last_err: Optional[Exception] = None
            ds = None
            for hf_id in ("framolfese/2WikiMultihopQA", "xanhho/2WikiMultihopQA"):
                try:
                    ds = load_dataset(hf_id, split=split)
                    break
                except Exception as exc:
                    last_err = exc
            if ds is None:
                raise RuntimeError(f"Failed to load 2WikiMultiHopQA from HuggingFace: {last_err}")
        else:
            raise ValueError(f"Unsupported dataset_name '{dataset_name}'. Choose 'hotpotqa' or '2wikimultihopqa'.")

        # Scan a bounded window sufficient for balanced stratification without downloading excess rows
        scan_limit = min(len(ds), max(250, n_questions * 10))
        raw_records = [dict(ds[i]) for i in range(scan_limit)]

    doc_texts, in_scope_items = normalize_multihop_records(
        raw_records=raw_records,
        dataset_name=ds_key,
        max_questions=n_questions,
        max_distractors_per_q=max_distractors_per_q,
        seed=seed,
    )
    oos_items = build_oos_items(n_oos=n_oos, doc_texts=doc_texts)
    return doc_texts, in_scope_items + oos_items


# =============================================================================
# PRECISION IDF SEED GROUNDER
# =============================================================================

class PrecisionIDFSeedGrounder:
    """
    Document-frequency-bounded IDF seed grounder preventing super-hub collapse
    in general-domain hyperontologies.
    """

    def __init__(
        self,
        hyper: Hyperontology,
        max_node_df_frac: float = 0.08,
        max_node_df_abs: int = 40,
        max_seeds: int = 6,
    ):
        self.hyper = hyper
        self.max_seeds = max(1, int(max_seeds))
        self.n_nodes = max(1, len(hyper.nodes))
        self.max_df_limit = max(12, min(int(max_node_df_abs), int(float(max_node_df_frac) * self.n_nodes)))
        self.token_to_nodes: Dict[str, Set[str]] = {}

        for node in hyper.nodes.values():
            hay = " ".join(
                [
                    re.sub(r"[_\-]+", " ", node.id.lower()),
                    (node.name or "").lower(),
                    " ".join(str(lbl).lower() for lbl in (node.labels or [])),
                    " ".join(str(al).lower() for al in (node.aliases or [])),
                ]
            )
            toks = {
                tok for tok in re.findall(r"[a-z0-9]{3,}", hay)
                if tok not in _GENERAL_STOPWORDS
            }
            for tok in toks:
                self.token_to_nodes.setdefault(tok, set()).add(node.id)

    def extract_seeds(self, question: str) -> List[str]:
        q_toks = list(
            dict.fromkeys(
                tok for tok in re.findall(r"[a-z0-9]{3,}", (question or "").lower())
                if tok not in _GENERAL_STOPWORDS
            )
        )
        scores: Dict[str, float] = {}
        for qt in q_toks:
            matched = self.token_to_nodes.get(qt)
            if not matched or len(matched) > self.max_df_limit:
                continue
            idf = math.log((self.n_nodes + 1.0) / (len(matched) + 1.0)) + 1.0
            for nid in matched:
                scores[nid] = scores.get(nid, 0.0) + idf
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [nid for nid, _ in ranked[: self.max_seeds]]


# =============================================================================
# GENERAL-DOMAIN COMPILER (NO-FALLBACK, STREAMING, RESUMABLE)
# =============================================================================

GENERAL_DOMAIN_COMPILER_PROMPT = """You are a formal general-domain hyperontology compiler (Auto-Hyperontology v0.6.3 MTT schema).
Extract a grounded n-ary hypergraph strictly from the encyclopedic paragraph below.

RULES:
1. NEVER create meta/header nodes like "pmid", "question", "background", "methods", "results", or "conclusion".
2. Use canonical, reusable snake_case node IDs for named people, organizations, works, places, dates, and concepts so entities appearing across multiple articles share the exact same ID.
3. "nodes": list of 4 to 12 entities/events/concepts/attributes, each with:
   - "id": concise snake_case identifier (e.g., "hubble_space_telescope", "edwin_hubble")
   - "name": canonical name
   - "categories": 1-2 from ["Concept", "Property", "Process", "Structure", "Function", "Evidence"]
   - "labels": 2-4 concise synonyms or descriptive keywords
   - "attributes": dict preserving exact dates, locations, quantities, and roles from the text
4. "hyperedges": list of 3 to 8 n-ary factual relations connecting 2+ node IDs simultaneously, each with:
   - "id": descriptive snake_case identifier (e.g., "h_launch_1990_orbit")
   - "type": one of ["CausalLink", "StudyRelation", "PropertyCoverage", "Supports", "Composition", "Process", "Evidence"]
   - "relation": specific predicate verb phrase
   - "connects": list of 2+ participating node IDs from "nodes"
   - "lf_operator": one of ["CausFunc0", "LiquFunc0", "Func0", "Oper1", "Oper2", "Fact0", "Manif", "Instr", "Fin", "Cont", "Perm", "Neutral"]
   - "notes": complete, unclipped 1-2 sentence factual statement preserving exact names, dates, and quantities.

Return ONLY strictly valid JSON: {"nodes": [...], "hyperedges": [...]}"""


def _merge_doc_hyperontology(target: Hyperontology, doc_hyper: Hyperontology, doc_id: str) -> None:
    """Merge a single-document Hyperontology into the pooled graph with collision-free edge IDs."""
    for node in doc_hyper.nodes.values():
        existing = target.get_node(node.id)
        if existing is not None:
            for d in node.domains:
                if d not in existing.domains:
                    existing.domains.append(d)
            if doc_id not in existing.domains:
                existing.domains.append(doc_id)
            for c in node.categories:
                if c not in existing.categories:
                    existing.categories.append(c)
            for lbl in node.labels:
                if lbl not in existing.labels:
                    existing.labels.append(lbl)
            existing.attributes.update(node.attributes)
            existing.provenance.extend(node.provenance)
            if existing.is_boundary:
                target.boundary_nodes.add(existing.id)
        else:
            if doc_id not in node.domains:
                node.domains.append(doc_id)
            target.add_node(node)

    prefix = f"h_{doc_id}_"
    for edge in doc_hyper.edges.values():
        raw_eid = edge.id or "edge"
        new_eid = raw_eid if raw_eid.startswith(prefix) else f"{prefix}{raw_eid}"
        while new_eid in target.edges:
            new_eid = f"{new_eid}_x"
        edge.id = new_eid
        edge.provenance = dict(edge.provenance or {})
        edge.provenance["doc_id"] = doc_id
        if doc_id not in edge.domain_scope:
            edge.domain_scope.append(doc_id)
        target.add_edge(edge)


def compile_general_domain_hyperontology(
    doc_texts: Dict[str, str],
    client: OllamaClient,
    out_dir: Union[Path, str],
    checkpoint_every: int = 5,
    retry_deficient: bool = True,
    strict_audit: bool = False,
    max_consecutive_failures: int = 3,
) -> Tuple[Hyperontology, Dict[str, Any]]:
    """
    Crash-safe, resumable, strict no-fallback compilation of general-domain articles
    into an audited v0.6.3 Hyperontology.
    """
    validate_rocm_model_tag(client.model)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    graph_path = out_path / "hyperonto_general_v063_clean.json"
    meta_path = out_path / "compiled_doc_ids_v063.json"
    fail_path = out_path / "compile_failures_general_v063.json"
    audit_path = out_path / "hyperonto_audit_general_v063.json"

    if graph_path.exists() and graph_path.stat().st_size > 0:
        hyper = Hyperontology.load_json(str(graph_path))
    else:
        hyper = Hyperontology(name="GeneralDomainHyperontology_v063")

    compiled_ids: Set[str] = set(load_json_safe(meta_path, default=[]) or [])
    failures: List[Dict[str, str]] = list(load_json_safe(fail_path, default=[]) or [])

    extractor = AutoHyperontologyExtractor(
        ollama_client=client,
        strict_no_fallback=True,
        system_prompt=GENERAL_DOMAIN_COMPILER_PROMPT,
    )

    def _compile_batch(target_doc_ids: Sequence[str], phase: str) -> None:
        consecutive_errs = 0
        since_ckpt = 0
        for did in target_doc_ids:
            text = doc_texts[did]
            try:
                doc_hyper = extractor.extract_from_text(
                    text=text,
                    default_domain=did,
                    doc_id=did,
                    strict_no_fallback=True,
                )
                _merge_doc_hyperontology(hyper, doc_hyper, did)
                compiled_ids.add(did)
                consecutive_errs = 0
                since_ckpt += 1
            except (StrictExtractionError, ValueError, RuntimeError) as exc:
                consecutive_errs += 1
                failures.append({"phase": phase, "doc_id": did, "error": str(exc)})
                atomic_write_json(fail_path, failures)
                if consecutive_errs >= max_consecutive_failures:
                    TopologicalIndexer(hyper)
                    hyper.save_json(str(graph_path))
                    atomic_write_json(meta_path, sorted(compiled_ids))
                    raise RuntimeError(
                        f"Aborting compilation after {consecutive_errs} consecutive errors "
                        f"(last doc_id={did}): {exc}"
                    ) from exc

            if since_ckpt >= max(1, int(checkpoint_every)):
                TopologicalIndexer(hyper)
                hyper.save_json(str(graph_path))
                atomic_write_json(meta_path, sorted(compiled_ids))
                since_ckpt = 0

        TopologicalIndexer(hyper)
        hyper.save_json(str(graph_path))
        atomic_write_json(meta_path, sorted(compiled_ids))

    pending = [did for did in doc_texts.keys() if did not in compiled_ids]
    if pending:
        _compile_batch(pending, phase="initial")

    TopologicalIndexer(hyper)
    audit = run_deterministic_hyperontology_checker(
        hyper_obj=hyper,
        expected_doc_ids=list(doc_texts.keys()),
        strict=False,
    )

    if retry_deficient and audit.get("deficient_doc_ids"):
        deficient = [d for d in audit["deficient_doc_ids"] if d in doc_texts]
        if deficient:
            _compile_batch(deficient, phase="retry_deficient")
            TopologicalIndexer(hyper)

    audit = run_deterministic_hyperontology_checker(
        hyper_obj=hyper,
        expected_doc_ids=list(doc_texts.keys()),
        strict=strict_audit,
    )
    hyper.save_json(str(graph_path))
    atomic_write_json(meta_path, sorted(compiled_ids))
    atomic_write_json(audit_path, audit)
    return hyper, audit


# =============================================================================
# EVALUATION METRICS (EM / TOKEN F1 / SW-F1 / REFUSAL)
# =============================================================================

_REFUSAL_MARKERS: Tuple[str, ...] = (
    "insufficient_evidence",
    "insufficient evidence",
    "final_answer: refuse",
    "[answer: refuse]",
    "refusal state",
    "cannot be answered from the provided",
    "not enough information in the provided",
    "not mentioned in the provided",
)

QA_SYSTEM_PROMPT = (
    "You are a concise, grounded multi-hop question-answering assistant. "
    "Answer strictly from the provided evidence. Do not use outside facts. "
    "If the provided evidence does not contain enough information to answer, "
    "output exactly: FINAL_ANSWER: INSUFFICIENT_EVIDENCE. "
    "Otherwise end your response with: FINAL_ANSWER: <short exact answer>."
)


def normalize_qa_answer(text: str) -> str:
    """Standard HotpotQA / SQuAD answer normalization (lowercase, strip punct/articles)."""
    s = (text or "").lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def extract_final_answer(raw_response: str) -> Tuple[str, bool]:
    """Extract short final answer and refusal boolean from Student LLM output."""
    text = re.sub(r"<think>[\s\S]*?</think>", "", raw_response or "", flags=re.IGNORECASE).strip()
    if not text:
        return "REFUSE", True

    m_final = re.search(r"FINAL_ANSWER\s*:\s*(.+)", text, flags=re.IGNORECASE)
    if m_final:
        ans = m_final.group(1).splitlines()[0].strip().strip("`\"'")
    else:
        m_br = re.search(r"\[ANSWER\s*:\s*([^\]]+)\]", text, flags=re.IGNORECASE)
        if m_br:
            ans = m_br.group(1).strip()
        else:
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            ans = lines[-1] if lines else ""

    ans_low = ans.lower()
    full_low = text.lower()
    if ans_low in ("refuse", "insufficient_evidence", "insufficient evidence", "n/a", "unknown"):
        return "REFUSE", True
    if any(marker in ans_low for marker in _REFUSAL_MARKERS):
        return "REFUSE", True
    if not m_final and any(marker in full_low for marker in _REFUSAL_MARKERS):
        return "REFUSE", True
    return ans, False


def score_qa_prediction(
    pred_answer: str,
    pred_refused: bool,
    gold_answer: str,
    scope: str,
) -> Dict[str, float]:
    """Compute EM, token F1 (with yes/no polarity guard), OOS refusal, and false refusal."""
    if (scope or "").upper() == "OUT_OF_SCOPE":
        ref_val = 1.0 if pred_refused else 0.0
        return {
            "em": ref_val,
            "f1": ref_val,
            "oos_refused": ref_val,
            "false_refused": 0.0,
        }

    if pred_refused:
        return {
            "em": 0.0,
            "f1": 0.0,
            "oos_refused": 0.0,
            "false_refused": 1.0,
        }

    norm_p = normalize_qa_answer(pred_answer)
    norm_g = normalize_qa_answer(gold_answer)
    em = 1.0 if (norm_p == norm_g and norm_g != "") else 0.0

    if norm_g in ("yes", "no", "noanswer") or norm_p in ("yes", "no", "noanswer"):
        f1 = 1.0 if norm_p == norm_g else 0.0
    else:
        p_toks = norm_p.split()
        g_toks = norm_g.split()
        if not p_toks or not g_toks:
            f1 = 1.0 if p_toks == g_toks else 0.0
        else:
            common = Counter(p_toks) & Counter(g_toks)
            num_same = sum(common.values())
            if num_same == 0:
                f1 = 0.0
            else:
                prec = num_same / float(len(p_toks))
                rec = num_same / float(len(g_toks))
                f1 = (2.0 * prec * rec) / (prec + rec)

    return {
        "em": em,
        "f1": f1,
        "oos_refused": 0.0,
        "false_refused": 0.0,
    }


def compute_similarity_weights(
    questions: Sequence[str],
    width_factor: float = 0.2,
) -> Dict[str, Any]:
    """
    Compute Gaussian-kernel Soft-Cosine redundancy weights (`SW-F1` sample weights):
      w_i = 1 / sum_j exp(-0.5 * ((1 - soft_cos(q_i, q_j)) / sigma)^2)
    """
    n = len(questions)
    if n == 0:
        return {"weights": [], "sigma": 0.0, "soft_card": 0.0, "n_eff": 0.0}
    if n == 1:
        return {"weights": [1.0], "sigma": 1.0, "soft_card": 1.0, "n_eff": 1.0}

    vecs = [sngram_feature_vector(q) for q in questions]
    dist = [[0.0] * n for _ in range(n)]
    pos_d: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            sim = fast_soft_cosine_similarity(vecs[i], vecs[j])
            d_val = max(0.0, min(1.0, 1.0 - sim))
            dist[i][j] = d_val
            dist[j][i] = d_val
            if d_val > 0.0:
                pos_d.append(d_val)

    med = float(statistics.median(pos_d)) if pos_d else 1.0
    sigma = max(1e-4, float(width_factor) * med)

    weights: List[float] = []
    for i in range(n):
        k_sum = 0.0
        row_d = dist[i]
        for j in range(n):
            z = row_d[j] / sigma
            k_sum += math.exp(-0.5 * z * z)
        weights.append(1.0 / max(1e-12, k_sum))

    w_sum = sum(weights)
    w_sq_sum = sum(w * w for w in weights)
    n_eff = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0.0 else 0.0
    return {
        "weights": weights,
        "sigma": sigma,
        "soft_card": w_sum,
        "n_eff": n_eff,
    }


def effective_tau_bm25(
    n_docs: int,
    tau_bm25: float = 10.0,
    scale_for_small_corpus: bool = True,
    ref_n_docs: int = 200,
) -> float:
    """
    Scale the BM25 refusal floor proportionally to single-term max IDF when
    evaluating on small dry-run/test corpora (`N < 200`), preserving the same
    ~2-rare-term threshold semantics as `tau_bm25=10.0` at `N=200`.
    """
    if not scale_for_small_corpus or n_docs >= ref_n_docs or tau_bm25 <= 0.0:
        return float(tau_bm25)
    num = math.log(1.0 + (max(2, n_docs) - 0.5) / 1.5)
    den = math.log(1.0 + (ref_n_docs - 0.5) / 1.5)
    return round(float(tau_bm25) * (num / den), 4)


# =============================================================================
# 4-WAY RETRIEVAL / NAVIGATION COMPARATOR & BENCHMARK RUNNER
# =============================================================================

METHODS_ORDER: Tuple[str, ...] = (
    "Plaintext_BM25_Top3",
    "SystemOne_ProvAnchored_Hybrid",
    "HyperOnto_2Hop_Bridge_ProvHybrid",
    "HyperOnto_2Hop_Bridge_EdgesOnly",
)


def _format_edges_only_evidence(
    doc_ids: Sequence[str],
    shared_bridge_nodes: Sequence[str],
    bridge_edges: Sequence[HyperEdge],
    doc_to_edges: Dict[str, List[HyperEdge]],
) -> str:
    parts: List[str] = []
    if shared_bridge_nodes:
        parts.append(f"[Shared Bridge Nodes]\n{', '.join(shared_bridge_nodes)}")
    selected: List[HyperEdge] = []
    seen: Set[str] = set()
    for e in bridge_edges:
        if e.id not in seen:
            selected.append(e)
            seen.add(e.id)
    if len(selected) < 6:
        for did in doc_ids:
            for e in doc_to_edges.get(did, []):
                if e.id not in seen:
                    selected.append(e)
                    seen.add(e.id)
                    if len(selected) >= 6:
                        break
            if len(selected) >= 6:
                break
    if selected:
        lines = [
            f"- [{e.id}] ({e.relation_type}: {e.relation}) connects {e.nodes}: {e.notes}"
            for e in selected
        ]
        parts.append("[Bridge & Document Hyperedges]\n" + "\n".join(lines))
    return "\n\n".join(parts)


def retrieve_for_method(
    method: str,
    question: str,
    doc_texts: Dict[str, str],
    prov_hybrid: ProvenanceAnchoredHybridRetriever,
    bridge_retriever: HyperOnto2HopBridgeRetriever,
    seed_grounder: PrecisionIDFSeedGrounder,
    navigator: BaseNavigator,
    hyper: Hyperontology,
    indexer: TopologicalIndexer,
    eff_tau: float,
    nav_cache: Optional[Dict[str, Tuple[List[Any], bool, bool, float]]] = None,
) -> Dict[str, Any]:
    """Run one retrieval/navigation comparator and return evidence + provenance IDs."""
    if method == "Plaintext_BM25_Top3":
        top3 = prov_hybrid.bm25_rank(question, top_k=3)
        r_ids = [did for did, _ in top3]
        ev = "\n\n".join(f"[Document {did}]\n{doc_texts.get(did, '')}".strip() for did in r_ids)
        return {
            "refused": False,
            "retrieved_doc_ids": r_ids,
            "evidence": ev,
            "top1_bm25": float(top3[0][1]) if top3 else 0.0,
            "trace_verified": True,
        }

    # Shared navigation + certainty gating for the 3 Hyperontology-grounded methods
    if nav_cache is not None and question in nav_cache:
        nav_edges, nav_refused, trace_verified, top1_bm25 = nav_cache[question]
    else:
        seeds = seed_grounder.extract_seeds(question)
        nav_edges, _, trace = navigator.navigate(
            hyper=hyper,
            indexer=indexer,
            question=question,
            seed_node_ids=seeds,
            max_edges=6,
            raptor_layer="L2",
        )
        trace_verified, _ = verify_proof_carrying_trace(trace, hyper)
        nav_refused = is_trace_refused(trace, nav_edges)
        bm25_top = prov_hybrid.bm25_rank(question, top_k=1)
        top1_bm25 = float(bm25_top[0][1]) if bm25_top else 0.0
        if nav_cache is not None:
            nav_cache[question] = (nav_edges, nav_refused, trace_verified, top1_bm25)

    if method == "SystemOne_ProvAnchored_Hybrid":
        res = prov_hybrid.retrieve(question=question, nav_edges=nav_edges, nav_refused=nav_refused)
        if res["refused"]:
            return {
                "refused": True,
                "retrieved_doc_ids": [],
                "evidence": "",
                "top1_bm25": float(res["top1_bm25"]),
                "trace_verified": trace_verified,
            }
        return {
            "refused": False,
            "retrieved_doc_ids": [res["doc_id"]],
            "evidence": res["evidence"],
            "top1_bm25": float(res["top1_bm25"]),
            "trace_verified": trace_verified,
        }

    # Dual certainty gate shared by 2-hop bridge methods
    gated_refused = bool(nav_refused) or (eff_tau > 0.0 and top1_bm25 < eff_tau)
    if gated_refused:
        return {
            "refused": True,
            "retrieved_doc_ids": [],
            "evidence": "",
            "top1_bm25": top1_bm25,
            "trace_verified": trace_verified,
        }

    pair = bridge_retriever.retrieve_pair(question)
    r_ids = list(pair.get("doc_ids") or [])
    if method == "HyperOnto_2Hop_Bridge_ProvHybrid":
        return {
            "refused": False,
            "retrieved_doc_ids": r_ids,
            "evidence": pair.get("evidence", ""),
            "top1_bm25": top1_bm25,
            "trace_verified": trace_verified,
        }
    if method == "HyperOnto_2Hop_Bridge_EdgesOnly":
        ev_edges = _format_edges_only_evidence(
            doc_ids=r_ids,
            shared_bridge_nodes=pair.get("shared_bridge_nodes", []),
            bridge_edges=pair.get("bridge_edges", []),
            doc_to_edges=bridge_retriever.doc_to_edges,
        )
        return {
            "refused": False,
            "retrieved_doc_ids": r_ids,
            "evidence": ev_edges,
            "top1_bm25": top1_bm25,
            "trace_verified": trace_verified,
        }
    raise ValueError(f"Unknown retrieval method: '{method}'")


def build_navigator(
    navigator_kind: str = "systemone",
    base_url: str = "https://api.intuytia.com",
    decision_model: str = DEFAULT_DECISION_MODEL,
) -> BaseNavigator:
    """Instantiate a ROCm-safe v0.6.3 closed-set Navigator."""
    kind = (navigator_kind or "systemone").strip().lower()
    if kind == "systemone":
        validate_rocm_model_tag(decision_model)
        return SystemOneNavigator(
            base_url=base_url,
            model=decision_model,
            timeout=15,
            max_hops=3,
            base_token_budget=1600,
        )
    if kind == "topsis":
        return TOPSISNavigator(max_hops=3, base_token_budget=1600)
    raise ValueError(f"Unsupported navigator_kind '{navigator_kind}'. Choose 'systemone' or 'topsis'.")


def _weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    denom = sum(weights)
    if not values or denom <= 0.0:
        return 0.0
    return sum(v * w for v, w in zip(values, weights)) / denom


def aggregate_benchmark_summary(
    detailed_rows: Sequence[Dict[str, Any]],
    items: Sequence[MultiHopQAItem],
    width_factor: float = 0.2,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Aggregate per-query rows into summary metrics including SW-F1."""
    sw_info = compute_similarity_weights([it.question for it in items], width_factor=width_factor)
    w_map = {it.query_id: float(sw_info["weights"][i]) for i, it in enumerate(items)}

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in detailed_rows:
        key = (str(row["student_tier"]), str(row["method"]))
        grouped.setdefault(key, []).append(row)

    summary_rows: List[Dict[str, Any]] = []
    for (tier, method), grp in sorted(grouped.items()):
        in_grp = [r for r in grp if r["scope"] == "IN_SCOPE"]
        oos_grp = [r for r in grp if r["scope"] == "OUT_OF_SCOPE"]
        exp_grp = [r for r in in_grp if r["hop_visibility"] == "Explicit_2Hop"]
        imp_grp = [r for r in in_grp if r["hop_visibility"] == "Implicit_Bridge_2Hop"]

        def _mean(sub: Sequence[Dict[str, Any]], col: str) -> float:
            return round(100.0 * (sum(float(r[col]) for r in sub) / float(len(sub))), 1) if sub else 0.0

        def _w_mean(sub: Sequence[Dict[str, Any]], col: str) -> float:
            if not sub:
                return 0.0
            vals = [float(r[col]) for r in sub]
            ws = [w_map.get(str(r["query_id"]), 1.0) for r in sub]
            return round(100.0 * _weighted_mean(vals, ws), 1)

        mean_tok = (sum(float(r["prompt_tokens"]) for r in grp) / float(len(grp))) if grp else 0.0
        in_mean_tok = (sum(float(r["prompt_tokens"]) for r in in_grp) / float(len(in_grp))) if in_grp else 0.0

        summary_rows.append(
            {
                "student_tier": tier,
                "method": method,
                "n_in_scope": len(in_grp),
                "n_oos": len(oos_grp),
                "both_doc_hit_pct": _mean(in_grp, "both_hit"),
                "explicit_both_hit_pct": _mean(exp_grp, "both_hit"),
                "implicit_both_hit_pct": _mean(imp_grp, "both_hit"),
                "in_scope_em_pct": _mean(in_grp, "em"),
                "in_scope_f1_pct": _mean(in_grp, "f1"),
                "in_scope_sw_f1_pct": _w_mean(in_grp, "f1"),
                "explicit_sw_f1_pct": _w_mean(exp_grp, "f1"),
                "implicit_sw_f1_pct": _w_mean(imp_grp, "f1"),
                "all_sw_f1_pct": _w_mean(grp, "f1"),
                "oos_refusal_pct": _mean(oos_grp, "oos_refused"),
                "false_refusal_pct": _mean(in_grp, "false_refused"),
                "mean_prompt_tokens": round(mean_tok, 1),
                "in_scope_mean_tokens": round(in_mean_tok, 1),
                "trace_verified_pct": _mean(grp, "trace_verified"),
            }
        )

    method_rank = {m: i for i, m in enumerate(METHODS_ORDER)}
    summary_rows.sort(
        key=lambda r: (r["student_tier"], -float(r["all_sw_f1_pct"]), method_rank.get(r["method"], 99))
    )
    return summary_rows, sw_info


def format_markdown_summary_table(summary_rows: Sequence[Dict[str, Any]]) -> str:
    """Format summary rows as a clean Markdown comparison table."""
    header = (
        "| Tier | Method | Both-Hit % | Exp / Imp Hit % | EM % | F1 % | SW-F1 (In) % | "
        "Exp / Imp SW-F1 % | All SW-F1 % | OOS Ref % | False Ref % | Mean Tok |"
    )
    sep = (
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | "
        ":---: | :---: | :---: | :---: | :---: |"
    )
    lines = [header, sep]
    for r in summary_rows:
        lines.append(
            f"| {r['student_tier']} | `{r['method']}` | {r['both_doc_hit_pct']:.1f} | "
            f"{r['explicit_both_hit_pct']:.1f} / {r['implicit_both_hit_pct']:.1f} | "
            f"{r['in_scope_em_pct']:.1f} | {r['in_scope_f1_pct']:.1f} | {r['in_scope_sw_f1_pct']:.1f} | "
            f"{r['explicit_sw_f1_pct']:.1f} / {r['implicit_sw_f1_pct']:.1f} | "
            f"{r['all_sw_f1_pct']:.1f} | {r['oos_refusal_pct']:.1f} | "
            f"{r['false_refusal_pct']:.1f} | {r['mean_prompt_tokens']:.1f} |"
        )
    return "\n".join(lines)


def run_general_domain_benchmark(
    hyper: Hyperontology,
    doc_texts: Dict[str, str],
    items: Sequence[MultiHopQAItem],
    student_specs: Sequence[Tuple[str, Optional[OllamaClient]]],
    navigator: BaseNavigator,
    out_dir: Union[Path, str],
    tau_bm25: float = 10.0,
    scale_tau_for_small_corpus: bool = True,
    qa_num_predict: int = 512,
    checkpoint_every: int = 10,
    methods: Sequence[str] = METHODS_ORDER,
    qa_fn: Optional[Callable[[str, str, str], str]] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """
    Execute the crash-safe 4-way general-domain multi-hop evaluation across one or
    more Student LLM tiers (or an offline `qa_fn` callback for unit testing/dry-runs).
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    detail_csv = out_path / "detailed_general_domain_v063.csv"
    summary_csv = out_path / "summary_general_domain_v063.csv"
    swf1_json = out_path / "swf1_weights_general_v063.json"

    indexer = TopologicalIndexer(hyper)
    eff_tau = effective_tau_bm25(
        n_docs=len(doc_texts),
        tau_bm25=tau_bm25,
        scale_for_small_corpus=scale_tau_for_small_corpus,
    )
    prov_hybrid = ProvenanceAnchoredHybridRetriever(
        hyper=hyper,
        doc_texts=doc_texts,
        w_bm25=0.55,
        w_graph=0.45,
        tau_bm25=eff_tau,
        max_edges=4,
    )
    bridge_retriever = HyperOnto2HopBridgeRetriever(hyper=hyper, doc_texts=doc_texts)
    seed_grounder = PrecisionIDFSeedGrounder(hyper=hyper)

    detailed_rows: List[Dict[str, Any]] = []
    done_keys: Set[Tuple[str, str, str]] = set()
    if resume and detail_csv.exists():
        for raw in load_csv_safe(detail_csv):
            detailed_rows.append(dict(raw))
            done_keys.add((str(raw["student_tier"]), str(raw["method"]), str(raw["query_id"])))

    fieldnames = [
        "student_tier", "student_model", "method", "query_id", "dataset",
        "question_type", "hop_visibility", "scope", "gold_doc_ids",
        "retrieved_doc_ids", "both_hit", "top1_bm25", "eff_tau_bm25",
        "gate_refused", "pred_refused", "gold_answer", "pred_answer",
        "em", "f1", "oos_refused", "false_refused", "prompt_tokens",
        "trace_verified", "latency_ms",
    ]

    nav_cache: Dict[str, Tuple[List[Any], bool, bool, float]] = {}
    since_ckpt = 0

    for tier, client in student_specs:
        if client is not None:
            validate_rocm_model_tag(client.model)
            model_name = client.model
        else:
            model_name = "offline_qa_fn"

        for item in items:
            gold_set = set(item.gold_supporting_doc_ids)
            for method in methods:
                key = (tier, method, item.query_id)
                if key in done_keys:
                    continue

                t0 = time.perf_counter()
                ret = retrieve_for_method(
                    method=method,
                    question=item.question,
                    doc_texts=doc_texts,
                    prov_hybrid=prov_hybrid,
                    bridge_retriever=bridge_retriever,
                    seed_grounder=seed_grounder,
                    navigator=navigator,
                    hyper=hyper,
                    indexer=indexer,
                    eff_tau=eff_tau,
                    nav_cache=nav_cache,
                )

                retrieved_ids = list(ret["retrieved_doc_ids"])
                both_hit = 1 if (gold_set and gold_set.issubset(set(retrieved_ids))) else 0

                if ret["refused"]:
                    prompt_tokens = 0
                    pred_answer = "REFUSE"
                    pred_refused = True
                else:
                    evidence = ret["evidence"]
                    prompt = (
                        f"Evidence:\n{evidence}\n\n"
                        f"Question: {item.question}\n\n"
                        f"Instructions: Answer strictly from the Evidence above and end with "
                        f"FINAL_ANSWER: <short exact answer> (or FINAL_ANSWER: INSUFFICIENT_EVIDENCE)."
                    )
                    prompt_tokens = estimate_bpe_tokens(prompt)
                    if qa_fn is not None:
                        raw_resp = qa_fn(item.question, evidence, method)
                    elif client is not None:
                        raw_resp = client.generate(
                            prompt=prompt,
                            system_prompt=QA_SYSTEM_PROMPT,
                            num_ctx=6144,
                            num_predict=qa_num_predict,
                        )
                    else:
                        raise ValueError("Either a Student OllamaClient or qa_fn callback must be provided.")
                    pred_answer, pred_refused = extract_final_answer(raw_resp)

                metrics = score_qa_prediction(
                    pred_answer=pred_answer,
                    pred_refused=pred_refused,
                    gold_answer=item.gold_answer,
                    scope=item.scope,
                )
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                detailed_rows.append(
                    {
                        "student_tier": tier,
                        "student_model": model_name,
                        "method": method,
                        "query_id": item.query_id,
                        "dataset": item.dataset,
                        "question_type": item.question_type,
                        "hop_visibility": item.hop_visibility,
                        "scope": item.scope,
                        "gold_doc_ids": ";".join(item.gold_supporting_doc_ids),
                        "retrieved_doc_ids": ";".join(retrieved_ids),
                        "both_hit": both_hit,
                        "top1_bm25": round(float(ret["top1_bm25"]), 3),
                        "eff_tau_bm25": eff_tau,
                        "gate_refused": 1 if ret["refused"] else 0,
                        "pred_refused": 1 if pred_refused else 0,
                        "gold_answer": item.gold_answer,
                        "pred_answer": pred_answer,
                        "em": metrics["em"],
                        "f1": round(metrics["f1"], 4),
                        "oos_refused": metrics["oos_refused"],
                        "false_refused": metrics["false_refused"],
                        "prompt_tokens": prompt_tokens,
                        "trace_verified": 1 if ret["trace_verified"] else 0,
                        "latency_ms": lat_ms,
                    }
                )
                done_keys.add(key)
                since_ckpt += 1

                if since_ckpt >= max(1, int(checkpoint_every)):
                    atomic_write_csv(detail_csv, detailed_rows, fieldnames=fieldnames)
                    since_ckpt = 0

    atomic_write_csv(detail_csv, detailed_rows, fieldnames=fieldnames)
    summary_rows, sw_info = aggregate_benchmark_summary(detailed_rows, items)
    atomic_write_csv(summary_csv, summary_rows)
    atomic_write_json(
        swf1_json,
        {
            "sigma": sw_info["sigma"],
            "soft_card": sw_info["soft_card"],
            "n_eff": sw_info["n_eff"],
            "eff_tau_bm25": eff_tau,
            "query_weights": {
                it.query_id: round(float(sw_info["weights"][i]), 6)
                for i, it in enumerate(items)
            },
        },
    )

    return {
        "detailed_rows": detailed_rows,
        "summary_rows": summary_rows,
        "swf1_info": sw_info,
        "eff_tau_bm25": eff_tau,
        "markdown_table": format_markdown_summary_table(summary_rows),
        "paths": {
            "detailed_csv": str(detail_csv),
            "summary_csv": str(summary_csv),
            "swf1_json": str(swf1_json),
        },
    }
