"""
Auto-Hyperontology v0.6.0 — Decision-Model Hyperontology Navigation
===================================================================
Separates offline frontier knowledge compilation into domain-bounded
hyperontologies (H_D) from hop-bounded, proof-carrying local runtime
navigation driven by closed-set Decision Models:

  1. HeuristicNavigator     — v0.5.0 static control baseline (for ablation)
  2. DecisionTreeNavigator  — interpretable rule/CART policy + adaptive
                              RAPTOR budgeting + early out-of-scope refusal
  3. TOPSISNavigator        — Multi-Criteria Decision Analysis (MCDA)
                              Pareto hyperedge ranker across all 4 layers
  4. SystemOneNavigator     — closed-set graph router targeting Ollama's
                              native `/v1/systemone` decision endpoint
                              (with automatic fallback to DecisionTreeNavigator)

Strictly preserves the 4-Layer Orthogonality Invariant (arXiv:2612.16054):
navigators read projected coordinates from Layers 1–4 without mutating them,
and every traversal emits a deterministic Proof-Carrying NavigationTrace.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import requests

from auto_hyperontology.core import HyperEdge, Hyperontology
from auto_hyperontology.extractor import estimate_bpe_tokens, resolve_edge_doc_ids
from auto_hyperontology.mtt_layers import (
    CRTCongruenceEncoder,
    DEFAULT_CRT_MODULI,
    LexicalFunctionCanonicalizer,
    lf_classes_compatible,
    prime_jump_traverse,
    sngram_feature_vector,
    soft_cosine_similarity,
)
from auto_hyperontology.topology import TopologicalIndexer


class NavigationAction(str, Enum):
    """Strict closed-set navigation action space."""
    STOP = "STOP"
    EXPAND_1HOP = "EXPAND_1HOP"
    PRIME_JUMP = "PRIME_JUMP"
    SCALE_BUDGET = "SCALE_BUDGET"
    EARLY_REFUSE = "EARLY_REFUSE"


VALID_ACTIONS: Set[str] = {a.value for a in NavigationAction}


@dataclass
class NavigationState:
    """Read-only 4-layer orthogonal feature snapshot at traversal step t."""
    hop: int
    max_hops: int
    max_soft_cos: float
    mean_soft_cos: float
    lf_intent_match: bool
    polarity_conflict: bool
    seed_coverage: float
    distinct_domains: int
    max_raptor_tier: int
    mean_arity: float
    candidate_count: int
    selected_count: int
    estimated_tokens: int
    token_budget: int
    raptor_layer: str = "L0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class NavigationStep:
    """Single auditable step in a proof-carrying navigation trace."""
    hop: int
    action: str
    rationale: str
    state: Dict[str, Any]
    selected_edge_ids: List[str]
    crt_keys: List[int]
    lf_operators: List[str]
    target_node_id: Optional[str] = None
    new_budget: Optional[int] = None


@dataclass
class NavigationTrace:
    """Hop-bounded, proof-carrying execution trace verified by a deterministic harness."""
    navigator_name: str
    question: str
    max_hops: int
    steps: List[NavigationStep] = field(default_factory=list)
    final_action: str = NavigationAction.STOP.value
    early_refused: bool = False
    refusal_reason: str = ""
    selected_edge_ids: List[str] = field(default_factory=list)
    final_scores: Dict[str, float] = field(default_factory=dict)
    effective_token_budget: Optional[int] = None
    verified: bool = False
    verification_errors: List[str] = field(default_factory=list)

    @property
    def refused(self) -> bool:
        if self.early_refused:
            return True
        final_act = str(self.final_action or "").upper()
        if "EARLY_REFUSE" in final_act or final_act == "REFUSE":
            return True
        for st in (self.steps or []):
            act = str(getattr(st, "action", "") or "").upper()
            if "EARLY_REFUSE" in act or act == "REFUSE":
                return True
        return False

    def to_think_summary(self) -> str:
        lines = [
            f"[NAVIGATOR: {self.navigator_name} | hops={len(self.steps)}/{self.max_hops} "
            f"| final={self.final_action} | verified={self.verified}]"
        ]
        for s in self.steps:
            lines.append(
                f"  step={s.hop} action={s.action} edges={len(s.selected_edge_ids)} "
                f"max_sc={s.state.get('max_soft_cos', 0.0):.3f} "
                f"cov={s.state.get('seed_coverage', 0.0):.2f} "
                f"budget={s.state.get('token_budget')} :: {s.rationale}"
            )
        if self.early_refused:
            lines.append(f"  [EARLY_REFUSE] {self.refusal_reason}")
        return "\n".join(lines)


def is_trace_refused(trace: Any, selected_edges: Optional[Sequence[Any]] = None) -> bool:
    if hasattr(trace, "refused") and isinstance(getattr(trace, "refused"), bool):
        if trace.refused:
            return True
        if selected_edges is not None and len(selected_edges) == 0:
            return True
        return False
    steps = getattr(trace, "steps", None) or []
    for st in steps:
        act = str(getattr(st, "action", "") or "").upper()
        if "EARLY_REFUSE" in act or act == "REFUSE":
            return True
    if selected_edges is not None and len(selected_edges) == 0:
        return True
    return False


def verify_proof_carrying_trace(
    trace: NavigationTrace,
    hyper: Hyperontology,
    moduli: Tuple[int, int, int, int] = DEFAULT_CRT_MODULI,
) -> Tuple[bool, List[str]]:
    """
    Deterministic AI-safety verification harness for hop-bounded traces.
    Verifies:
      1. Strict hop bound: len(steps) <= max_hops + 1
      2. Closed-set action validity at every step
      3. Zero phantom hyperedges (every cited edge exists in H_D)
      4. Lossless CRT key round-trip integrity on every cited edge
      5. Early-refusal invariant (early_refused implies empty final slice)
    """
    errors: List[str] = []
    crt = CRTCongruenceEncoder(moduli)

    if len(trace.steps) > trace.max_hops + 1:
        errors.append(f"Hop bound exceeded: {len(trace.steps)} steps > max_hops+1 ({trace.max_hops + 1}).")

    if trace.early_refused and trace.selected_edge_ids:
        errors.append("Early-refused trace must not return selected hyperedges.")

    for step in trace.steps:
        if step.action not in VALID_ACTIONS:
            errors.append(f"Invalid closed-set action '{step.action}' at hop {step.hop}.")
        for eid in step.selected_edge_ids:
            if eid not in hyper.edges:
                errors.append(f"Phantom hyperedge '{eid}' referenced at hop {step.hop}.")

    for eid in trace.selected_edge_ids:
        edge = hyper.get_edge(eid)
        if edge is None:
            errors.append(f"Final slice contains non-existent hyperedge '{eid}'.")
            continue
        if edge.crt_key is not None and edge.crt_key >= 0:
            _, dec_lf_id, dec_arity, dec_tier = crt.decode(int(edge.crt_key))
            expected_lf = int(edge.lf_id or 0) % moduli[1]
            expected_arity = int(edge.cardinality) % moduli[2]
            expected_tier = int(edge.tier or 0) % moduli[3]
            if (dec_lf_id, dec_arity, dec_tier) != (expected_lf, expected_arity, expected_tier):
                errors.append(
                    f"CRT integrity mismatch on '{eid}': decoded {(dec_lf_id, dec_arity, dec_tier)} "
                    f"!= expected {(expected_lf, expected_arity, expected_tier)}."
                )

    trace.verified = len(errors) == 0
    trace.verification_errors = errors
    return trace.verified, errors


def _extract_state(
    question: str,
    seed_nodes: Set[str],
    candidate_edges: List[HyperEdge],
    selected_edges: List[HyperEdge],
    hop: int,
    max_hops: int,
    token_budget: int,
    raptor_layer: str,
) -> NavigationState:
    """Compute the 4-layer orthogonal state vector with zero LLM calls."""
    q_vec = sngram_feature_vector(question)
    lf_canon = LexicalFunctionCanonicalizer()
    q_lf_intents = set(lf_canon.detect_query_lf_intent(question))

    sc_scores: List[float] = []
    lf_match = False
    lf_ops: List[str] = []
    domains: Set[str] = set()
    max_tier = 0

    for edge in (selected_edges or candidate_edges):
        e_text = f"{edge.relation} {edge.notes}".strip()
        e_vec = sngram_feature_vector(e_text)
        sc_scores.append(soft_cosine_similarity(q_vec, e_vec))
        op = edge.lf_operator or "Neutral"
        lf_ops.append(op)
        if q_lf_intents and op in q_lf_intents:
            lf_match = True
        for d in (edge.domain_scope or []):
            domains.add(str(d))
        max_tier = max(max_tier, int(edge.tier or 0))

    polarity_conflict = False
    for i in range(len(lf_ops)):
        for j in range(i + 1, len(lf_ops)):
            if not lf_classes_compatible(lf_ops[i], lf_ops[j]):
                polarity_conflict = True
                break
        if polarity_conflict:
            break

    covered_seeds: Set[str] = set()
    for edge in selected_edges:
        for nid in edge.nodes:
            if nid in seed_nodes:
                covered_seeds.add(nid)
    seed_cov = (len(covered_seeds) / float(len(seed_nodes))) if seed_nodes else 0.0

    mean_arity = (
        sum(e.cardinality for e in selected_edges) / float(len(selected_edges))
        if selected_edges else 0.0
    )
    est_tokens = sum(
        estimate_bpe_tokens(f"{e.id} {e.relation} {e.notes} {' '.join(e.nodes)}") + 40
        for e in selected_edges
    )

    return NavigationState(
        hop=hop,
        max_hops=max_hops,
        max_soft_cos=round(max(sc_scores) if sc_scores else 0.0, 4),
        mean_soft_cos=round((sum(sc_scores) / len(sc_scores)) if sc_scores else 0.0, 4),
        lf_intent_match=lf_match,
        polarity_conflict=polarity_conflict,
        seed_coverage=round(seed_cov, 4),
        distinct_domains=len(domains),
        max_raptor_tier=max_tier,
        mean_arity=round(mean_arity, 2),
        candidate_count=len(candidate_edges),
        selected_count=len(selected_edges),
        estimated_tokens=est_tokens,
        token_budget=token_budget,
        raptor_layer=raptor_layer,
    )


class BaseNavigator:
    """Abstract base class for closed-set hyperontology navigators."""
    name: str = "BaseNavigator"

    def __init__(self, max_hops: int = 3, base_token_budget: int = 1600):
        self.max_hops = max(1, int(max_hops))
        self.base_token_budget = int(base_token_budget)

    def decide(self, state: NavigationState, question: str) -> Tuple[NavigationAction, str]:
        raise NotImplementedError

    def rank_edges(
        self,
        indexer: TopologicalIndexer,
        candidate_edges: List[HyperEdge],
        seed_nodes: List[str],
        question: str,
        lam: float = 0.55,
    ) -> List[Tuple[HyperEdge, float]]:
        return indexer.schedule_normalized_retrieval(
            candidate_edges=candidate_edges,
            seed_nodes=seed_nodes,
            query_text=question,
            lam=lam,
            use_soft_cosine=True,
        )

    def navigate(
        self,
        hyper: Hyperontology,
        indexer: TopologicalIndexer,
        question: str,
        seed_node_ids: Sequence[str],
        max_edges: int = 6,
        lam: float = 0.55,
        raptor_layer: str = "L0",
    ) -> Tuple[List[HyperEdge], Dict[str, float], NavigationTrace]:
        seeds: Set[str] = set(seed_node_ids)
        frontier_nodes: Set[str] = set(seeds)
        candidate_ids: Set[str] = set()
        for nid in frontier_nodes:
            for e in hyper.get_incident_edges(nid):
                candidate_ids.add(e.id)

        budget = self.base_token_budget
        trace = NavigationTrace(
            navigator_name=self.name,
            question=question,
            max_hops=self.max_hops,
            effective_token_budget=budget,
        )

        selected_edges: List[HyperEdge] = []
        scores: Dict[str, float] = {}

        for hop in range(self.max_hops + 1):
            candidates = [hyper.get_edge(eid) for eid in sorted(candidate_ids) if hyper.get_edge(eid)]
            ranked = self.rank_edges(indexer, candidates, list(seeds), question, lam=lam)
            picked = indexer.select_under_token_budget(ranked, max_edges=max_edges, token_budget=budget)
            selected_edges = [e for e, _ in picked]
            scores = {e.id: s for e, s in picked}

            state = _extract_state(
                question=question,
                seed_nodes=seeds,
                candidate_edges=candidates,
                selected_edges=selected_edges,
                hop=hop,
                max_hops=self.max_hops,
                token_budget=budget,
                raptor_layer=raptor_layer,
            )

            if hop == self.max_hops:
                action, rationale = NavigationAction.STOP, "Reached deterministic hop bound H_max."
            else:
                action, rationale = self.decide(state, question)

            step = NavigationStep(
                hop=hop,
                action=action.value,
                rationale=rationale,
                state=state.to_dict(),
                selected_edge_ids=[e.id for e in selected_edges],
                crt_keys=[int(e.crt_key or 0) for e in selected_edges],
                lf_operators=[str(e.lf_operator or "Neutral") for e in selected_edges],
                new_budget=budget,
            )
            trace.steps.append(step)

            if action == NavigationAction.EARLY_REFUSE:
                trace.final_action = action.value
                trace.early_refused = True
                trace.refusal_reason = rationale
                trace.selected_edge_ids = []
                trace.final_scores = {}
                verify_proof_carrying_trace(trace, hyper)
                return [], {}, trace

            if action == NavigationAction.STOP:
                trace.final_action = action.value
                break

            if action == NavigationAction.SCALE_BUDGET:
                budget = min(budget * 2, 4800)
                trace.effective_token_budget = budget
                step.new_budget = budget
                continue

            if action == NavigationAction.EXPAND_1HOP:
                new_nodes: Set[str] = set()
                for e in selected_edges:
                    new_nodes.update(e.nodes)
                added = new_nodes - frontier_nodes
                if not added:
                    trace.final_action = NavigationAction.STOP.value
                    break
                step.target_node_id = sorted(added)[0]
                frontier_nodes.update(added)
                for nid in added:
                    for e in hyper.get_incident_edges(nid):
                        candidate_ids.add(e.id)
                continue

            if action == NavigationAction.PRIME_JUMP:
                all_edges = list(hyper.edges.values())
                if all_edges:
                    start_idx = hop % len(all_edges)
                    rotated = all_edges[start_idx:] + all_edges[:start_idx]
                    seed_prime = indexer.prime_map.get(next(iter(sorted(seeds)), ""), 7)
                    jumped = prime_jump_traverse(rotated, stride_prime=seed_prime, max_items=max_edges)
                    for je in jumped:
                        candidate_ids.add(je.id)
                continue

        trace.selected_edge_ids = [e.id for e in selected_edges]
        trace.final_scores = scores
        trace.effective_token_budget = budget
        verify_proof_carrying_trace(trace, hyper)
        return selected_edges, scores, trace


class HeuristicNavigator(BaseNavigator):
    """Exact v0.5.0 single-step baseline (always STOPs at hop 0)."""
    name = "HeuristicNavigator_v05"

    def decide(self, state: NavigationState, question: str) -> Tuple[NavigationAction, str]:
        return NavigationAction.STOP, "Static v0.5.0 single-hop baseline."


class DecisionTreeNavigator(BaseNavigator):
    """
    Interpretable rule/CART decision policy over the 4 orthogonal layers:
      - Early out-of-scope refusal when max_soft_cos < refuse_threshold and no seeds match
      - Adaptive RAPTOR budget scaling (L2 multi-hop -> 2x token budget)
      - 1-hop expansion when seed coverage < 0.75
      - Prime-jump traversal when multi-hop synthesis spans a single domain/doc
    """
    name = "DecisionTreeNavigator"

    def __init__(
        self,
        max_hops: int = 3,
        base_token_budget: int = 1600,
        refuse_threshold: float = 0.18,
    ):
        super().__init__(max_hops=max_hops, base_token_budget=base_token_budget)
        self.refuse_threshold = float(refuse_threshold)

    def decide(self, state: NavigationState, question: str) -> Tuple[NavigationAction, str]:
        # Rule 1: Early out-of-scope refusal gate (saves 100% SLM inference cost)
        if state.candidate_count == 0 or (state.max_soft_cos < self.refuse_threshold and state.seed_coverage == 0.0):
            return (
                NavigationAction.EARLY_REFUSE,
                f"Low Layer-1 alignment (max_soft_cos={state.max_soft_cos:.3f} < {self.refuse_threshold}) with zero seed coverage.",
            )

        # Rule 2: Adaptive RAPTOR L2 budget scaling (fixes v0.5.0 1600t multi-hop cliff)
        if state.raptor_layer == "L2" and state.token_budget < 3000:
            return (
                NavigationAction.SCALE_BUDGET,
                "RAPTOR L2 multi-hop query detected under compact budget; scaling budget 2x.",
            )

        # Rule 3: Expand 1-hop neighborhood if seed coverage is incomplete
        if state.seed_coverage < 0.75 and state.hop < state.max_hops:
            return (
                NavigationAction.EXPAND_1HOP,
                f"Incomplete seed coverage ({state.seed_coverage:.2f} < 0.75); expanding 1-hop frontier.",
            )

        # Rule 4: Prime-jump for multi-hop cross-study queries stuck in 1 domain/cluster
        if state.raptor_layer == "L2" and state.distinct_domains < 2 and state.hop < state.max_hops:
            return (
                NavigationAction.PRIME_JUMP,
                "L2 synthesis constrained to <2 scopes; executing coprime prime-jump stride.",
            )

        return (
            NavigationAction.STOP,
            f"Sufficient grounded slice (max_soft_cos={state.max_soft_cos:.3f}, seed_cov={state.seed_coverage:.2f}).",
        )


class TOPSISNavigator(DecisionTreeNavigator):
    """
    Multi-Criteria Decision Analysis (TOPSIS) Navigator.
    Replaces fixed scalar lambda=0.55 with Euclidean closeness to the positive
    ideal solution across 4 orthogonal criteria:
      C1 (benefit): Layer 1 PSD Soft Cosine similarity
      C2 (benefit): Layer 2 LF operator intent alignment
      C3 (benefit): Layer 3 structural seed coverage & cardinality weight
      C4 (cost):    Layer 4 normalized token footprint
    """
    name = "TOPSISNavigator"

    def __init__(
        self,
        weights: Tuple[float, float, float, float] = (0.40, 0.20, 0.25, 0.15),
        max_hops: int = 3,
        base_token_budget: int = 1600,
        refuse_threshold: float = 0.18,
    ):
        super().__init__(max_hops=max_hops, base_token_budget=base_token_budget, refuse_threshold=refuse_threshold)
        total = sum(weights) or 1.0
        self.weights = tuple(w / total for w in weights)

    def rank_edges(
        self,
        indexer: TopologicalIndexer,
        candidate_edges: List[HyperEdge],
        seed_nodes: List[str],
        question: str,
        lam: float = 0.55,
    ) -> List[Tuple[HyperEdge, float]]:
        if not candidate_edges:
            return []
        if len(candidate_edges) == 1:
            return [(candidate_edges[0], 1.0)]

        q_vec = sngram_feature_vector(question)
        lf_canon = LexicalFunctionCanonicalizer()
        q_lf_intents = set(lf_canon.detect_query_lf_intent(question))
        seed_set = set(seed_nodes)

        matrix: List[Tuple[float, float, float, float]] = []
        for edge in candidate_edges:
            c1 = soft_cosine_similarity(q_vec, sngram_feature_vector(f"{edge.relation} {edge.notes}"))
            c2 = 1.0 if (q_lf_intents and edge.lf_operator in q_lf_intents) else (0.5 if edge.lf_operator != "Neutral" else 0.1)
            overlap = sum(1 for n in edge.nodes if n in seed_set)
            c3 = (overlap / max(1.0, float(len(seed_set)))) + 0.15 * math.log1p(edge.cardinality)
            c4 = float(estimate_bpe_tokens(f"{edge.relation} {edge.notes}") + 20)  # cost criterion
            matrix.append((c1, c2, c3, c4))

        # Vector normalization
        norms = [
            math.sqrt(sum(row[col] ** 2 for row in matrix)) or 1.0
            for col in range(4)
        ]
        weighted = [
            tuple((row[col] / norms[col]) * self.weights[col] for col in range(4))
            for row in matrix
        ]

        # Ideal best (max for C1..C3, min for C4) & ideal worst (min for C1..C3, max for C4)
        ideal_best = (
            max(r[0] for r in weighted),
            max(r[1] for r in weighted),
            max(r[2] for r in weighted),
            min(r[3] for r in weighted),
        )
        ideal_worst = (
            min(r[0] for r in weighted),
            min(r[1] for r in weighted),
            min(r[2] for r in weighted),
            max(r[3] for r in weighted),
        )

        scored: List[Tuple[HyperEdge, float]] = []
        for edge, r in zip(candidate_edges, weighted):
            d_pos = math.sqrt(sum((r[c] - ideal_best[c]) ** 2 for c in range(4)))
            d_neg = math.sqrt(sum((r[c] - ideal_worst[c]) ** 2 for c in range(4)))
            closeness = d_neg / (d_pos + d_neg) if (d_pos + d_neg) > 0 else 0.5
            scored.append((edge, round(closeness, 6)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored


SYSTEMONE_ACTION_CRITERIA: Dict[str, str] = {
    "STOP": "Top matched hyperedges are relevant and evidence is sufficient (max_soft_cos >= 0.25 and seed_coverage >= 0.75).",
    "EXPAND_1HOP": "Question is in-domain, but seed coverage < 0.75 or adjacent 1-hop hyperedges are needed.",
    "PRIME_JUMP": "In-domain RAPTOR L2 query constrained to <2 scopes and has not yet executed a prime jump.",
    "SCALE_BUDGET": "In-domain RAPTOR L2 query under compact token budget (< 3000 tokens).",
    "EARLY_REFUSE": "Query is clearly out of scope or unrelated to all top matched hyperedges (and max_soft_cos < 0.18).",
    "OPT_OUT": "State is ambiguous, borderline, or uncertain; defer to deterministic DecisionTree policy.",
}

SYSTEMONE_INSTRUCTIONS = (
    "Select the best navigation action. Choose OPT_OUT if uncertain. "
    "Choose EARLY_REFUSE only when clearly off-topic and max_soft_cos is low."
)


class SystemOneNavigator(TOPSISNavigator):
    """
    Closed-set Decision Model Router targeting Ollama's native `/v1/systemone`
    endpoint to pick strictly from VALID_ACTIONS (+ OPT_OUT).

    Request schema: ``{"model", "state": {question, top_matched_hyperedges,
    metrics_summary}, "questions": {"action": {"type": "choice", ...}}}``.
    Response schema: ``{"answers": {"action": {"choice", "probabilities", "confidence"}}}``.

    Certainty gating: OPT_OUT, low confidence (< ``min_confidence``), invalid
    choices and unguarded EARLY_REFUSE decisions defer to the deterministic
    TOPSIS + DecisionTree policy. Any transport failure also falls back cleanly.
    """
    name = "SystemOneNavigator"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "systemone",
        timeout: int = 30,
        max_hops: int = 3,
        base_token_budget: int = 1600,
        min_confidence: float = 0.35,
        refuse_prob_threshold: float = 0.70,
        refuse_guard_cos: float = 0.35,
    ):
        super().__init__(max_hops=max_hops, base_token_budget=base_token_budget)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.min_confidence = float(min_confidence)
        self.refuse_prob_threshold = float(refuse_prob_threshold)
        self.refuse_guard_cos = float(refuse_guard_cos)
        self.headers = {
            "Content-Type": "application/json",
            "ngrok-skip-browser-warning": "true",
        }
        self._last_top_edges: List[str] = []

    def rank_edges(
        self,
        indexer: TopologicalIndexer,
        candidate_edges: List[HyperEdge],
        seed_nodes: List[str],
        question: str,
        lam: float = 0.55,
    ) -> List[Tuple[HyperEdge, float]]:
        ranked = super().rank_edges(indexer, candidate_edges, seed_nodes, question, lam=lam)
        q_vec = sngram_feature_vector(question)
        scored: List[Tuple[float, str]] = []
        for edge, _ in ranked[:6]:
            sc = soft_cosine_similarity(q_vec, sngram_feature_vector(f"{edge.relation} {edge.notes}".strip()))
            notes = (edge.notes or "").strip()
            if len(notes) > 160:
                notes = notes[:157].rstrip() + "..."
            scored.append((sc, f"[{edge.id}] (sc={sc:.2f}) relation='{edge.relation}' | notes='{notes}'"))
        scored.sort(key=lambda x: x[0], reverse=True)
        self._last_top_edges = [s for _, s in scored[:3]]
        return ranked

    def build_payload(self, state: NavigationState, question: str) -> Dict[str, Any]:
        metrics = (
            f"Hop {state.hop}/{state.max_hops}, RAPTOR {state.raptor_layer}, "
            f"max_soft_cos={state.max_soft_cos:.3f}, seed_coverage={state.seed_coverage:.2f}, "
            f"domains={state.distinct_domains}, selected={state.selected_count}/{state.candidate_count}, "
            f"tokens={state.estimated_tokens}/{state.token_budget}."
        )
        return {
            "model": self.model,
            "state": {
                "question": question,
                "top_matched_hyperedges": list(self._last_top_edges[:3]) or ["None"],
                "metrics_summary": metrics,
            },
            "questions": {
                "action": {
                    "type": "choice",
                    "instructions": SYSTEMONE_INSTRUCTIONS,
                    "criteria": dict(SYSTEMONE_ACTION_CRITERIA),
                }
            },
        }

    @staticmethod
    def parse_response(data: Any) -> Tuple[str, float, Dict[str, float]]:
        """Return (choice, confidence, probabilities); tolerant of the legacy flat schema."""
        if not isinstance(data, dict):
            return "", 0.0, {}
        ans = (data.get("answers") or {}).get("action") if isinstance(data.get("answers"), dict) else None
        if isinstance(ans, dict):
            choice = str(ans.get("choice") or "").strip().upper()
            try:
                conf = float(ans.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                conf = 0.0
            probs_raw = ans.get("probabilities") or {}
            probs: Dict[str, float] = {}
            if isinstance(probs_raw, dict):
                for k, v in probs_raw.items():
                    try:
                        probs[str(k).upper()] = float(v)
                    except (TypeError, ValueError):
                        continue
            if conf == 0.0 and choice in probs:
                conf = probs[choice]
            return choice, conf, probs
        # Legacy flat schema: {"choice": "STOP"} or {"action": "STOP"}
        choice = str(data.get("choice") or data.get("action") or "").strip().upper()
        return choice, (1.0 if choice else 0.0), {}

    def _fallback(self, state: NavigationState, question: str, why: str) -> Tuple[NavigationAction, str]:
        action, rationale = super().decide(state, question)
        return action, f"[fallback->DecisionTree:{why}] {rationale}"

    def decide(self, state: NavigationState, question: str) -> Tuple[NavigationAction, str]:
        # Hard safety gate before calling any model
        if state.candidate_count == 0:
            return NavigationAction.EARLY_REFUSE, "No candidate hyperedges exist in H_D."

        payload = self.build_payload(state, question)
        try:
            r = requests.post(
                f"{self.base_url}/v1/systemone",
                headers=self.headers,
                json=payload,
                timeout=self.timeout,
            )
        except Exception:
            return self._fallback(state, question, "unreachable")
        if getattr(r, "status_code", 0) != 200:
            return self._fallback(state, question, f"http_{getattr(r, 'status_code', 0)}")
        try:
            choice, conf, probs = self.parse_response(r.json())
        except Exception:
            return self._fallback(state, question, "bad_json")

        if choice == "OPT_OUT":
            return self._fallback(state, question, "opt_out")
        if choice not in VALID_ACTIONS:
            return self._fallback(state, question, "invalid_choice")
        if conf < self.min_confidence:
            return self._fallback(state, question, f"low_conf={conf:.2f}")
        if choice == NavigationAction.EARLY_REFUSE.value:
            p_refuse = probs.get("EARLY_REFUSE", conf)
            if state.max_soft_cos >= self.refuse_guard_cos or (
                state.max_soft_cos >= self.refuse_threshold and p_refuse < self.refuse_prob_threshold
            ):
                return self._fallback(state, question, "refuse_guard")
        return NavigationAction(choice), f"System-One router selected {choice} (conf={conf:.2f})."


_BM25_STOPWORDS: Set[str] = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "these",
    "those", "as", "it", "its", "or", "and", "but", "not", "do", "does", "did",
    "can", "could", "would", "should", "may", "might", "what", "which", "how",
    "when", "where", "who", "whom", "why", "whether", "into", "than", "then",
    "have", "has", "had", "we", "our", "their", "they", "there", "between",
}


def _bm25_tokenize(text: str) -> List[str]:
    return [
        tok for tok in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(tok) >= 2 and tok not in _BM25_STOPWORDS
    ]


class _BM25Index:
    """Zero-dependency pure-Python BM25 index (k1=1.5, b=0.75) over provenance texts."""

    def __init__(self, doc_texts: Dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_ids: List[str] = [str(k) for k in doc_texts.keys()]
        self.doc_tfs: Dict[str, Counter] = {}
        self.doc_lens: Dict[str, int] = {}
        df: Counter = Counter()

        for raw_k, raw_txt in doc_texts.items():
            did = str(raw_k)
            toks = _bm25_tokenize(raw_txt or "")
            tf = Counter(toks)
            self.doc_tfs[did] = tf
            self.doc_lens[did] = len(toks)
            for term in tf.keys():
                df[term] += 1

        n_docs = len(self.doc_ids)
        self.avgdl: float = (
            (sum(self.doc_lens.values()) / float(n_docs)) if n_docs > 0 else 1.0
        ) or 1.0
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def rank(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if not self.doc_ids:
            return []
        q_tokens = _bm25_tokenize(query)
        if not q_tokens:
            return [(did, 0.0) for did in self.doc_ids[:top_k]]

        scored: List[Tuple[str, float]] = []
        for did in self.doc_ids:
            tf_map = self.doc_tfs[did]
            dl = self.doc_lens[did]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            s = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf <= 0:
                    continue
                idf_val = self.idf.get(term, 0.0)
                s += idf_val * ((tf * (self.k1 + 1.0)) / (tf + denom_norm))
            scored.append((did, s))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[: max(1, int(top_k))]


def _resolve_edge_docs_for_retriever(
    hyper: Hyperontology,
    edge: HyperEdge,
    known_doc_ids: Set[str],
) -> List[str]:
    direct = resolve_edge_doc_ids(edge, known_doc_ids)
    if direct:
        return direct

    node_doc_sets: List[Set[str]] = []
    for nid in edge.nodes:
        node = hyper.get_node(nid)
        if node is None:
            continue
        ndocs: Set[str] = set()
        for dom in (node.domains or []):
            s_dom = str(dom).strip()
            if s_dom in known_doc_ids:
                ndocs.add(s_dom)
        for p_entry in (node.provenance or []):
            if isinstance(p_entry, dict):
                for key in ("doc_id", "pmid", "source_id"):
                    val = p_entry.get(key)
                    if val is not None and str(val).strip() in known_doc_ids:
                        ndocs.add(str(val).strip())
        if ndocs:
            node_doc_sets.append(ndocs)

    if not node_doc_sets:
        return []
    common = set.intersection(*node_doc_sets)
    if common:
        return sorted(common)
    return sorted(set.union(*node_doc_sets))


class ProvenanceAnchoredHybridRetriever:
    """
    Provenance-anchored dominant-document retriever combining navigator reciprocal-rank
    graph voting with pure-Python BM25 lexical scoring and dual refusal gating
    (`nav_refused` or `top1_bm25 < tau_bm25`).
    """

    def __init__(
        self,
        hyper: Hyperontology,
        doc_texts: Dict[str, str],
        w_bm25: float = 0.55,
        w_graph: float = 0.45,
        tau_bm25: float = 10.0,
        max_edges: int = 4,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.hyper = hyper
        self.doc_texts: Dict[str, str] = {str(k): str(v) for k, v in (doc_texts or {}).items()}
        self.known_doc_ids: Set[str] = set(self.doc_texts.keys())
        self.w_bm25 = float(w_bm25)
        self.w_graph = float(w_graph)
        self.tau_bm25 = float(tau_bm25)
        self.max_edges = max(1, int(max_edges))
        self._bm25 = _BM25Index(self.doc_texts, k1=k1, b=b)

        self.edge_to_docs: Dict[str, List[str]] = {}
        self.doc_to_edges: Dict[str, List[HyperEdge]] = {did: [] for did in self.doc_texts}
        for edge in self.hyper.edges.values():
            dids = _resolve_edge_docs_for_retriever(self.hyper, edge, self.known_doc_ids)
            self.edge_to_docs[edge.id] = dids
            for did in dids:
                self.doc_to_edges.setdefault(did, []).append(edge)

    def bm25_rank(self, question: str, top_k: int = 10) -> List[Tuple[str, float]]:
        return self._bm25.rank(question, top_k=top_k)

    def _get_edge_docs(self, edge: HyperEdge) -> List[str]:
        cached = self.edge_to_docs.get(edge.id)
        if cached is not None:
            return cached
        return _resolve_edge_docs_for_retriever(self.hyper, edge, self.known_doc_ids)

    def retrieve(
        self,
        question: str,
        nav_edges: Sequence[Any],
        nav_refused: bool = False,
    ) -> Dict[str, Any]:
        bm25_top = self.bm25_rank(question, top_k=10)
        top1_bm25 = float(bm25_top[0][1]) if bm25_top else 0.0

        if bool(nav_refused) or (self.tau_bm25 > 0.0 and top1_bm25 < self.tau_bm25):
            return {
                "refused": True,
                "doc_id": None,
                "evidence": "",
                "edges": [],
                "top1_bm25": top1_bm25,
            }

        g_raw: Dict[str, float] = {}
        resolved_nav_edges: List[HyperEdge] = []
        for rank, item in enumerate(nav_edges or []):
            edge = item if isinstance(item, HyperEdge) else self.hyper.get_edge(str(item))
            if edge is None:
                continue
            resolved_nav_edges.append(edge)
            for did in self._get_edge_docs(edge):
                g_raw[did] = g_raw.get(did, 0.0) + (1.0 / (rank + 1.0))

        b_raw: Dict[str, float] = {
            did: float(sc) for did, sc in bm25_top[:5] if sc > 0.0
        }

        candidate_docs = set(g_raw.keys()) | set(b_raw.keys())
        if not candidate_docs and bm25_top:
            candidate_docs = {bm25_top[0][0]}
        if not candidate_docs:
            return {
                "refused": True,
                "doc_id": None,
                "evidence": "",
                "edges": [],
                "top1_bm25": top1_bm25,
            }

        max_g = max(g_raw.values(), default=0.0)
        max_b = max(b_raw.values(), default=0.0)

        fused_scores: Dict[str, float] = {}
        for did in candidate_docs:
            b_norm = (b_raw.get(did, 0.0) / max_b) if max_b > 0.0 else 0.0
            g_norm = (g_raw.get(did, 0.0) / max_g) if max_g > 0.0 else 0.0
            fused_scores[did] = self.w_bm25 * b_norm + self.w_graph * g_norm

        dom_doc = max(
            candidate_docs,
            key=lambda d: (fused_scores[d], g_raw.get(d, 0.0), b_raw.get(d, 0.0), d),
        )

        dom_edges: List[HyperEdge] = []
        seen_eids: Set[str] = set()
        for e in resolved_nav_edges:
            if dom_doc in self._get_edge_docs(e) and e.id not in seen_eids:
                dom_edges.append(e)
                seen_eids.add(e.id)
                if len(dom_edges) >= self.max_edges:
                    break
        if len(dom_edges) < self.max_edges:
            for e in self.doc_to_edges.get(dom_doc, []):
                if e.id not in seen_eids:
                    dom_edges.append(e)
                    seen_eids.add(e.id)
                    if len(dom_edges) >= self.max_edges:
                        break

        prov_text = self.doc_texts.get(dom_doc, "")
        edge_lines = [
            f"- [{e.id}] ({e.relation_type}: {e.relation}) connects {e.nodes}: {e.notes}"
            for e in dom_edges
        ]
        parts = [f"[Document {dom_doc}]\n{prov_text}".strip()]
        if edge_lines:
            parts.append("[Anchored Hyperedges]\n" + "\n".join(edge_lines))
        evidence = "\n\n".join(p for p in parts if p)

        return {
            "refused": False,
            "doc_id": dom_doc,
            "provenance_text": prov_text,
            "evidence": evidence,
            "edges": dom_edges,
            "top1_bm25": top1_bm25,
            "fused_scores": fused_scores,
        }


class HyperOnto2HopBridgeRetriever:
    """
    Cross-document 2-hop synthesis retriever discovering primary + implicit bridge-linked
    provenance documents via degree-bounded shared hyperontology nodes (`2 <= doc_degree <= 10`).
    """

    def __init__(
        self,
        hyper: Hyperontology,
        doc_texts: Dict[str, str],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.hyper = hyper
        self.doc_texts: Dict[str, str] = {str(k): str(v) for k, v in (doc_texts or {}).items()}
        self.known_doc_ids: Set[str] = set(self.doc_texts.keys())
        self._bm25 = _BM25Index(self.doc_texts, k1=k1, b=b)

        self.doc_to_nodes: Dict[str, Set[str]] = {did: set() for did in self.doc_texts}
        self.node_to_docs: Dict[str, Set[str]] = {}
        self.doc_to_edges: Dict[str, List[HyperEdge]] = {did: [] for did in self.doc_texts}

        for edge in self.hyper.edges.values():
            dids = _resolve_edge_docs_for_retriever(self.hyper, edge, self.known_doc_ids)
            for did in dids:
                self.doc_to_edges.setdefault(did, []).append(edge)
                for nid in edge.nodes:
                    self.doc_to_nodes.setdefault(did, set()).add(nid)
                    self.node_to_docs.setdefault(nid, set()).add(did)

        for nid, node in self.hyper.nodes.items():
            for dom in (node.domains or []):
                s_dom = str(dom).strip()
                if s_dom in self.known_doc_ids:
                    self.doc_to_nodes[s_dom].add(nid)
                    self.node_to_docs.setdefault(nid, set()).add(s_dom)
            for p_entry in (node.provenance or []):
                if isinstance(p_entry, dict):
                    for key in ("doc_id", "pmid", "source_id"):
                        val = p_entry.get(key)
                        if val is not None and str(val).strip() in self.known_doc_ids:
                            did = str(val).strip()
                            self.doc_to_nodes[did].add(nid)
                            self.node_to_docs.setdefault(nid, set()).add(did)

    def bm25_rank(self, question: str, top_k: int = 10) -> List[Tuple[str, float]]:
        return self._bm25.rank(question, top_k=top_k)

    def _score_nodes_against_query(self, question: str) -> Dict[str, float]:
        q_low = (question or "").lower()
        q_toks = set(_bm25_tokenize(question))
        scores: Dict[str, float] = {}

        for nid, node in self.hyper.nodes.items():
            id_phrase = nid.replace("_", " ").lower().strip()
            name_phrase = (node.name or "").lower().strip()
            exact = 0.0
            if len(name_phrase) >= 3 and name_phrase in q_low:
                exact = 1.0
            elif len(id_phrase) >= 3 and id_phrase in q_low:
                exact = 1.0

            n_toks = set(
                _bm25_tokenize(
                    f"{id_phrase} {name_phrase} {' '.join(node.labels)} {' '.join(node.aliases)}"
                )
            )
            tok_overlap = (len(n_toks & q_toks) / float(len(n_toks))) if n_toks else 0.0
            scores[nid] = max(exact, tok_overlap)

        return scores

    def retrieve_pair(self, question: str) -> Dict[str, Any]:
        if not self.doc_texts:
            return {"doc_ids": [], "shared_bridge_nodes": [], "evidence": ""}

        node_q_score = self._score_nodes_against_query(question)
        bm25_all = dict(self.bm25_rank(question, top_k=max(10, len(self.doc_texts))))

        # Hop 1: Hybrid primary doc selection (0.60 * BM25_norm + 0.40 * NodeOverlap_norm)
        max_b1 = max(bm25_all.values(), default=0.0)
        no_raw: Dict[str, float] = {
            did: sum(node_q_score.get(nid, 0.0) for nid in self.doc_to_nodes.get(did, ()))
            for did in self.doc_texts
        }
        max_no = max(no_raw.values(), default=0.0)

        hop1_scores: Dict[str, float] = {}
        for did in self.doc_texts:
            b_norm = (bm25_all.get(did, 0.0) / max_b1) if max_b1 > 0.0 else 0.0
            no_norm = (no_raw.get(did, 0.0) / max_no) if max_no > 0.0 else 0.0
            hop1_scores[did] = 0.60 * b_norm + 0.40 * no_norm

        doc_1 = max(
            self.doc_texts.keys(),
            key=lambda d: (hop1_scores[d], bm25_all.get(d, 0.0), no_raw.get(d, 0.0), d),
        )

        if len(self.doc_texts) == 1:
            return {
                "doc_ids": [doc_1],
                "shared_bridge_nodes": [],
                "evidence": f"[Document {doc_1}]\n{self.doc_texts[doc_1]}",
            }

        # Hop 2: Degree-bounded bridge hop across doc_1's nodes with 2 <= doc_degree <= 10
        rem_docs = [d for d in self.doc_texts.keys() if d != doc_1]
        bridge_raw: Dict[str, float] = {d: 0.0 for d in rem_docs}
        for nid in self.doc_to_nodes.get(doc_1, set()):
            docs_with_nid = self.node_to_docs.get(nid, set())
            doc_degree = len(docs_with_nid)
            if 2 <= doc_degree <= 10:
                w = (2.5 * node_q_score.get(nid, 0.0) + 0.15) / float(doc_degree - 1)
                for nb in docs_with_nid:
                    if nb != doc_1 and nb in bridge_raw:
                        bridge_raw[nb] += w

        max_bridge = max(bridge_raw.values(), default=0.0)
        max_b2 = max((bm25_all.get(d, 0.0) for d in rem_docs), default=0.0)

        hop2_scores: Dict[str, float] = {}
        for d in rem_docs:
            br_norm = (bridge_raw[d] / max_bridge) if max_bridge > 0.0 else 0.0
            bm_norm = (bm25_all.get(d, 0.0) / max_b2) if max_b2 > 0.0 else 0.0
            hop2_scores[d] = 0.70 * br_norm + 0.30 * bm_norm

        doc_2 = max(
            rem_docs,
            key=lambda d: (hop2_scores[d], bridge_raw[d], bm25_all.get(d, 0.0), d),
        )

        shared = sorted(self.doc_to_nodes.get(doc_1, set()) & self.doc_to_nodes.get(doc_2, set()))
        shared_set = set(shared)

        bridge_edges: List[HyperEdge] = []
        seen_eids: Set[str] = set()
        for did in (doc_1, doc_2):
            for e in self.doc_to_edges.get(did, []):
                if e.id not in seen_eids and (not shared_set or (set(e.nodes) & shared_set)):
                    bridge_edges.append(e)
                    seen_eids.add(e.id)
                    if len(bridge_edges) >= 6:
                        break
            if len(bridge_edges) >= 6:
                break

        evidence_parts = [
            f"[Document {doc_1}]\n{self.doc_texts.get(doc_1, '')}".strip(),
            f"[Document {doc_2}]\n{self.doc_texts.get(doc_2, '')}".strip(),
        ]
        if shared:
            evidence_parts.append(f"[Shared Bridge Nodes]\n{', '.join(shared)}")
        if bridge_edges:
            edge_lines = [
                f"- [{e.id}] ({e.relation_type}: {e.relation}) connects {e.nodes}: {e.notes}"
                for e in bridge_edges
            ]
            evidence_parts.append("[Bridge Hyperedges]\n" + "\n".join(edge_lines))

        return {
            "doc_ids": [doc_1, doc_2],
            "shared_bridge_nodes": shared,
            "bridge_edges": bridge_edges,
            "evidence": "\n\n".join(p for p in evidence_parts if p),
        }