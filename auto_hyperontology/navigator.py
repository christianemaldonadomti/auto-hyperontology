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
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import requests

from auto_hyperontology.core import HyperEdge, Hyperontology
from auto_hyperontology.extractor import estimate_bpe_tokens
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


class SystemOneNavigator(TOPSISNavigator):
    """
    Closed-set Decision Model Router targeting Ollama's native `/v1/systemone`
    endpoint (or structured JSON fallback) to pick strictly from VALID_ACTIONS.
    Falls back cleanly to deterministic TOPSIS + DecisionTree rules if the
    remote router endpoint is unreachable.
    """
    name = "SystemOneNavigator"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "systemone",
        timeout: int = 15,
        max_hops: int = 3,
        base_token_budget: int = 1600,
    ):
        super().__init__(max_hops=max_hops, base_token_budget=base_token_budget)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.headers = {
            "Content-Type": "application/json",
            "ngrok-skip-browser-warning": "true",
        }

    def decide(self, state: NavigationState, question: str) -> Tuple[NavigationAction, str]:
        # Hard safety gate before calling any model
        if state.candidate_count == 0:
            return NavigationAction.EARLY_REFUSE, "No candidate hyperedges exist in H_D."

        payload = {
            "model": self.model,
            "choices": sorted(VALID_ACTIONS),
            "input": {
                "question": question,
                "state": state.to_dict(),
            },
        }
        try:
            r = requests.post(
                f"{self.base_url}/v1/systemone",
                headers=self.headers,
                json=payload,
                timeout=self.timeout,
            )
            if r.status_code == 200:
                data = r.json()
                raw_choice = str(data.get("choice") or data.get("action") or "").strip().upper()
                if raw_choice in VALID_ACTIONS:
                    return NavigationAction(raw_choice), f"System-One router selected {raw_choice}."
        except Exception:
            pass

        # Deterministic safe fallback when /v1/systemone is unavailable
        action, rationale = super().decide(state, question)
        return action, f"[fallback->DecisionTree] {rationale}"