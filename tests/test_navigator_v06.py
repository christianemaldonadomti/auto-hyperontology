"""
Unit tests for Auto-Hyperontology v0.6.0 Decision-Model Navigation,
ProtoAGIReasoner/HyperRAG wiring, and deterministic proof-carrying trace verification.
"""

from auto_hyperontology.core import Hyperontology, HyperNode, HyperEdge
from auto_hyperontology.topology import TopologicalIndexer
from auto_hyperontology.reasoner import ProtoAGIReasoner
from auto_hyperontology.rag import HyperRAG
from auto_hyperontology.navigator import (
    NavigationAction,
    DecisionTreeNavigator,
    HeuristicNavigator,
    TOPSISNavigator,
    SystemOneNavigator,
    verify_proof_carrying_trace,
)


def _build_sample_hyperontology() -> tuple[Hyperontology, TopologicalIndexer]:
    hyper = Hyperontology(name="TestV06")

    nodes = [
        HyperNode(id="n_metformin", name="Metformin", categories=["Drug"]),
        HyperNode(id="n_ampk", name="AMPK", categories=["Pathway"]),
        HyperNode(id="n_t2d", name="Type 2 Diabetes", categories=["Disease"]),
        HyperNode(id="n_hba1c", name="HbA1c", categories=["Biomarker"]),
    ]
    for n in nodes:
        hyper.add_node(n)

    e1 = HyperEdge(
        id="e1",
        nodes=["n_metformin", "n_ampk", "n_t2d"],
        relation="activates AMPK pathway to reduce hepatic glucose in Type 2 Diabetes",
        relation_type="causal",
        lf_operator="CausFunc0",
        tier=1,
        domain_scope=["pharmacology"],
        notes="First-line oral biguanide therapy.",
    )
    e2 = HyperEdge(
        id="e2",
        nodes=["n_ampk", "n_hba1c"],
        relation="reduces HbA1c glycemic marker",
        relation_type="effect",
        lf_operator="LiquFunc0",
        tier=2,
        domain_scope=["clinical"],
        notes="Sustained glycemic lowering.",
    )
    hyper.add_edge(e1)
    hyper.add_edge(e2)
    # TopologicalIndexer automatically assigns coprime primes and lossless CRT keys
    return hyper, TopologicalIndexer(hyper)


def test_heuristic_navigator_stops_at_hop_zero():
    hyper, indexer = _build_sample_hyperontology()
    nav = HeuristicNavigator(max_hops=3)
    edges, scores, trace = nav.navigate(
        hyper=hyper,
        indexer=indexer,
        question="How does metformin activate AMPK?",
        seed_node_ids=["n_metformin"],
    )
    assert len(trace.steps) == 1
    assert trace.final_action == NavigationAction.STOP.value
    assert trace.verified is True
    assert len(edges) >= 1


def test_decision_tree_early_refusal_on_empty_candidates():
    hyper, indexer = _build_sample_hyperontology()
    nav = DecisionTreeNavigator(max_hops=2, refuse_threshold=0.25)
    edges, scores, trace = nav.navigate(
        hyper=hyper,
        indexer=indexer,
        question="Explain quantum chromodynamics lattice spacing.",
        seed_node_ids=[],
    )
    assert trace.early_refused is True
    assert trace.final_action == NavigationAction.EARLY_REFUSE.value
    assert edges == []
    assert scores == {}
    assert trace.verified is True


def test_decision_tree_l2_scales_budget_and_prime_jumps():
    hyper, indexer = _build_sample_hyperontology()
    nav = DecisionTreeNavigator(max_hops=3, base_token_budget=1600)
    _, _, trace = nav.navigate(
        hyper=hyper,
        indexer=indexer,
        question="Compare metformin AMPK mechanism and HbA1c outcomes.",
        seed_node_ids=["n_metformin"],
        raptor_layer="L2",
    )
    assert trace.effective_token_budget == 3200
    actions = [s.action for s in trace.steps]
    assert NavigationAction.SCALE_BUDGET.value in actions
    assert NavigationAction.PRIME_JUMP.value in actions
    assert trace.verified is True


def test_topsis_ranks_and_verifies_trace():
    hyper, indexer = _build_sample_hyperontology()
    nav = TOPSISNavigator(max_hops=3, base_token_budget=1600)
    edges, scores, trace = nav.navigate(
        hyper=hyper,
        indexer=indexer,
        question="How does metformin reduce HbA1c in Type 2 Diabetes?",
        seed_node_ids=["n_metformin", "n_hba1c"],
    )
    assert len(edges) >= 1
    assert all(0.0 <= s <= 1.0 for s in scores.values())
    assert trace.verified is True


def test_system_one_fallback_when_offline():
    hyper, indexer = _build_sample_hyperontology()
    nav = SystemOneNavigator(base_url="http://127.0.0.1:9", timeout=1)
    _, _, trace = nav.navigate(
        hyper=hyper,
        indexer=indexer,
        question="How does metformin activate AMPK?",
        seed_node_ids=["n_metformin"],
    )
    assert trace.verified is True
    assert any("fallback->DecisionTree" in s.rationale for s in trace.steps)


def test_verify_proof_carrying_trace_rejects_phantom_edge_and_crt_tampering():
    hyper, indexer = _build_sample_hyperontology()
    nav = HeuristicNavigator(max_hops=1)
    _, _, trace = nav.navigate(
        hyper=hyper,
        indexer=indexer,
        question="Metformin AMPK",
        seed_node_ids=["n_metformin"],
    )
    # 1. Phantom hyperedge detection
    trace.selected_edge_ids.append("phantom_edge_999")
    ok, errs = verify_proof_carrying_trace(trace, hyper)
    assert ok is False
    assert any("phantom_edge_999" in e for e in errs)

    # 2. CRT tampering detection
    trace.selected_edge_ids.remove("phantom_edge_999")
    hyper.edges["e1"].crt_key = 12345
    ok2, errs2 = verify_proof_carrying_trace(trace, hyper)
    assert ok2 is False
    assert any("CRT integrity mismatch" in e for e in errs2)


def test_reasoner_and_hyperrag_navigator_integration():
    hyper, _ = _build_sample_hyperontology()
    rag = HyperRAG(
        base_url="http://127.0.0.1:9",
        hyperontology=hyper,
        navigator=TOPSISNavigator(max_hops=2),
    )
    rag.reasoner.use_llm_semantic_bridge = False

    res = rag.query("How does metformin activate AMPK in Type 2 Diabetes?")
    assert res.navigation_trace is not None
    assert res.navigation_trace.verified is True
    assert rag.stats()["navigator"] == "TOPSISNavigator"

    # Out-of-scope early refusal skips SLM inference (0 context tokens)
    res_oos = rag.query("Quantum chromodynamics quark confinement")
    assert res_oos.navigation_trace is not None
    assert res_oos.navigation_trace.early_refused is True
    assert res_oos.metrics.context_tokens_used == 0