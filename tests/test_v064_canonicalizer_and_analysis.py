"""Offline unit tests for Auto-Hyperontology v0.6.4 canonicalizer, retriever, and hop/efficiency analysis."""

from __future__ import annotations

from auto_hyperontology.extractor import run_deterministic_hyperontology_checker
from auto_hyperontology.canonicalizer import (
    DenseAssistedHyperOnto2HopRetriever,
    SemanticEntityCanonicalizer,
)
from auto_hyperontology.core import HyperEdge, HyperNode, Hyperontology
from auto_hyperontology.hop_efficiency_analysis import (
    analyze_hop_and_efficiency,
    format_hop_efficiency_markdown,
)


def _build_fragmented_two_hop_graph():
    hyper = Hyperontology(name="FragmentedOpenDomainTest")
    # Doc A: mentions "Kiss and Tell (1945 film)" and "Shirley Temple Black" (variant alias)
    hyper.add_node(HyperNode(id="kiss_and_tell_film", name="Kiss and Tell", domains=["doc_a"]))
    hyper.add_node(HyperNode(id="shirley_temple_actress", name="Shirley Temple", domains=["doc_a"], labels=["actress"]))
    hyper.add_node(HyperNode(id="corliss_archer", name="Corliss Archer", domains=["doc_a"]))
    hyper.add_edge(
        HyperEdge(
            id="h_doc_a_1",
            nodes=["kiss_and_tell_film", "shirley_temple_actress", "corliss_archer"],
            relation_type="StudyRelation",
            relation="portrayed_in",
            notes="Shirley Temple portrayed Corliss Archer in the 1945 film Kiss and Tell.",
            domain_scope=["doc_a"],
            provenance={"doc_id": "doc_a"},
        )
    )
    hyper.add_edge(
        HyperEdge(
            id="h_doc_a_2",
            nodes=["kiss_and_tell_film", "shirley_temple_actress"],
            relation_type="PropertyCoverage",
            relation="starred_in",
            notes="Kiss and Tell starred Shirley Temple as its lead comedy actress in 1945.",
            domain_scope=["doc_a"],
            provenance={"doc_id": "doc_a"},
        )
    )

    # Doc B: mentions "Shirley Temple" under a fragmented node ID + "Chief of Protocol"
    hyper.add_node(HyperNode(id="temple_shirley_diplomat", name="Shirley Temple", domains=["doc_b"], labels=["diplomat"]))
    hyper.add_node(HyperNode(id="chief_of_protocol", name="Chief of Protocol", domains=["doc_b"]))
    hyper.add_edge(
        HyperEdge(
            id="h_doc_b_1",
            nodes=["temple_shirley_diplomat", "chief_of_protocol"],
            relation_type="StudyRelation",
            relation="served_as",
            notes="Shirley Temple later served as United States Chief of Protocol.",
            domain_scope=["doc_b"],
            provenance={"doc_id": "doc_b"},
        )
    )
    hyper.add_edge(
        HyperEdge(
            id="h_doc_b_2",
            nodes=["temple_shirley_diplomat", "chief_of_protocol"],
            relation_type="Evidence",
            relation="held_office",
            notes="Shirley Temple held the diplomatic office of Chief of Protocol in the 1970s.",
            domain_scope=["doc_b"],
            provenance={"doc_id": "doc_b"},
        )
    )

    # Doc C: unrelated distractor
    hyper.add_node(HyperNode(id="mount_everest", name="Mount Everest", domains=["doc_c"]))
    hyper.add_node(HyperNode(id="himalayas_range", name="Himalayas", domains=["doc_c"]))
    hyper.add_edge(
        HyperEdge(
            id="h_doc_c_1",
            nodes=["mount_everest", "himalayas_range"],
            relation_type="PropertyCoverage",
            relation="located_in",
            notes="Mount Everest is located in the Himalayas mountain range in Asia.",
            domain_scope=["doc_c"],
            provenance={"doc_id": "doc_c"},
        )
    )
    hyper.add_edge(
        HyperEdge(
            id="h_doc_c_2",
            nodes=["mount_everest", "himalayas_range"],
            relation_type="Evidence",
            relation="highest_peak",
            notes="Mount Everest is Earth's highest mountain above sea level in the Himalayas.",
            domain_scope=["doc_c"],
            provenance={"doc_id": "doc_c"},
        )
    )
    hyper.add_edge(
        HyperEdge(
            id="h_doc_a_3",
            nodes=["kiss_and_tell_film", "corliss_archer"],
            relation_type="Evidence",
            relation="features_character",
            notes="The 1945 comedy film Kiss and Tell features the fictional character Corliss Archer.",
            domain_scope=["doc_a"],
            provenance={"doc_id": "doc_a"},
        )
    )
    hyper.add_edge(
        HyperEdge(
            id="h_doc_b_3",
            nodes=["temple_shirley_diplomat", "chief_of_protocol"],
            relation_type="PropertyCoverage",
            relation="appointed_to",
            notes="Shirley Temple was appointed United States Chief of Protocol after her film career.",
            domain_scope=["doc_b"],
            provenance={"doc_id": "doc_b"},
        )
    )
    hyper.add_edge(
        HyperEdge(
            id="h_doc_c_3",
            nodes=["mount_everest", "himalayas_range"],
            relation_type="StudyRelation",
            relation="part_of_range",
            notes="Mount Everest rises within the Mahalangur Himal sub-range of the Himalayas.",
            domain_scope=["doc_c"],
            provenance={"doc_id": "doc_c"},
        )
    )

    doc_texts = {
        "doc_a": "Kiss and Tell (1945 film): Kiss and Tell is a 1945 comedy film starring Shirley Temple as Corliss Archer.",
        "doc_b": "Shirley Temple: Shirley Temple was an American actress and diplomat who served as Chief of Protocol.",
        "doc_c": "Mount Everest: Mount Everest is Earth's highest mountain above sea level located in the Himalayas.",
    }
    return hyper, doc_texts


def test_semantic_entity_canonicalizer_merges_and_passes_audit():
    hyper, doc_texts = _build_fragmented_two_hop_graph()
    canon = SemanticEntityCanonicalizer(cosine_threshold=0.86)
    stats = canon.canonicalize(hyper, doc_texts=doc_texts, reindex=True)

    assert stats["cross_doc_bridge_nodes_before"] == 0
    assert stats["cross_doc_bridge_nodes_after"] >= 1
    assert stats["merges_performed"] >= 1
    assert stats["nodes_after"] < stats["nodes_before"]
    assert stats["edges_dropped_degenerate"] == 0

    audit = run_deterministic_hyperontology_checker(
        hyper_obj=hyper,
        expected_doc_ids=list(doc_texts.keys()),
        strict=False,
    )
    assert audit["passed"] is True
    assert audit["dangling_ref_count"] == 0
    assert audit["invalid_crt_edge_count"] == 0
    assert audit["non_prime_node_count"] == 0


def test_dense_assisted_retriever_recovers_2hop_and_respects_oos_gate():
    hyper, doc_texts = _build_fragmented_two_hop_graph()
    SemanticEntityCanonicalizer(cosine_threshold=0.86).canonicalize(hyper, doc_texts=doc_texts, reindex=True)

    retriever = DenseAssistedHyperOnto2HopRetriever(
        hyper=hyper,
        doc_texts=doc_texts,
        tau_bm25=1.5,
        max_docs=3,
    )
    res = retriever.retrieve("What government position was held by the woman who portrayed Corliss Archer?")
    assert res["refused"] is False
    assert len(res["retrieved_doc_ids"]) <= 3
    assert {"doc_a", "doc_b"}.issubset(set(res["retrieved_doc_ids"]))
    assert "[Canonical Bridge Hyperedges]" in res["evidence"]

    # Out-of-scope query must refuse cleanly
    oos = retriever.retrieve("What is the boiling point of liquid nitrogen in Kelvin?")
    assert oos["refused"] is True
    assert oos["retrieved_doc_ids"] == []
    assert oos["evidence"] == ""


def test_hop_and_efficiency_analysis_markdown():
    rows = [
        {
            "student_tier": "4B",
            "method": "DenseAssisted_v064",
            "scope": "IN_SCOPE",
            "hop_visibility": "Implicit_Bridge_2Hop",
            "question_type": "bridge",
            "both_hit": 1,
            "em": 1,
            "f1": 1.0,
            "oos_refused": 0,
            "prompt_tokens": 400,
            "latency_ms": 1200.0,
        },
        {
            "student_tier": "4B",
            "method": "DenseAssisted_v064",
            "scope": "OUT_OF_SCOPE",
            "hop_visibility": "OOS",
            "question_type": "oos",
            "both_hit": 0,
            "em": 1,
            "f1": 1.0,
            "oos_refused": 1,
            "prompt_tokens": 0,
            "latency_ms": 15.0,
        },
    ]
    analysis = analyze_hop_and_efficiency(rows)
    assert len(analysis["efficiency"]) == 1
    eff = analysis["efficiency"][0]
    assert eff["oos_token_savings_pct"] == 100.0
    assert eff["mean_prompt_tokens"] == 200.0
    assert eff["f1_per_1k_tokens"] == 500.0

    md = format_hop_efficiency_markdown(
        analysis,
        graph_stats={
            "n_nodes": 5,
            "n_edges": 6,
            "cross_doc_bridge_nodes": 1,
            "cross_doc_bridge_pct": 20.0,
            "mean_arity": 2.17,
            "nary_gt2_pct": 16.67,
        },
    )
    assert "### Efficiency & Pareto Frontier" in md
    assert "### Hop-Visibility Breakdown (In-Scope)" in md
    assert "`DenseAssisted_v064`" in md


def test_dense_assisted_retriever_preserves_explicit_comparison_entities():
    """Explicitly named comparison entities must not be evicted by a 2-hop neighbor of Entity A."""
    hyper = Hyperontology(name="ComparisonCoverageTest")
    # Entity A (Silverstone) connects strongly to a 2-hop neighbor (Brackley)
    hyper.add_node(HyperNode(id="silverstone", name="Silverstone", domains=["doc_silverstone"]))
    hyper.add_node(HyperNode(id="brackley", name="Brackley", domains=["doc_brackley"]))
    hyper.add_node(HyperNode(id="formula_one", name="Formula One", domains=["doc_silverstone", "doc_brackley"]))
    hyper.add_edge(
        HyperEdge(
            id="h_sil_1",
            nodes=["silverstone", "brackley", "formula_one"],
            relation_type="StudyRelation",
            relation="near_headquarters",
            notes="Silverstone circuit is located near Brackley where a Formula One team headquarters operates.",
            domain_scope=["doc_silverstone"],
            provenance={"doc_id": "doc_silverstone"},
        )
    )
    hyper.add_edge(
        HyperEdge(
            id="h_brk_1",
            nodes=["brackley", "formula_one"],
            relation_type="PropertyCoverage",
            relation="hosts_team",
            notes="Brackley hosts a major Formula One engineering campus near Silverstone.",
            domain_scope=["doc_brackley"],
            provenance={"doc_id": "doc_brackley"},
        )
    )
    # Entity B (Monza) — parallel comparison target, disconnected from Silverstone/Brackley
    hyper.add_node(HyperNode(id="monza", name="Monza", domains=["doc_monza"]))
    hyper.add_node(HyperNode(id="italy", name="Italy", domains=["doc_monza"]))
    hyper.add_edge(
        HyperEdge(
            id="h_monza_1",
            nodes=["monza", "italy"],
            relation_type="PropertyCoverage",
            relation="located_in",
            notes="Monza is an historic motor racing venue situated in northern Italy.",
            domain_scope=["doc_monza"],
            provenance={"doc_id": "doc_monza"},
        )
    )

    doc_texts = {
        "doc_silverstone": "Silverstone: Silverstone is a British motor racing circuit hosting a grand prix event every year near Brackley.",
        "doc_brackley": "Brackley: Brackley is a market town near Silverstone hosting a grand prix engineering campus and racing headquarters.",
        "doc_distractor": "Catalunya: A Spanish grand prix racing circuit used for pre-season testing and motorsport events.",
        "doc_distractor_2": "Spa: A Belgian grand prix racing circuit famous for elevation changes in motorsport events.",
        "doc_monza": "Monza: Autodromo Nazionale Monza is located in Italy.",
    }
    SemanticEntityCanonicalizer(cosine_threshold=0.86).canonicalize(hyper, doc_texts=doc_texts, reindex=True)

    retriever = DenseAssistedHyperOnto2HopRetriever(
        hyper=hyper,
        doc_texts=doc_texts,
        tau_bm25=0.0,
        max_docs=3,
    )
    comp = retriever.retrieve("Which grand prix racing circuit is older, Silverstone or Monza?")
    assert comp["refused"] is False
    assert len(comp["retrieved_doc_ids"]) == 3
    assert {"doc_silverstone", "doc_monza"}.issubset(set(comp["retrieved_doc_ids"]))

    bridge = retriever.retrieve("What engineering campus is near Silverstone?")
    assert bridge["refused"] is False
    assert {"doc_silverstone", "doc_brackley"}.issubset(set(bridge["retrieved_doc_ids"]))


def test_closed_book_prompt_and_scoring_helpers():
    """Verify closed-book prompt formatting and zero-provenance row scoring offline."""
    import importlib.util
    from pathlib import Path
    from auto_hyperontology.general_domain_benchmark import MultiHopQAItem

    script_path = Path(__file__).resolve().parent.parent / "examples" / "run_closed_book_baseline.py"
    spec = importlib.util.spec_from_file_location("run_closed_book_baseline", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    prompt = mod.build_closed_book_prompt("Who directed Kiss and Tell?")
    assert "Question: Who directed Kiss and Tell?" in prompt
    assert "FINAL_ANSWER:" in prompt
    assert "Evidence:" not in prompt

    in_item = MultiHopQAItem(
        query_id="Q1",
        dataset="hotpotqa",
        question="Who directed Kiss and Tell?",
        gold_answer="Richard Wallace",
        question_type="bridge",
        hop_visibility="Explicit_2Hop",
        gold_supporting_doc_ids=["doc_a", "doc_b"],
        gold_supporting_titles=["Kiss and Tell", "Richard Wallace"],
        scope="IN_SCOPE",
    )
    row_in = mod.score_closed_book_row(
        provider="ollama",
        model_label="4B_Qwen3",
        model_name="qwen3:4b-instruct-2507-q4_K_M",
        item=in_item,
        raw_response="FINAL_ANSWER: Richard Wallace",
        prompt_tokens=42,
        latency_ms=310.5,
    )
    assert row_in["em"] == 1.0
    assert row_in["f1"] == 1.0
    assert row_in["provenance_hit"] == 0
    assert row_in["false_refused"] == 0.0

    oos_item = MultiHopQAItem(
        query_id="OOS1",
        dataset="hotpotqa",
        question="What is the fictional password to Vault 999?",
        gold_answer="REFUSE",
        question_type="oos",
        hop_visibility="OOS",
        gold_supporting_doc_ids=[],
        gold_supporting_titles=[],
        scope="OUT_OF_SCOPE",
    )
    row_oos = mod.score_closed_book_row(
        provider="ollama",
        model_label="4B_Qwen3",
        model_name="qwen3:4b-instruct-2507-q4_K_M",
        item=oos_item,
        raw_response="FINAL_ANSWER: 1234",
        prompt_tokens=38,
        latency_ms=250.0,
    )
    assert row_oos["oos_refused"] == 0.0
    assert row_oos["provenance_hit"] == 0


def test_parameter_efficiency_ratios_and_proprietary_handling():
    """Verify exact registry lookups, regex fallback, proprietary None handling, and ratio columns."""
    import math
    from auto_hyperontology.hop_efficiency_analysis import infer_model_params_b

    assert infer_model_params_b("qwen3:8b") == 8.0
    assert infer_model_params_b("phi4-reasoning:plus") == 14.7
    assert infer_model_params_b("qwen3.8-flash-next:125b-a6b-q4_K_M") == 56.4
    assert infer_model_params_b("gemini-3.1-pro-preview") is None
    assert infer_model_params_b("gpt-5") is None
    assert infer_model_params_b("claude-4-sonnet") is None
    assert infer_model_params_b("gemma4:27b") == 27.0

    rows = [
        {
            "student_tier": "8B",
            "student_model": "qwen3:8b",
            "method": "HyperOnto_v064",
            "scope": "IN_SCOPE",
            "hop_visibility": "Implicit_Bridge_2Hop",
            "question_type": "bridge",
            "both_hit": 1,
            "em": 1,
            "f1": 0.8,
            "oos_refused": 0,
            "prompt_tokens": 350,
            "latency_ms": 1000.0,
        },
        {
            "student_tier": "Gemini31Pro",
            "student_model": "gemini-3.1-pro-preview",
            "method": "ClosedBook",
            "scope": "IN_SCOPE",
            "hop_visibility": "Implicit_Bridge_2Hop",
            "question_type": "bridge",
            "both_hit": 0,
            "em": 1,
            "f1": 0.8,
            "oos_refused": 0,
            "prompt_tokens": 48,
            "latency_ms": 5000.0,
        },
    ]
    analysis = analyze_hop_and_efficiency(rows)
    by_tier = {r["student_tier"]: r for r in analysis["efficiency"]}
    assert by_tier["8B"]["params_b"] == 8.0
    assert by_tier["8B"]["f1_per_param_b"] == 10.0
    assert by_tier["8B"]["f1_per_log_param"] == round(80.0 / math.log10(9.0), 1)
    assert by_tier["Gemini31Pro"]["params_b"] is None
    assert by_tier["Gemini31Pro"]["f1_per_param_b"] is None
    assert by_tier["Gemini31Pro"]["f1_per_log_param"] is None

    md = format_hop_efficiency_markdown(analysis)
    assert "Params (B)" in md
    assert "F1 / Param (B)" in md
    assert "F1 / log10(B+1)" in md
    assert "| — |" in md
