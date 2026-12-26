"""
Offline unit test suite for Auto-Hyperontology v0.6.3 invariants:
  1. True-prime sieve assignment & lossless CRT key encoding
  2. NavigationTrace.refused property & is_trace_refused helper
  3. 11-gate deterministic hyperontology auditor
  4. ProvenanceAnchoredHybridRetriever fusion & tau_bm25 lexical floor gate
  5. HyperOnto2HopBridgeRetriever implicit 2-hop cross-document discovery
  6. Cloudflare-safe streaming payload, strict_no_fallback compiler & cached Soft Cosine
"""

import copy
import json
from unittest.mock import patch

import pytest

import auto_hyperontology
from auto_hyperontology import (
    AutoHyperontologyExtractor,
    DecisionTreeNavigator,
    HeuristicNavigator,
    HyperEdge,
    HyperNode,
    HyperOnto2HopBridgeRetriever,
    Hyperontology,
    OllamaClient,
    ProvenanceAnchoredHybridRetriever,
    TopologicalIndexer,
    assign_true_primes,
    fast_soft_cosine_similarity,
    is_trace_refused,
    run_deterministic_hyperontology_checker,
    sngram_feature_vector,
    soft_cosine_similarity,
)
from auto_hyperontology.topology import _is_prime


def _build_clean_synthetic_corpus(n_docs: int = 4) -> tuple[Hyperontology, list[str]]:
    """Builds a clean indexed hyperontology satisfying all 11 deterministic gates."""
    hyper = Hyperontology(name="CleanSyntheticV063")
    doc_ids = [f"doc_{i}" for i in range(1, n_docs + 1)]

    # Create distinct domain nodes per document plus shared cross-doc bridge nodes
    shared_nodes = [
        HyperNode(id="n_ampk_signaling", name="AMPK Signaling", categories=["Process"]),
        HyperNode(id="n_insulin_sensitivity", name="Insulin Sensitivity", categories=["Property"]),
    ]
    for sn in shared_nodes:
        hyper.add_node(sn)

    for idx, did in enumerate(doc_ids, start=1):
        n_a = HyperNode(id=f"n_compound_{idx}", name=f"Compound {idx}", categories=["Molecule"])
        n_b = HyperNode(id=f"n_receptor_{idx}", name=f"Receptor {idx}", categories=["Structure"])
        n_c = HyperNode(id=f"n_biomarker_{idx}", name=f"Biomarker {idx}", categories=["Evidence"])
        for n in (n_a, n_b, n_c):
            hyper.add_node(n)

        e1 = HyperEdge(
            id=f"h_study_{idx}_pathway_a",
            nodes=[n_a.id, n_b.id, "n_ampk_signaling"],
            relation_type="CausalLink",
            relation="activates",
            lf_operator="CausFunc0",
            tier=1,
            domain_scope=[did],
            provenance={"doc_id": did},
            notes=f"Compound {idx} selectively activates Receptor {idx} and downstream AMPK signaling.",
        )
        e2 = HyperEdge(
            id=f"h_study_{idx}_pathway_b",
            nodes=[n_b.id, n_c.id],
            relation_type="StudyRelation",
            relation="reduces",
            lf_operator="LiquFunc0",
            tier=1,
            domain_scope=[did],
            provenance={"doc_id": did},
            notes=f"Activation of Receptor {idx} significantly reduces circulating Biomarker {idx} levels.",
        )
        e3 = HyperEdge(
            id=f"h_study_{idx}_pathway_c",
            nodes=[n_a.id, "n_insulin_sensitivity", n_c.id],
            relation_type="Supports",
            relation="improves",
            lf_operator="Fact0",
            tier=2,
            domain_scope=[did],
            provenance={"doc_id": did},
            notes=f"Sustained administration of Compound {idx} improves systemic insulin sensitivity.",
        )
        for e in (e1, e2, e3):
            hyper.add_edge(e)

    TopologicalIndexer(hyper)
    return hyper, doc_ids


def test_true_prime_assignment_and_crt():
    hyper = Hyperontology(name="PrimeSieve30Plus")
    # Build 65 nodes (exceeding the legacy 50-entry static table) to ensure true-prime generation
    for i in range(65):
        hyper.add_node(HyperNode(id=f"n_vertex_{i:02d}", name=f"Vertex {i}"))

    for i in range(30):
        n1 = f"n_vertex_{i:02d}"
        n2 = f"n_vertex_{(i + 17) % 65:02d}"
        n3 = f"n_vertex_{(i + 37) % 65:02d}"
        hyper.add_edge(
            HyperEdge(
                id=f"e_prime_{i:02d}",
                nodes=[n1, n2, n3],
                relation="activates",
                lf_operator="CausFunc0",
                tier=1,
                notes=f"Triadic causal interaction across vertices {n1}, {n2}, and {n3}.",
            )
        )

    indexer = TopologicalIndexer(hyper)
    labels = [node.prime_label for node in hyper.nodes.values()]
    assert len(labels) == 65
    assert len(set(labels)) == 65
    assert all(_is_prime(p) for p in labels)
    # Explicitly confirm known former composites are rejected by _is_prime
    for comp in (2045, 1957, 871, 847, 1449):
        assert _is_prime(comp) is False

    for edge in hyper.edges.values():
        assert isinstance(edge.crt_key, int)
        assert edge.crt_key >= 0

    crt_report = indexer.verify_crt_keys()
    assert crt_report["all_valid"] is True


def test_navigation_trace_refused_property():
    hyper, _ = _build_clean_synthetic_corpus(n_docs=2)
    indexer = TopologicalIndexer(hyper)

    # 1. EARLY_REFUSE trace -> trace.refused is True
    dt_nav = DecisionTreeNavigator(max_hops=2, refuse_threshold=0.25)
    edges_ref, _, trace_ref = dt_nav.navigate(
        hyper=hyper,
        indexer=indexer,
        question="Subatomic quark gluon plasma lattice spacing",
        seed_node_ids=[],
    )
    assert trace_ref.refused is True
    assert is_trace_refused(trace_ref, edges_ref) is True

    # 2. STOP trace with selected edges -> trace.refused is False
    h_nav = HeuristicNavigator(max_hops=2)
    edges_ok, _, trace_ok = h_nav.navigate(
        hyper=hyper,
        indexer=indexer,
        question="How does Compound 1 activate Receptor 1 and AMPK signaling?",
        seed_node_ids=["n_compound_1", "n_receptor_1"],
    )
    assert len(edges_ok) >= 1
    assert trace_ok.refused is False
    assert is_trace_refused(trace_ok, edges_ok) is False


def test_deterministic_checker_passes_and_catches_faults():
    clean_hyper, doc_ids = _build_clean_synthetic_corpus(n_docs=4)
    report = run_deterministic_hyperontology_checker(
        clean_hyper,
        expected_doc_ids=doc_ids,
        long_answers={"doc_1": "This concluding answer sentence never appears anywhere in the context graph."},
        strict=True,
    )
    assert report["passed"] is True
    assert report["non_prime_node_count"] == 0
    assert report["invalid_crt_edge_count"] == 0
    assert report["heuristic_edge_count"] == 0
    assert report["junk_nodes"] == []

    # (a) Mutate with composite prime_label (2045) -> raises AssertionError
    mut_prime = copy.deepcopy(clean_hyper)
    mut_prime.nodes["n_compound_1"].prime_label = 2045
    with pytest.raises(AssertionError, match="non_prime_node_count"):
        run_deterministic_hyperontology_checker(mut_prime, expected_doc_ids=doc_ids, strict=True)

    # (b) Mutate with junk section-header node ("pmid") -> raises AssertionError
    mut_junk = copy.deepcopy(clean_hyper)
    mut_junk.add_node(HyperNode(id="pmid", name="PMID"))
    assign_true_primes(mut_junk)
    TopologicalIndexer(mut_junk)
    with pytest.raises(AssertionError, match="junk_nodes"):
        run_deterministic_hyperontology_checker(mut_junk, expected_doc_ids=doc_ids, strict=True)

    # (c) Mutate with heuristic fallback edge ID ("h_abc_c0_s0") -> raises AssertionError
    mut_heur = copy.deepcopy(clean_hyper)
    heur_edge = HyperEdge(
        id="h_abc_c0_s0",
        nodes=["n_compound_1", "n_receptor_1"],
        relation="relates_in_context",
        domain_scope=["doc_1"],
        provenance={"doc_id": "doc_1"},
        notes="Heuristic sentence fallback edge inserted silently on timeout.",
    )
    mut_heur.add_edge(heur_edge)
    TopologicalIndexer(mut_heur)
    with pytest.raises(AssertionError, match="heuristic_edge_count"):
        run_deterministic_hyperontology_checker(mut_heur, expected_doc_ids=doc_ids, strict=True)


def test_provenance_anchored_hybrid_and_tau_gate():
    hyper = Hyperontology(name="HybridProvTest")
    doc_texts: dict[str, str] = {}

    # 15 synthetic biomedical abstracts so BM25 IDF matches realistic corpus scale around tau_bm25=10.0
    doc_texts["doc_target"] = (
        "Empagliflozin sodium glucose cotransporter inhibition attenuates proximal tubular "
        "hyperfiltration glomerular albuminuria cardiorenal fibrosis in diabetic nephropathy."
    )
    doc_texts["doc_competitor"] = (
        "Empagliflozin sodium glucose cotransporter inhibition modulates natriuresis "
        "ketogenesis plasma volume hematocrit in chronic heart failure cohorts."
    )
    for idx in range(3, 16):
        doc_texts[f"doc_bg_{idx}"] = (
            f"Randomized dermatology phototherapy protocol {idx} evaluates topical calcipotriol "
            f"epidermal keratinocyte plaque clearance over twelve weeks."
        )

    for nid, name in [
        ("n_empagliflozin", "Empagliflozin"),
        ("n_hyperfiltration", "Tubular Hyperfiltration"),
        ("n_albuminuria", "Glomerular Albuminuria"),
        ("n_natriuresis", "Natriuresis"),
    ]:
        hyper.add_node(HyperNode(id=nid, name=name))

    e_target_1 = HyperEdge(
        id="e_target_1",
        nodes=["n_empagliflozin", "n_hyperfiltration", "n_albuminuria"],
        relation="attenuates",
        lf_operator="LiquFunc0",
        provenance={"doc_id": "doc_target"},
        notes="Empagliflozin attenuates proximal tubular hyperfiltration and glomerular albuminuria.",
    )
    e_comp_1 = HyperEdge(
        id="e_comp_1",
        nodes=["n_empagliflozin", "n_natriuresis"],
        relation="modulates",
        lf_operator="CausFunc0",
        provenance={"doc_id": "doc_competitor"},
        notes="Empagliflozin modulates natriuresis and plasma volume.",
    )
    hyper.add_edge(e_target_1)
    hyper.add_edge(e_comp_1)
    TopologicalIndexer(hyper)

    retriever = ProvenanceAnchoredHybridRetriever(
        hyper=hyper,
        doc_texts=doc_texts,
        w_bm25=0.55,
        w_graph=0.45,
        tau_bm25=10.0,
        max_edges=4,
    )

    # In-scope query clears tau_bm25=10.0 and fuses BM25 + graph vote to pick doc_target
    res_ok = retriever.retrieve(
        question=(
            "Does empagliflozin sodium glucose cotransporter inhibition attenuate "
            "tubular hyperfiltration and glomerular albuminuria in diabetic nephropathy?"
        ),
        nav_edges=[e_target_1],
        nav_refused=False,
    )
    assert res_ok["refused"] is False
    assert res_ok["doc_id"] == "doc_target"
    assert res_ok["top1_bm25"] >= 10.0
    assert doc_texts["doc_target"] in res_ok["evidence"]
    assert any(e.id == "e_target_1" for e in res_ok["edges"])

    # Out-of-scope query falls below tau_bm25=10.0 -> refused
    res_oos = retriever.retrieve(
        question="Astrophysical neutron star magnetosphere synchrotron emission spectrum",
        nav_edges=[e_target_1],
        nav_refused=False,
    )
    assert res_oos["refused"] is True
    assert res_oos["doc_id"] is None
    assert res_oos["edges"] == []
    assert res_oos["top1_bm25"] < 10.0

    # Navigator refusal also forces refusal regardless of lexical score
    res_nav_ref = retriever.retrieve(
        question="Empagliflozin sodium glucose cotransporter inhibition tubular hyperfiltration albuminuria",
        nav_edges=[],
        nav_refused=True,
    )
    assert res_nav_ref["refused"] is True
    assert res_nav_ref["doc_id"] is None


def test_2hop_bridge_retriever_discovers_implicit_second_doc():
    hyper = Hyperontology(name="Bridge2HopTest")
    doc_texts = {
        "doc_A": "Tirzepatide dual incretin agonist strongly upregulates adiponectin secretion in visceral adipocytes.",
        "doc_B": "Elevated circulating adiponectin suppresses hepatic stellate myofibroblast collagen deposition.",
        "doc_C": "Pembrolizumab checkpoint blockade restores cytotoxic lymphocyte interferon gamma release.",
        "doc_D": "Vancomycin glycopeptide therapy clears methicillin resistant staphylococcus bacteremia.",
        "doc_E": "acetazolamide carbonic anhydrase inhibition lowers intraocular aqueous humor pressure.",
    }

    nodes = [
        HyperNode(id="n_tirzepatide", name="Tirzepatide"),
        HyperNode(id="n_adiponectin", name="Adiponectin"),  # unique degree-2 bridge node shared only by doc_A & doc_B
        HyperNode(id="n_stellate_fibrosis", name="Hepatic Stellate Collagen Deposition"),
        HyperNode(id="n_pembrolizumab", name="Pembrolizumab"),
        HyperNode(id="n_ifng", name="Interferon Gamma"),
        HyperNode(id="n_vancomycin", name="Vancomycin"),
        HyperNode(id="n_mrsa", name="MRSA Bacteremia"),
        HyperNode(id="n_acetazolamide", name="Acetazolamide"),
        HyperNode(id="n_iop", name="Intraocular Pressure"),
    ]
    for n in nodes:
        hyper.add_node(n)

    edges = [
        HyperEdge(
            id="e_docA",
            nodes=["n_tirzepatide", "n_adiponectin"],
            relation="upregulates",
            provenance={"doc_id": "doc_A"},
            notes="Tirzepatide strongly upregulates adiponectin secretion.",
        ),
        HyperEdge(
            id="e_docB",
            nodes=["n_adiponectin", "n_stellate_fibrosis"],
            relation="suppresses",
            provenance={"doc_id": "doc_B"},
            notes="Adiponectin suppresses hepatic stellate collagen deposition.",
        ),
        HyperEdge(
            id="e_docC",
            nodes=["n_pembrolizumab", "n_ifng"],
            relation="restores",
            provenance={"doc_id": "doc_C"},
            notes="Pembrolizumab restores lymphocyte interferon gamma release.",
        ),
        HyperEdge(
            id="e_docD",
            nodes=["n_vancomycin", "n_mrsa"],
            relation="clears",
            provenance={"doc_id": "doc_D"},
            notes="Vancomycin clears methicillin resistant staphylococcus bacteremia.",
        ),
        HyperEdge(
            id="e_docE",
            nodes=["n_acetazolamide", "n_iop"],
            relation="lowers",
            provenance={"doc_id": "doc_E"},
            notes="Acetazolamide lowers intraocular aqueous humor pressure.",
        ),
    ]
    for e in edges:
        hyper.add_edge(e)
    TopologicalIndexer(hyper)

    bridge_retriever = HyperOnto2HopBridgeRetriever(hyper=hyper, doc_texts=doc_texts)
    # Query mentions doc_A entity (Tirzepatide) + bridge concept (Adiponectin) ONLY; never mentions doc_B's hepatic target
    result = bridge_retriever.retrieve_pair(
        "Through tirzepatide upregulation of adiponectin secretion, what downstream tissue effect is mediated?"
    )
    assert set(result["doc_ids"]) == {"doc_A", "doc_B"}
    assert "n_adiponectin" in result["shared_bridge_nodes"]
    assert doc_texts["doc_A"] in result["evidence"]
    assert doc_texts["doc_B"] in result["evidence"]


def test_streaming_no_fallback_compiler_and_cached_soft_cosine():
    assert auto_hyperontology.__version__ == "0.6.3"

    # Verify LRU cache on sngram_feature_vector and fast_soft_cosine_similarity behavior
    sngram_feature_vector.cache_clear()
    v1 = sngram_feature_vector("Rapamycin inhibits mTORC1 signaling in aged T lymphocytes.")
    v2 = sngram_feature_vector("Rapamycin inhibits mTORC1 signaling in aged T lymphocytes.")
    v3 = sngram_feature_vector("Rapamycin suppresses mTORC1 pathway in senescent lymphocytes.")
    assert v1 == v2
    assert sngram_feature_vector.cache_info().hits >= 1
    sc_soft = soft_cosine_similarity(v1, v3, alpha=0.5, identity_s=False)
    sc_id = fast_soft_cosine_similarity(v1, v3, alpha=0.5, identity_s=True)
    assert sc_soft >= sc_id > 0.0

    # Verify Cloudflare-safe streaming parameters & junk-node filtering offline via mock
    captured: dict = {}
    mock_payload_Obj = {
        "nodes": [
            {"id": "pmid", "name": "PMID"},
            {"id": "background", "name": "Background"},
            {"id": "n_rapamycin", "name": "Rapamycin", "categories": ["Molecule"]},
            {"id": "n_mtorc1", "name": "mTORC1 Complex", "categories": ["Structure"]},
        ],
        "hyperedges": [
            {
                "id": "h_rapa_mtor",
                "type": "CausalLink",
                "relation": "inhibits",
                "connects": ["pmid", "n_rapamycin", "n_mtorc1"],
                "notes": "Rapamycin allosterically inhibits the mTORC1 signaling complex.",
            }
        ],
    }
    encoded_json = json.dumps(mock_payload_Obj)
    mid = len(encoded_json) // 2

    class _MockStreamResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=True):
            yield json.dumps({"response": encoded_json[:mid], "done": False})
            yield json.dumps({"response": encoded_json[mid:], "done": True})

        def close(self):
            return None

    def _fake_post(url, headers=None, json=None, stream=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        captured["stream"] = stream
        captured["timeout"] = timeout
        return _MockStreamResponse()

    client = OllamaClient(base_url="http://127.0.0.1:11434", model="qwen3:8b")
    extractor = AutoHyperontologyExtractor(ollama_client=client, strict_no_fallback=True)
    assert extractor.strict_no_fallback is True

    with patch("auto_hyperontology.extractor.requests.post", side_effect=_fake_post):
        compiled = extractor.extract_from_text(
            "Rapamycin allosterically inhibits the mTORC1 signaling complex in mammalian cells.",
            default_domain="Pharmacology",
            doc_id="doc_rapa",
        )

    assert captured["stream"] is True
    assert captured["timeout"] == (20, 90)
    assert captured["json"]["stream"] is True
    assert captured["json"]["think"] is False
    assert captured["json"]["keep_alive"] == "20m"
    assert captured["json"]["options"]["num_ctx"] == 6144
    assert captured["json"]["options"]["num_predict"] == 2560
    assert "pmid" not in compiled.nodes
    assert "background" not in compiled.nodes
    assert "n_rapamycin" in compiled.nodes
    assert "n_mtorc1" in compiled.nodes
    assert "h_rapa_mtor" in compiled.edges

    # Verify strict_no_fallback raises explicit ValueError / RuntimeError on broken LLM output
    def _failing_post(*args, **kwargs):
        raise ConnectionError("Simulated endpoint failure")

    with patch("auto_hyperontology.extractor.requests.post", side_effect=_failing_post):
        with pytest.raises((ValueError, RuntimeError)):
            extractor.extract_from_text("Rapamycin inhibits mTORC1 signaling.", default_domain="Bio")
