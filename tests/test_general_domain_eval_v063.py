"""
100% offline unit tests for Auto-Hyperontology v0.6.3 general-domain multi-hop
validation harness (`general_domain_benchmark.py`), CLI dry-run, and Colab notebook.
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from auto_hyperontology import (
    DenseEmbeddingIndex,
    HyperEdge,
    HyperNode,
    Hyperontology,
    OllamaClient,
    PrecisionIDFSeedGrounder,
    TopologicalIndexer,
    classify_hop_visibility,
    compile_general_domain_hyperontology,
    compute_similarity_weights,
    compute_statistical_comparisons,
    mcnemar_exact_test,
    normalize_multihop_records,
    paired_bootstrap_ci,
    project_hyperontology_to_binary_kg,
    run_general_domain_benchmark,
    score_qa_prediction,
    validate_rocm_model_tag,
)
from auto_hyperontology.general_domain_benchmark import (
    build_navigator,
    build_oos_items,
    extract_final_answer,
    normalize_qa_answer,
)
from auto_hyperontology.topology import _is_prime

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_cli_module():
    cli_path = REPO_ROOT / "examples" / "run_general_domain_multihop_benchmark.py"
    spec = importlib.util.spec_from_file_location("gd_cli", cli_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hotpotqa_and_2wiki_normalization_and_hop_visibility():
    # 1. HuggingFace dict-of-lists HotpotQA format (bridge + comparison)
    hf_records = [
        {
            "id": "hq_bridge_1",
            "question": "Which studio produced the film directed by the creator of Starlight Alley?",
            "answer": "Nova Pictures",
            "type": "bridge",
            "context": {
                "title": ["Starlight Alley", "Orbit Horizon (film)", "Unrelated Distractor"],
                "sentences": [
                    ["Starlight Alley was created by Elena Vance in 2018."],
                    ["Orbit Horizon was directed by Elena Vance and produced by Nova Pictures."],
                    ["A recipe for sourdough bread uses flour and water."],
                ],
            },
            "supporting_facts": {
                "title": ["Starlight Alley", "Orbit Horizon (film)"],
                "sent_id": [0, 0],
            },
        },
        {
            "id": "hq_comp_1",
            "question": "Were both Kepler Observatory and Palomar Observatory built in the twentieth century?",
            "answer": "yes",
            "type": "comparison",
            "context": {
                "title": ["Kepler Observatory", "Palomar Observatory"],
                "sentences": [
                    ["Kepler Observatory opened in 1965."],
                    ["Palomar Observatory began operating in 1949."],
                ],
            },
            "supporting_facts": {
                "title": ["Kepler Observatory", "Palomar Observatory"],
                "sent_id": [0, 0],
            },
        },
    ]

    docs_hf, items_hf = normalize_multihop_records(
        hf_records,
        dataset_name="hotpotqa",
        max_questions=10,
        max_distractors_per_q=1,
        seed=7,
    )
    assert len(items_hf) == 2
    by_type = {it.question_type: it for it in items_hf}
    assert by_type["bridge"].hop_visibility == "Implicit_Bridge_2Hop"
    assert by_type["comparison"].hop_visibility == "Explicit_2Hop"
    assert len(by_type["bridge"].gold_supporting_doc_ids) == 2
    assert len(docs_hf) == 5  # 4 gold paragraphs + 1 distractor

    # 2. Raw JSON list-of-pairs 2WikiMultiHopQA format
    raw_2wiki = [
        {
            "_id": "2w_01",
            "question": "Where was the composer of Alpine Sonata born?",
            "answer": "Vienna",
            "type": "compositional",
            "context": [
                ["Alpine Sonata", ["Alpine Sonata was composed by Anton Berg."]],
                ["Anton Berg", ["Anton Berg was born in Vienna in 1885."]],
            ],
            "supporting_facts": [["Alpine Sonata", 0], ["Anton Berg", 0]],
        }
    ]
    docs_2w, items_2w = normalize_multihop_records(raw_2wiki, dataset_name="2wikimultihopqa", max_questions=5)
    assert len(items_2w) == 1
    assert items_2w[0].dataset == "2wikimultihopqa"
    assert items_2w[0].hop_visibility == "Implicit_Bridge_2Hop"
    assert len(docs_2w) == 2

    assert classify_hop_visibility(
        "Compare Mount Etna and Mount Stromboli elevations.",
        ["Mount Etna", "Mount Stromboli"],
        question_type="bridge",
    ) == "Explicit_2Hop"

    oos = build_oos_items(n_oos=20)
    assert len(oos) == 20
    assert all(x.scope == "OUT_OF_SCOPE" and x.gold_answer == "REFUSE" for x in oos)


def test_qa_metrics_em_f1_swf1_and_refusal():
    assert normalize_qa_answer("The Alenia Spazio, Inc.") == "alenia spazio inc"
    ans, ref = extract_final_answer("<think>reasoning</think>\nFINAL_ANSWER: Alenia Spazio")
    assert (ans, ref) == ("Alenia Spazio", False)

    ans_r, ref_r = extract_final_answer("FINAL_ANSWER: INSUFFICIENT_EVIDENCE")
    assert ref_r is True and ans_r == "REFUSE"

    # Exact match & partial token F1
    s_exact = score_qa_prediction("The Alenia Spazio", False, "Alenia Spazio", "IN_SCOPE")
    assert s_exact["em"] == 1.0 and s_exact["f1"] == 1.0 and s_exact["false_refused"] == 0.0

    s_partial = score_qa_prediction("Limestone Pier", False, "Limestone Pier Counterweights", "IN_SCOPE")
    assert s_partial["em"] == 0.0 and 0.7 < s_partial["f1"] < 0.9

    # Polarity guard for yes/no
    s_pol = score_qa_prediction("yes definitely", False, "yes", "IN_SCOPE")
    assert s_pol["f1"] == 0.0

    # OOS refusal reward vs. false-refusal penalty
    s_oos_ok = score_qa_prediction("REFUSE", True, "REFUSE", "OUT_OF_SCOPE")
    assert s_oos_ok["oos_refused"] == 1.0 and s_oos_ok["f1"] == 1.0
    s_false_ref = score_qa_prediction("REFUSE", True, "Alenia Spazio", "IN_SCOPE")
    assert s_false_ref["false_refused"] == 1.0 and s_false_ref["f1"] == 0.0

    # Duplicate questions reduce SoftCard below N
    qs = [
        "Which company built the antenna on the Cassini spacecraft?",
        "Which company built the antenna on the Cassini spacecraft?",
        "What melting phenomenon occurs at the Mariana Trench subduction zone?",
        "Did Baroque fugue originate earlier than Classical sonata form?",
    ]
    sw = compute_similarity_weights(qs, width_factor=0.2)
    assert len(sw["weights"]) == 4
    assert sw["soft_card"] < 4.0
    assert sw["weights"][0] < sw["weights"][2]


def test_rocm_hardware_guardrail_rejects_mlx_and_nvfp4():
    assert validate_rocm_model_tag("qwen4:latest") == "qwen4:latest"
    assert validate_rocm_model_tag("qwen3:4b-instruct-2507-q4_K_M") == "qwen3:4b-instruct-2507-q4_K_M"
    assert validate_rocm_model_tag("nimble-v3:9b-q4_K_M") == "nimble-v3:9b-q4_K_M"

    for bad_tag in (
        "nemotron-3.5-decision:latest",
        "llama-3.2-mlx:4bit",
        "qwen3-30b-nvfp4",
        "model-fp4-quant",
        "",
    ):
        with pytest.raises(ValueError):
            validate_rocm_model_tag(bad_tag)


def test_precision_idf_seed_grounder_caps_super_hubs():
    hyper = Hyperontology(name="SuperHubTest")
    # 200 nodes sharing super-hub token "commonhub" + 1 specific node "magnetosphere"
    for i in range(200):
        hyper.add_node(HyperNode(id=f"n_item_{i:03d}", name=f"Commonhub Entity {i}"))
    hyper.add_node(HyperNode(id="n_specific_target", name="Saturnian Magnetosphere"))
    hyper.add_edge(
        HyperEdge(
            id="e_link",
            nodes=["n_item_000", "n_specific_target"],
            relation="observes",
            notes="Instrument observes the Saturnian magnetosphere environment.",
        )
    )
    TopologicalIndexer(hyper)

    grounder = PrecisionIDFSeedGrounder(hyper, max_node_df_frac=0.08, max_node_df_abs=40, max_seeds=6)
    seeds = grounder.extract_seeds("Which commonhub entity observes the saturnian magnetosphere?")
    assert "n_specific_target" in seeds
    # Super-hub token matches 200 nodes (> max_df_limit=16), so generic items are not flooded in
    assert len(seeds) == 1


def test_end_to_end_offline_general_domain_benchmark_harness(tmp_path: Path):
    cli = _load_cli_module()
    doc_texts, items, mock_payloads = cli.build_offline_synthetic_suite()

    recorded_kwargs: list[dict] = []
    client = OllamaClient(base_url="http://127.0.0.1:9", model="qwen4:latest", timeout=(5, 5))

    def _fake_generate(prompt, system_prompt=None, **kwargs):
        recorded_kwargs.append(kwargs)
        for text, payload in mock_payloads.items():
            if text in prompt:
                return json.dumps(payload)
        raise RuntimeError("No synthetic fixture matched prompt")

    with patch.object(client, "generate", side_effect=_fake_generate):
        hyper, audit = compile_general_domain_hyperontology(
            doc_texts=doc_texts,
            client=client,
            out_dir=tmp_path,
            checkpoint_every=4,
            retry_deficient=False,
            strict_audit=True,
        )

    assert audit["passed"] is True
    assert audit["non_prime_node_count"] == 0
    assert audit["heuristic_edge_count"] == 0
    assert audit["junk_nodes"] == []
    assert audit["invalid_crt_edge_count"] == 0
    assert all(k.get("num_ctx") == 6144 and k.get("num_predict") == 2560 for k in recorded_kwargs)

    nav = build_navigator("topsis")
    report = run_general_domain_benchmark(
        hyper=hyper,
        doc_texts=doc_texts,
        items=items,
        student_specs=[("OfflineSim", None)],
        navigator=nav,
        out_dir=tmp_path,
        tau_bm25=10.0,
        scale_tau_for_small_corpus=True,
        checkpoint_every=6,
        qa_fn=cli._make_offline_qa_fn(items),
        resume=False,
    )

    by_method = {r["method"]: r for r in report["summary_rows"]}
    assert set(by_method.keys()) == {
        "Plaintext_BM25_Top3",
        "Plaintext_Dense_Top3",
        "Hybrid_BM25_Dense_RRF_Top3",
        "BinaryKG_k2_Clique_2Hop",
        "SystemOne_ProvAnchored_Hybrid",
        "HyperOnto_2Hop_Bridge_ProvHybrid",
        "HyperOnto_2Hop_Bridge_EdgesOnly",
    }
    assert report["dense_backend"] == "offline_hash"
    assert len(report["significance_rows"]) == 6

    bridge = by_method["HyperOnto_2Hop_Bridge_ProvHybrid"]
    single = by_method["SystemOne_ProvAnchored_Hybrid"]
    bm25 = by_method["Plaintext_BM25_Top3"]
    dense = by_method["Plaintext_Dense_Top3"]
    rrf = by_method["Hybrid_BM25_Dense_RRF_Top3"]

    assert bridge["implicit_both_hit_pct"] == 100.0
    assert bridge["implicit_both_hit_pct"] > single["implicit_both_hit_pct"]
    assert bridge["oos_refusal_pct"] == 100.0
    assert bm25["oos_refusal_pct"] == 0.0
    assert dense["oos_refusal_pct"] == 0.0
    assert rrf["oos_refusal_pct"] == 0.0
    assert bridge["all_sw_f1_pct"] > bm25["all_sw_f1_pct"]
    assert bridge["all_sw_f1_ci_low_pct"] <= bridge["all_sw_f1_pct"] <= bridge["all_sw_f1_ci_high_pct"]
    assert bridge["trace_verified_pct"] == 100.0

    # Verify resumable checkpoint files exist and are non-empty
    assert (tmp_path / "detailed_general_domain_v063.csv").exists()
    assert (tmp_path / "summary_general_domain_v063.csv").exists()
    assert (tmp_path / "stats_significance_general_v063.csv").exists()
    assert (tmp_path / "stats_significance_general_v063.json").exists()
    assert (tmp_path / "dense_doc_embeddings_v063.json").exists()
    assert (tmp_path / "swf1_weights_general_v063.json").exists()
    assert (tmp_path / "hyperonto_audit_general_v063.json").exists()

    # Re-running with resume=True skips already-completed rows cleanly
    resumed = run_general_domain_benchmark(
        hyper=hyper,
        doc_texts=doc_texts,
        items=items,
        student_specs=[("OfflineSim", None)],
        navigator=nav,
        out_dir=tmp_path,
        tau_bm25=10.0,
        scale_tau_for_small_corpus=True,
        qa_fn=lambda q, e, m: (_ for _ in ()).throw(AssertionError("Resume should not recompute completed rows")),
        resume=True,
    )
    assert len(resumed["detailed_rows"]) == len(report["detailed_rows"])


def test_cli_offline_dry_run_and_colab_notebook_syntax(tmp_path: Path):
    cli_path = REPO_ROOT / "examples" / "run_general_domain_multihop_benchmark.py"
    proc = subprocess.run(
        [sys.executable, str(cli_path), "--offline-dry-run", "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    summary_csv = tmp_path / "summary_general_domain_v063.csv"
    stats_csv = tmp_path / "stats_significance_general_v063.csv"
    assert summary_csv.exists()
    assert stats_csv.exists()
    with open(summary_csv, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 7
    assert "HyperOnto_2Hop_Bridge_ProvHybrid" in proc.stdout
    assert "Hybrid_BM25_Dense_RRF_Top3" in proc.stdout
    assert "BinaryKG_k2_Clique_2Hop" in proc.stdout
    assert "Paired Statistical Significance" in proc.stdout

    nb_path = REPO_ROOT / "notebooks" / "Auto_Hyperontology_v06_3_GeneralDomain_MultiHop.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 7
    for idx, cell in enumerate(code_cells):
        src_lines = [
            ln for ln in "".join(cell.get("source", [])).splitlines()
            if not ln.lstrip().startswith("!")
        ]
        ast.parse("\n".join(src_lines), filename=f"{nb_path.name}#cell_{idx}")


def test_dense_index_and_rrf_fusion_offline(tmp_path: Path):
    doc_texts = {
        "doc_astro": "Cassini spacecraft entered Saturnian orbit and relayed telemetry from Huygens probe on Titan.",
        "doc_arch": "Gothic cathedral nave vaults transfer lateral thrust via flying buttress ribs into limestone piers.",
        "doc_music": "Baroque fugue counterpoint interweaves polyphonic subjects across independent vocal voices.",
        "doc_geo": "Oceanic basalt slabs subduct along the Mariana trench inducing hydrous mantle melting.",
    }
    cache_file = tmp_path / "dense_cache.json"
    idx1 = DenseEmbeddingIndex(doc_texts, cache_path=cache_file, backend="offline")
    assert idx1.active_backend == "offline_hash"
    assert cache_file.exists()

    ranked_dense = idx1.rank("Saturnian orbit telemetry Huygens probe Titan", top_k=3)
    assert ranked_dense[0][0] == "doc_astro"

    # Reload from atomic cache
    idx2 = DenseEmbeddingIndex(doc_texts, cache_path=cache_file, backend="offline")
    assert idx2.rank("Gothic cathedral flying buttress limestone piers", top_k=1)[0][0] == "doc_arch"

    # Verify RRF fusion combines BM25 and Dense rankings properly
    bm25_mock = [("doc_geo", 8.0), ("doc_astro", 7.5), ("doc_arch", 1.0)]
    rrf = idx2.rrf_rank("Saturnian orbit telemetry Huygens probe Titan", bm25_ranked=bm25_mock, top_k=3, rrf_k=60)
    assert rrf[0][0] == "doc_astro"
    assert rrf[0][1] > rrf[1][1]


def test_binary_kg_k2_clique_projection():
    hyper = Hyperontology(name="NaryToBinaryTest")
    for nid in ("n_a", "n_b", "n_c", "n_d"):
        hyper.add_node(HyperNode(id=nid, name=nid.upper()))
    # k=3 edge -> 3 binary edges; k=4 edge -> 6 binary edges => total 9 dyadic edges
    hyper.add_edge(
        HyperEdge(
            id="e_triad",
            nodes=["n_a", "n_b", "n_c"],
            relation="interacts",
            provenance={"doc_id": "doc_1"},
            notes="Triadic interaction among vertices A, B, and C.",
        )
    )
    hyper.add_edge(
        HyperEdge(
            id="e_quad",
            nodes=["n_a", "n_b", "n_c", "n_d"],
            relation="coordinates",
            provenance={"doc_id": "doc_2"},
            notes="Tetradic coordination across vertices A, B, C, and D.",
        )
    )
    TopologicalIndexer(hyper)

    bin_hyper = project_hyperontology_to_binary_kg(hyper)
    assert len(bin_hyper.edges) == 9
    assert all(e.cardinality == 2 for e in bin_hyper.edges.values())
    assert all(_is_prime(n.prime_label) for n in bin_hyper.nodes.values())
    bin_idx = TopologicalIndexer(bin_hyper)
    assert bin_idx.verify_crt_keys()["all_valid"] is True


def test_paired_bootstrap_ci_and_mcnemar_exact():
    # Strictly dominating paired scores -> positive CI and p < 0.01
    scores_a = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    scores_b = [0.0, 0.0, 0.2, 0.0, 0.1, 0.0, 0.0, 0.2, 0.0, 0.0]
    res_dom = paired_bootstrap_ci(scores_a, scores_b, n_resamples=1000, seed=7)
    assert res_dom["delta_pct"] > 90.0
    assert res_dom["ci_low_pct"] > 80.0
    assert res_dom["p_value"] < 0.01

    # Identical scores -> delta 0 and p == 1.0
    res_eq = paired_bootstrap_ci(scores_a, scores_a, n_resamples=1000, seed=7)
    assert res_eq["delta_pct"] == 0.0
    assert res_eq["p_value"] == 1.0

    # Exact binomial McNemar: 10 wins vs 0 losses -> p = 2 * 0.5^10 = 0.001953
    mc = mcnemar_exact_test([1] * 10, [0] * 10)
    assert mc["a_only"] == 10
    assert mc["b_only"] == 0
    assert mc["discordant"] == 10
    assert mc["p_value"] == pytest.approx(2.0 * (0.5 ** 10), abs=1e-6)

    # Identical binary hits -> p == 1.0
    mc_eq = mcnemar_exact_test([1, 0, 1, 0], [1, 0, 1, 0])
    assert mc_eq["p_value"] == 1.0
    assert compute_statistical_comparisons([], []) == []


def test_ollama_client_json_format_payload(monkeypatch):
    """OllamaClient(json_format=True) must include format='json' in /api/generate payload."""
    from unittest.mock import MagicMock
    from auto_hyperontology import extractor

    captured = {}

    def fake_post(url, headers=None, json=None, stream=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.iter_lines.return_value = ['{"response":"{}","done":true}']
        resp.close.return_value = None
        return resp

    monkeypatch.setattr(extractor.requests, "post", fake_post)
    client = extractor.OllamaClient(base_url="http://example.invalid", model="qwen3:8b", json_format=True)
    out = client.generate("hello")
    assert out == "{}"
    assert captured["json"]["format"] == "json"
    assert captured["json"]["stream"] is True
    assert captured["json"]["think"] is False


def test_system_one_verified_schema_and_fallbacks(monkeypatch):
    """SystemOneNavigator must send the verified state/questions schema and gate OPT_OUT / low confidence."""
    from unittest.mock import MagicMock
    from auto_hyperontology import navigator as nav_mod

    state = nav_mod.NavigationState(
        hop=0,
        max_hops=3,
        max_soft_cos=0.45,
        mean_soft_cos=0.35,
        lf_intent_match=False,
        polarity_conflict=False,
        seed_coverage=1.0,
        distinct_domains=2,
        max_raptor_tier=0,
        mean_arity=2.5,
        candidate_count=4,
        selected_count=2,
        estimated_tokens=300,
        token_budget=1600,
        raptor_layer="L2",
    )
    nav = nav_mod.SystemOneNavigator(base_url="http://example.invalid", model="nimble-v3:9b-q4_K_M")

    # 1. Valid STOP response under verified /v1/systemone schema
    captured = {}

    def post_stop(url, headers=None, json=None, timeout=None):
        captured["payload"] = json
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "answers": {"action": {"choice": "STOP", "confidence": 0.92, "probabilities": {"STOP": 0.92}}}
        }
        return resp

    monkeypatch.setattr(nav_mod.requests, "post", post_stop)
    action, rationale = nav.decide(state, "Who directed the film?")
    assert action == nav_mod.NavigationAction.STOP
    assert "state" in captured["payload"] and "questions" in captured["payload"]
    assert "action" in captured["payload"]["questions"]
    assert "System-One router selected STOP" in rationale

    # 2. OPT_OUT defers to DecisionTree
    def post_opt_out(url, headers=None, json=None, timeout=None):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "answers": {"action": {"choice": "OPT_OUT", "confidence": 0.80, "probabilities": {"OPT_OUT": 0.80}}}
        }
        return resp

    monkeypatch.setattr(nav_mod.requests, "post", post_opt_out)
    _, rationale = nav.decide(state, "Ambiguous question?")
    assert "fallback->DecisionTree" in rationale

    # 3. Low confidence defers to DecisionTree
    def post_low_conf(url, headers=None, json=None, timeout=None):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "answers": {"action": {"choice": "EXPAND_1HOP", "confidence": 0.12, "probabilities": {"EXPAND_1HOP": 0.12}}}
        }
        return resp

    monkeypatch.setattr(nav_mod.requests, "post", post_low_conf)
    _, rationale = nav.decide(state, "Uncertain question?")
    assert "fallback->DecisionTree" in rationale
