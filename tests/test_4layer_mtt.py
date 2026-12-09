import math
import os
import tempfile
import unittest

from auto_hyperontology import (
    Hyperontology,
    HyperNode,
    HyperEdge,
    HyperRAG,
    TopologicalIndexer,
    MELCUK_LEXICAL_FUNCTIONS,
    LexicalFunctionCanonicalizer,
    CRTCongruenceEncoder,
    extract_sngrams,
    build_psd_similarity_matrix,
    soft_cosine_similarity,
    sngram_feature_vector,
    prime_jump_traverse,
    lf_classes_compatible,
)


class TestFourLayerMTTArchitecture(unittest.TestCase):
    def test_layer1_sngrams_and_psd_soft_cosine(self):
        text_a = "Metformin significantly inhibits hepatic gluconeogenesis in patients with diabetes."
        text_b = "Metformin strongly suppresses hepatic glucose production in diabetic patients."
        sng_a = extract_sngrams(text_a, n_max=3)
        self.assertTrue(any("[" in s and "]" in s for s in sng_a))
        self.assertTrue(any("," in s for s in sng_a), "Expected bifurcated sn-gram with comma")

        # Verify PSD symmetry and x^T S x >= 0
        feats = sng_a[:12]
        S = build_psd_similarity_matrix(feats, alpha=0.5)
        m = len(feats)
        for i in range(m):
            self.assertAlmostEqual(S[i][i], 1.0, places=6)
            for j in range(m):
                self.assertAlmostEqual(S[i][j], S[j][i], places=6)
        # Quadratic form with alternating signs must be >= 0
        x = [1.0 if i % 2 == 0 else -1.0 for i in range(m)]
        quad = sum(x[i] * S[i][j] * x[j] for i in range(m) for j in range(m))
        self.assertGreaterEqual(quad, -1e-9)

        # Soft cosine must collapse to standard cosine when identity_s=True
        va = sngram_feature_vector(text_a)
        vb = sngram_feature_vector(text_b)
        sc_soft = soft_cosine_similarity(va, vb, alpha=0.5, identity_s=False)
        sc_cos = soft_cosine_similarity(va, vb, alpha=0.5, identity_s=True)
        self.assertGreaterEqual(sc_soft, sc_cos)
        self.assertGreater(sc_soft, 0.25)

    def test_layer2_mtt_support_verb_promotion_and_bypass(self):
        canon = LexicalFunctionCanonicalizer()
        self.assertGreaterEqual(len(MELCUK_LEXICAL_FUNCTIONS), 60)

        # Support-verb promotion (Oper1) + intensity modifier (Magn)
        res = canon.canonicalize_edge(
            relation="performs a biopsy",
            relation_type="ClinicalProcedure",
            notes="Clinician performs a significant biopsy to confirm diagnosis.",
        )
        self.assertTrue(res["support_verb_promoted"])
        self.assertEqual(res["canonical_relation"], "biopsy")
        self.assertIn("Magn", res["lf_modifiers"])
        self.assertFalse(res["bypassed"])

        # Causation vs Liquidation tagging
        res_caus = canon.canonicalize_edge("induces apoptosis", notes="p53 induces apoptosis")
        res_liqu = canon.canonicalize_edge("inhibits apoptosis", notes="Bcl-2 inhibits apoptosis")
        self.assertEqual(res_caus["lf_operator"], "CausFunc0")
        self.assertEqual(res_liqu["lf_operator"], "LiquFunc0")
        self.assertFalse(lf_classes_compatible("CausFunc0", "LiquFunc0"))
        self.assertTrue(lf_classes_compatible("CausFunc0", "Caus"))

        # Symbolic bypass for SMILES & equations
        res_smiles = canon.canonicalize_edge("CC(=O)OC1=CC=CC=C1C(=O)O")
        self.assertTrue(res_smiles["bypassed"])
        self.assertEqual(res_smiles["lf_operator"], "Neutral")

    def test_layer3_canonical_merge_respects_polarity(self):
        h = Hyperontology("ClinicalMergeTest")
        for nid in ("metformin", "gluconeogenesis", "liver"):
            h.add_node(HyperNode(id=nid, name=nid.title(), domains=["Medicine"]))

        # Two near-duplicate Liquidation edges on same nodes -> should merge
        e1 = HyperEdge(
            id="e1",
            nodes=["metformin", "gluconeogenesis", "liver"],
            relation="inhibits",
            notes="Metformin inhibits hepatic gluconeogenesis in liver.",
            lf_operator="LiquFunc0",
            sngrams=extract_sngrams("Metformin inhibits hepatic gluconeogenesis"),
        )
        e2 = HyperEdge(
            id="e2",
            nodes=["metformin", "gluconeogenesis", "liver"],
            relation="inhibits",
            notes="Metformin inhibits hepatic gluconeogenesis in the liver.",
            lf_operator="LiquFunc0",
            sngrams=extract_sngrams("Metformin inhibits hepatic gluconeogenesis"),
        )
        # Contradictory Causation edge on same nodes -> must NOT merge
        e3 = HyperEdge(
            id="e3",
            nodes=["metformin", "gluconeogenesis", "liver"],
            relation="induces",
            notes="Hypothetical pathway induces hepatic gluconeogenesis.",
            lf_operator="CausFunc0",
            sngrams=extract_sngrams("pathway induces hepatic gluconeogenesis"),
        )
        h.add_edge(e1)
        h.add_edge(e2)
        h.add_edge(e3)

        merge_res = h.canonical_merge_edges(tau_merge=0.65)
        self.assertEqual(merge_res["merged_count"], 1)
        self.assertEqual(len(h.edges), 2)
        self.assertIn("e3", h.edges)

    def test_layer4_crt_lossless_and_prime_jump(self):
        enc = CRTCongruenceEncoder()
        key = enc.encode(sigma_mod=317, lf_id=51, arity=4, tier=2)
        sigma_m, lf_id, arity, tier = enc.decode(key)
        self.assertEqual((sigma_m, lf_id, arity, tier), (317, 51, 4, 2))

        items = [f"e{i}" for i in range(10)]
        jumped = prime_jump_traverse(items, stride_prime=3)
        self.assertEqual(len(jumped), 10)
        self.assertEqual(set(jumped), set(items))
        self.assertNotEqual(jumped, items)

    def test_normalized_retrieval_budget_and_json_roundtrip(self):
        h = Hyperontology("RoundTripTest")
        h.add_node(HyperNode(id="statin", name="Statin", domains=["Cardiology"], attributes={"definitional_note": "HMG-CoA reductase inhibitor", "extra_long": "x" * 400}))
        h.add_node(HyperNode(id="ldl", name="LDL Cholesterol", domains=["Cardiology"], attributes={"definitional_note": "Low-density lipoprotein"}))
        h.add_node(HyperNode(id="mi", name="Myocardial Infarction", domains=["Cardiology"]))
        e = HyperEdge(
            id="e_statin",
            nodes=["statin", "ldl", "mi"],
            relation="reduces",
            notes="Statin significantly reduces LDL cholesterol and lowers myocardial infarction risk.",
            lf_operator="LiquFunc0",
            lf_modifiers=["Magn"],
            tier=2,
            sngrams=extract_sngrams("Statin reduces LDL cholesterol"),
        )
        h.add_edge(e)

        idx = TopologicalIndexer(h)
        crt_check = idx.verify_crt_keys()
        self.assertTrue(crt_check["all_valid"])

        ranked = idx.schedule_normalized_retrieval(
            candidate_edges=[e],
            seed_nodes=["statin"],
            query_text="Does statin reduce LDL cholesterol?",
            lam=0.55,
        )
        self.assertEqual(len(ranked), 1)
        self.assertGreater(ranked[0][1], 0.0)

        # Compact peripheral node pruning
        compact_node = h.get_node("statin").to_slice_dict(compact=True)
        self.assertLessEqual(len(str(compact_node["attributes"])), 260)

        # Save & reload JSON preserving 4-layer metadata
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "mtt_test.json")
            h.save_json(fp)
            loaded = Hyperontology.load_json(fp)
            le = loaded.get_edge("e_statin")
            self.assertIsNotNone(le)
            self.assertEqual(le.lf_operator, "LiquFunc0")
            self.assertEqual(le.lf_id, MELCUK_LEXICAL_FUNCTIONS["LiquFunc0"])
            self.assertIn("Magn", le.lf_modifiers)
            self.assertEqual(le.tier, 2)
            self.assertEqual(le.crt_key, e.crt_key)

    def test_backwards_compatibility_with_biol1(self):
        biol_path = os.path.join(os.path.dirname(__file__), "..", "examples", "biol1.json")
        if os.path.exists(biol_path):
            rag = HyperRAG.load(biol_path, use_mtt_4layer=True)
            st = rag.stats()
            self.assertGreater(st["total_nodes"], 0)
            self.assertTrue(st["mtt_4layer_stats"]["crt_verification"]["all_valid"])


    def test_thinking_block_stripping_and_strict_token_budget(self):
        from auto_hyperontology.extractor import sanitize_json_payload
        raw_ollama = 'Thinking...\nAnalyzing biomedical abstract...\n...done thinking.\n{"nodes": [{"id": "n1"}], "hyperedges": []}'
        parsed = sanitize_json_payload(raw_ollama)
        self.assertEqual(len(parsed["nodes"]), 1)
        self.assertEqual(parsed["nodes"][0]["id"], "n1")

        biol_path = os.path.join(os.path.dirname(__file__), "..", "examples", "biol1.json")
        if os.path.exists(biol_path):
            rag = HyperRAG.load(biol_path, use_mtt_4layer=True, token_budget=600)
            res = rag.query("How do biological systems, DNA, cells, and evolution interact?", max_edges=6)
            self.assertLessEqual(res.metrics.context_tokens_used, 650)


if __name__ == "__main__":
    unittest.main()
