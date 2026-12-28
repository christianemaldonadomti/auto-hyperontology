#!/usr/bin/env python3
"""
CLI Runner — Auto-Hyperontology v0.6.3 General-Domain Multi-Hop Validation
==========================================================================
Compares:
  1. Plaintext_BM25_Top3
  2. SystemOne_ProvAnchored_Hybrid
  3. HyperOnto_2Hop_Bridge_ProvHybrid
  4. HyperOnto_2Hop_Bridge_EdgesOnly

Usage (live against IPICYT Linux + AMD Instinct MI210 ROCm server):
    OLLAMA_URL=https://api.intuytia.com python3 examples/run_general_domain_multihop_benchmark.py \
        --dataset hotpotqa --n-questions 50 --n-oos 20 \
        --compiler-model qwen3:8b \
        --decision-model nimble-v3:9b-q4_K_M \
        --embed-model nomic-embed-text-v2-moe:latest --embed-backend ollama \
        --student-models 4B=qwen3:4b-instruct-2507-q4_K_M,8B=qwen3:8b

Usage (100% offline smoke test, zero HTTP calls):
    python3 examples/run_general_domain_multihop_benchmark.py --offline-dry-run --out-dir /tmp/gd_dry_run
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

from auto_hyperontology.extractor import OllamaClient
from auto_hyperontology.general_domain_benchmark import (
    DEFAULT_COMPILER_MODEL,
    DEFAULT_DECISION_MODEL,
    DEFAULT_EMBED_MODEL,
    MultiHopQAItem,
    build_navigator,
    build_oos_items,
    compile_general_domain_hyperontology,
    load_hf_multihop_dataset,
    run_general_domain_benchmark,
    slugify_doc_id,
    validate_rocm_model_tag,
)


def _parse_student_specs(spec_csv: str, base_url: str) -> List[Tuple[str, OllamaClient]]:
    specs: List[Tuple[str, OllamaClient]] = []
    for raw in (spec_csv or "").split(","):
        token = raw.strip()
        if not token:
            continue
        if "=" in token:
            tier, model = token.split("=", 1)
        else:
            model = token
            tier = token.split(":")[0]
        tier_clean = tier.strip()
        model_clean = validate_rocm_model_tag(model.strip())
        specs.append(
            (
                tier_clean,
                OllamaClient(base_url=base_url, model=model_clean, temperature=0.0, timeout=(20, 90)),
            )
        )
    if not specs:
        raise ValueError("At least one valid --student-models entry is required.")
    return specs


def build_offline_synthetic_suite() -> Tuple[Dict[str, str], List[MultiHopQAItem], Dict[str, Dict[str, Any]]]:
    """
    Build a deterministic 8-question general-domain multi-hop suite
    (4 Explicit_2Hop comparison + 4 Implicit_Bridge_2Hop bridge + 4 OOS probes)
    across astronomy, architecture, music, history, computer science, and geology.
    """
    articles: List[Tuple[str, str, List[Dict[str, Any]], List[Dict[str, Any]]]] = [
        # --- Implicit Bridge Pair 1: Astronomy (bridge: cassini_spacecraft) ---
        (
            "Huygens Atmospheric Probe",
            "The Huygens Atmospheric Probe descended onto Titan in January 2005 after detaching from the Cassini Spacecraft.",
            [
                {"id": "huygens_probe", "name": "Huygens Atmospheric Probe", "categories": ["Structure"]},
                {"id": "titan_moon", "name": "Titan", "categories": ["Structure"]},
                {"id": "cassini_spacecraft", "name": "Cassini Spacecraft", "categories": ["Structure"]},
            ],
            [
                {
                    "id": "e_huygens_detach",
                    "type": "Process",
                    "relation": "detached_from",
                    "connects": ["huygens_probe", "cassini_spacecraft"],
                    "lf_operator": "Fin",
                    "notes": "Huygens Atmospheric Probe detached from the Cassini Spacecraft prior to landing.",
                },
                {
                    "id": "e_huygens_titan",
                    "type": "Evidence",
                    "relation": "landed_on",
                    "connects": ["huygens_probe", "titan_moon"],
                    "lf_operator": "Fact0",
                    "notes": "Huygens Atmospheric Probe completed its descent onto Titan in January 2005.",
                },
            ],
        ),
        (
            "Saturnian Magnetospheric Relay",
            "The Cassini Spacecraft transmitted orbital telemetry through its high-gain antenna manufactured by Alenia Spazio.",
            [
                {"id": "cassini_spacecraft", "name": "Cassini Spacecraft", "categories": ["Structure"]},
                {"id": "alenia_spazio", "name": "Alenia Spazio", "categories": ["Concept"]},
                {"id": "high_gain_antenna", "name": "High-Gain Antenna", "categories": ["Structure"]},
            ],
            [
                {
                    "id": "e_cassini_antenna",
                    "type": "Composition",
                    "relation": "used",
                    "connects": ["cassini_spacecraft", "high_gain_antenna"],
                    "lf_operator": "Instr",
                    "notes": "Cassini Spacecraft transmitted orbital telemetry through its high-gain antenna.",
                },
                {
                    "id": "e_antenna_maker",
                    "type": "CausalLink",
                    "relation": "manufactured_by",
                    "connects": ["high_gain_antenna", "alenia_spazio"],
                    "lf_operator": "CausFunc0",
                    "notes": "The high-gain antenna carried by the Cassini Spacecraft was manufactured by Alenia Spazio.",
                },
            ],
        ),
        # --- Implicit Bridge Pair 2: Architecture (bridge: flying_buttress_rib) ---
        (
            "Chartres Cathedral Nave",
            "Chartres Cathedral Nave achieved exceptional vertical window height by adopting the Flying Buttress Rib.",
            [
                {"id": "chartres_cathedral_nave", "name": "Chartres Cathedral Nave", "categories": ["Structure"]},
                {"id": "flying_buttress_rib", "name": "Flying Buttress Rib", "categories": ["Structure"]},
                {"id": "stained_glass_clerestory", "name": "Stained Glass Clerestory", "categories": ["Property"]},
            ],
            [
                {
                    "id": "e_chartres_buttress",
                    "type": "Composition",
                    "relation": "adopted",
                    "connects": ["chartres_cathedral_nave", "flying_buttress_rib"],
                    "lf_operator": "Instr",
                    "notes": "Chartres Cathedral Nave adopted the Flying Buttress Rib to support tall walls.",
                },
                {
                    "id": "e_chartres_window",
                    "type": "Supports",
                    "relation": "enabled",
                    "connects": ["flying_buttress_rib", "stained_glass_clerestory"],
                    "lf_operator": "Perm",
                    "notes": "The Flying Buttress Rib enabled tall stained glass clerestory windows in Chartres Cathedral Nave.",
                },
            ],
        ),
        (
            "High Gothic Masonry Mechanics",
            "The Flying Buttress Rib transfers lateral vault thrust outward into massive exterior Limestone Pier Counterweights.",
            [
                {"id": "flying_buttress_rib", "name": "Flying Buttress Rib", "categories": ["Structure"]},
                {"id": "lateral_vault_thrust", "name": "Lateral Vault Thrust", "categories": ["Process"]},
                {"id": "limestone_pier_counterweight", "name": "Limestone Pier Counterweights", "categories": ["Structure"]},
            ],
            [
                {
                    "id": "e_buttress_thrust",
                    "type": "CausalLink",
                    "relation": "transfers",
                    "connects": ["flying_buttress_rib", "lateral_vault_thrust"],
                    "lf_operator": "Oper1",
                    "notes": "The Flying Buttress Rib transfers lateral vault thrust away from interior columns.",
                },
                {
                    "id": "e_thrust_pier",
                    "type": "Supports",
                    "relation": "anchors_into",
                    "connects": ["lateral_vault_thrust", "limestone_pier_counterweight"],
                    "lf_operator": "Func0",
                    "notes": "Transferred thrust anchors safely into exterior Limestone Pier Counterweights.",
                },
            ],
        ),
        # --- Implicit Bridge Pair 3: Computer Science (bridge: paxos_quorum_lease) ---
        (
            "Chubby Lock Service",
            "Chubby Lock Service coordinates distributed metadata servers using the Paxos Quorum Lease protocol.",
            [
                {"id": "chubby_lock_service", "name": "Chubby Lock Service", "categories": ["Structure"]},
                {"id": "paxos_quorum_lease", "name": "Paxos Quorum Lease", "categories": ["Process"]},
                {"id": "metadata_servers", "name": "Distributed Metadata Servers", "categories": ["Structure"]},
            ],
            [
                {
                    "id": "e_chubby_paxos",
                    "type": "StudyRelation",
                    "relation": "coordinates_with",
                    "connects": ["chubby_lock_service", "paxos_quorum_lease"],
                    "lf_operator": "Instr",
                    "notes": "Chubby Lock Service relies on the Paxos Quorum Lease protocol for coordination.",
                },
                {
                    "id": "e_chubby_meta",
                    "type": "Process",
                    "relation": "replicates",
                    "connects": ["chubby_lock_service", "metadata_servers"],
                    "lf_operator": "Oper1",
                    "notes": "Chubby Lock Service keeps distributed metadata servers consistent during failures.",
                },
            ],
        ),
        (
            "Fault Tolerant Consensus Notes",
            "The Paxos Quorum Lease prevents stale leader writes by enforcing a Majority Epoch Fence across replicas.",
            [
                {"id": "paxos_quorum_lease", "name": "Paxos Quorum Lease", "categories": ["Process"]},
                {"id": "majority_epoch_fence", "name": "Majority Epoch Fence", "categories": ["Property"]},
                {"id": "stale_leader_writes", "name": "Stale Leader Writes", "categories": ["Process"]},
            ],
            [
                {
                    "id": "e_paxos_fence",
                    "type": "CausalLink",
                    "relation": "enforces",
                    "connects": ["paxos_quorum_lease", "majority_epoch_fence"],
                    "lf_operator": "CausFunc0",
                    "notes": "The Paxos Quorum Lease enforces a Majority Epoch Fence across participating replicas.",
                },
                {
                    "id": "e_fence_prevents",
                    "type": "CausalLink",
                    "relation": "prevents",
                    "connects": ["majority_epoch_fence", "stale_leader_writes"],
                    "lf_operator": "AntiFact0",
                    "notes": "The Majority Epoch Fence prevents stale leader writes after network partitions.",
                },
            ],
        ),
        # --- Implicit Bridge Pair 4: Geology (bridge: oceanic_basalt_slab) ---
        (
            "Mariana Trench Margin",
            "The Mariana Trench Margin forms where the dense Oceanic Basalt Slab bends downward beneath the Philippine Sea Plate.",
            [
                {"id": "mariana_trench_margin", "name": "Mariana Trench Margin", "categories": ["Structure"]},
                {"id": "oceanic_basalt_slab", "name": "Oceanic Basalt Slab", "categories": ["Structure"]},
                {"id": "philippine_sea_plate", "name": "Philippine Sea Plate", "categories": ["Structure"]},
            ],
            [
                {
                    "id": "e_mariana_slab",
                    "type": "Process",
                    "relation": "subducts",
                    "connects": ["mariana_trench_margin", "oceanic_basalt_slab"],
                    "lf_operator": "CausFunc0",
                    "notes": "Mariana Trench Margin forms as the dense Oceanic Basalt Slab bends downward.",
                },
                {
                    "id": "e_slab_plate",
                    "type": "StudyRelation",
                    "relation": "descends_beneath",
                    "connects": ["oceanic_basalt_slab", "philippine_sea_plate"],
                    "lf_operator": "Func0",
                    "notes": "The Oceanic Basalt Slab descends beneath the overriding Philippine Sea Plate.",
                },
            ],
        ),
        (
            "Subduction Hydration Physics",
            "When the Oceanic Basalt Slab heats at depth, dehydration reactions trigger Hydrous Mantle Melting.",
            [
                {"id": "oceanic_basalt_slab", "name": "Oceanic Basalt Slab", "categories": ["Structure"]},
                {"id": "dehydration_reaction", "name": "Dehydration Reactions", "categories": ["Process"]},
                {"id": "hydrous_mantle_melting", "name": "Hydrous Mantle Melting", "categories": ["Process"]},
            ],
            [
                {
                    "id": "e_slab_dehyd",
                    "type": "CausalLink",
                    "relation": "undergoes",
                    "connects": ["oceanic_basalt_slab", "dehydration_reaction"],
                    "lf_operator": "Oper2",
                    "notes": "The Oceanic Basalt Slab undergoes dehydration reactions as pressure and heat rise.",
                },
                {
                    "id": "e_dehyd_melt",
                    "type": "CausalLink",
                    "relation": "triggers",
                    "connects": ["dehydration_reaction", "hydrous_mantle_melting"],
                    "lf_operator": "CausFunc0",
                    "notes": "Dehydration reactions release water that triggers Hydrous Mantle Melting above the slab.",
                },
            ],
        ),
        # --- Explicit Comparison Pair 1: Music ---
        (
            "Baroque Fugue Structure",
            "Baroque Fugue Structure develops polyphonic contrapuntal themes and originated during the seventeenth century.",
            [
                {"id": "baroque_fugue_structure", "name": "Baroque Fugue Structure", "categories": ["Concept"]},
                {"id": "seventeenth_century", "name": "Seventeenth Century", "categories": ["Property"]},
                {"id": "contrapuntal_polyphony", "name": "Contrapuntal Polyphony", "categories": ["Property"]},
            ],
            [
                {
                    "id": "e_fugue_century",
                    "type": "Evidence",
                    "relation": "originated_in",
                    "connects": ["baroque_fugue_structure", "seventeenth_century"],
                    "lf_operator": "Incep",
                    "notes": "Baroque Fugue Structure originated during the seventeenth century.",
                },
                {
                    "id": "e_fugue_poly",
                    "type": "PropertyCoverage",
                    "relation": "develops",
                    "connects": ["baroque_fugue_structure", "contrapuntal_polyphony"],
                    "lf_operator": "Manif",
                    "notes": "Baroque Fugue Structure develops interlocking contrapuntal polyphony.",
                },
            ],
        ),
        (
            "Classical Sonata Allegro Form",
            "Classical Sonata Allegro Form contrasts exposition and recapitulation keys and matured during the eighteenth century.",
            [
                {"id": "classical_sonata_allegro", "name": "Classical Sonata Allegro Form", "categories": ["Concept"]},
                {"id": "eighteenth_century", "name": "Eighteenth Century", "categories": ["Property"]},
                {"id": "key_contrast", "name": "Exposition Recapitulation Contrast", "categories": ["Property"]},
            ],
            [
                {
                    "id": "e_sonata_century",
                    "type": "Evidence",
                    "relation": "matured_in",
                    "connects": ["classical_sonata_allegro", "eighteenth_century"],
                    "lf_operator": "Fact0",
                    "notes": "Classical Sonata Allegro Form matured during the eighteenth century.",
                },
                {
                    "id": "e_sonata_contrast",
                    "type": "PropertyCoverage",
                    "relation": "contrasts",
                    "connects": ["classical_sonata_allegro", "key_contrast"],
                    "lf_operator": "Manif",
                    "notes": "Classical Sonata Allegro Form organizes thematic exposition and recapitulation contrast.",
                },
            ],
        ),
        # --- Explicit Comparison Pair 2: History ---
        (
            "Printing Press Mainz",
            "Printing Press Mainz introduced movable metal type in Europe in 1440.",
            [
                {"id": "printing_press_mainz", "name": "Printing Press Mainz", "categories": ["Structure"]},
                {"id": "year_1440", "name": "1440", "categories": ["Property"]},
                {"id": "movable_metal_type", "name": "Movable Metal Type", "categories": ["Concept"]},
            ],
            [
                {
                    "id": "e_mainz_year",
                    "type": "Evidence",
                    "relation": "introduced_in",
                    "connects": ["printing_press_mainz", "year_1440"],
                    "lf_operator": "Incep",
                    "notes": "Printing Press Mainz introduced movable metal type printing in 1440.",
                },
                {
                    "id": "e_mainz_type",
                    "type": "Composition",
                    "relation": "used",
                    "connects": ["printing_press_mainz", "movable_metal_type"],
                    "lf_operator": "Instr",
                    "notes": "Printing Press Mainz used durable cast movable metal type.",
                },
            ],
        ),
        (
            "Telegraph Line Baltimore",
            "Telegraph Line Baltimore transmitted coded electrical messages over wire beginning in 1844.",
            [
                {"id": "telegraph_line_baltimore", "name": "Telegraph Line Baltimore", "categories": ["Structure"]},
                {"id": "year_1844", "name": "1844", "categories": ["Property"]},
                {"id": "electrical_messages", "name": "Coded Electrical Messages", "categories": ["Process"]},
            ],
            [
                {
                    "id": "e_telegraph_year",
                    "type": "Evidence",
                    "relation": "began_in",
                    "connects": ["telegraph_line_baltimore", "year_1844"],
                    "lf_operator": "Incep",
                    "notes": "Telegraph Line Baltimore began operational service in 1844.",
                },
                {
                    "id": "e_telegraph_msg",
                    "type": "Process",
                    "relation": "transmitted",
                    "connects": ["telegraph_line_baltimore", "electrical_messages"],
                    "lf_operator": "Oper1",
                    "notes": "Telegraph Line Baltimore transmitted coded electrical messages over copper wire.",
                },
            ],
        ),
        # --- Explicit Comparison Pair 3: Astronomy Observatories ---
        (
            "Keck Observatory Maunakea",
            "Keck Observatory Maunakea operates twin ten-meter optical mirrors on Hawaii Island.",
            [
                {"id": "keck_observatory", "name": "Keck Observatory Maunakea", "categories": ["Structure"]},
                {"id": "optical_mirrors", "name": "Optical Mirrors", "categories": ["Structure"]},
                {"id": "hawaii_island", "name": "Hawaii Island", "categories": ["Concept"]},
            ],
            [
                {
                    "id": "e_keck_loc",
                    "type": "Evidence",
                    "relation": "located_on",
                    "connects": ["keck_observatory", "hawaii_island"],
                    "lf_operator": "Func0",
                    "notes": "Keck Observatory Maunakea is located at high altitude on Hawaii Island.",
                },
                {
                    "id": "e_keck_spec",
                    "type": "Composition",
                    "relation": "operates",
                    "connects": ["keck_observatory", "optical_mirrors"],
                    "lf_operator": "Instr",
                    "notes": "Keck Observatory Maunakea operates twin segmented ten-meter optical mirrors.",
                },
            ],
        ),
        (
            "Arecibo Dish Observatory",
            "Arecibo Dish Observatory collected long-wavelength radio signals using a spherical dish in Puerto Rico.",
            [
                {"id": "arecibo_observatory", "name": "Arecibo Dish Observatory", "categories": ["Structure"]},
                {"id": "radio_signals", "name": "Radio Signals", "categories": ["Concept"]},
                {"id": "puerto_rico", "name": "Puerto Rico", "categories": ["Concept"]},
            ],
            [
                {
                    "id": "e_arecibo_loc",
                    "type": "Evidence",
                    "relation": "located_in",
                    "connects": ["arecibo_observatory", "puerto_rico"],
                    "lf_operator": "Func0",
                    "notes": "Arecibo Dish Observatory was constructed inside a karst sinkhole in Puerto Rico.",
                },
                {
                    "id": "e_arecibo_spec",
                    "type": "Process",
                    "relation": "collected",
                    "connects": ["arecibo_observatory", "radio_signals"],
                    "lf_operator": "Instr",
                    "notes": "Arecibo Dish Observatory collected faint radio signals across deep space.",
                },
            ],
        ),
        # --- Explicit Comparison Pair 4: Transport Engineering ---
        (
            "Shinkansen Tokaido Line",
            "Shinkansen Tokaido Line operates dedicated standard-gauge electric trains across Japan.",
            [
                {"id": "shinkansen_tokaido", "name": "Shinkansen Tokaido Line", "categories": ["Structure"]},
                {"id": "standard_gauge_rail", "name": "Standard Gauge Rail", "categories": ["Property"]},
                {"id": "japan_corridor", "name": "Japan", "categories": ["Concept"]},
            ],
            [
                {
                    "id": "e_shinkansen_gauge",
                    "type": "PropertyCoverage",
                    "relation": "uses",
                    "connects": ["shinkansen_tokaido", "standard_gauge_rail"],
                    "lf_operator": "Instr",
                    "notes": "Shinkansen Tokaido Line uses dedicated standard gauge electrified rail tracks.",
                },
                {
                    "id": "e_shinkansen_loc",
                    "type": "Evidence",
                    "relation": "serves",
                    "connects": ["shinkansen_tokaido", "japan_corridor"],
                    "lf_operator": "Oper1",
                    "notes": "Shinkansen Tokaido Line serves the Tokyo to Osaka corridor in Japan.",
                },
            ],
        ),
        (
            "TGV Sud Est Line",
            "TGV Sud Est Line operates dedicated standard-gauge high-speed electric trains in France.",
            [
                {"id": "tgv_sud_est", "name": "TGV Sud Est Line", "categories": ["Structure"]},
                {"id": "standard_gauge_rail", "name": "Standard Gauge Rail", "categories": ["Property"]},
                {"id": "france_corridor", "name": "France", "categories": ["Concept"]},
            ],
            [
                {
                    "id": "e_tgv_gauge",
                    "type": "PropertyCoverage",
                    "relation": "uses",
                    "connects": ["tgv_sud_est", "standard_gauge_rail"],
                    "lf_operator": "Instr",
                    "notes": "TGV Sud Est Line uses dedicated standard gauge electrified rail tracks.",
                },
                {
                    "id": "e_tgv_loc",
                    "type": "Evidence",
                    "relation": "serves",
                    "connects": ["tgv_sud_est", "france_corridor"],
                    "lf_operator": "Oper1",
                    "notes": "TGV Sud Est Line serves the Paris to Lyon corridor in France.",
                },
            ],
        ),
    ]

    doc_texts: Dict[str, str] = {}
    mock_payload_by_text: Dict[str, Dict[str, Any]] = {}
    title_to_doc_id: Dict[str, str] = {}

    for title, text, nodes, edges in articles:
        did = slugify_doc_id(title)
        full_text = f"{title}. {text}"
        doc_texts[did] = full_text
        title_to_doc_id[title] = did
        node_ids = [n["id"] for n in nodes]
        triadic_edge = {
            "id": f"e_{did}_triad",
            "type": "StudyRelation",
            "relation": "summarizes",
            "connects": node_ids,
            "lf_operator": "Fact0",
            "notes": full_text,
        }
        mock_payload_by_text[full_text] = {"nodes": nodes, "hyperedges": list(edges) + [triadic_edge]}

    items: List[MultiHopQAItem] = [
        MultiHopQAItem(
            query_id="SYN_IMP_01",
            dataset="synthetic",
            question="Which company manufactured the antenna on the spacecraft that released the Huygens Atmospheric Probe?",
            gold_answer="Alenia Spazio",
            question_type="bridge",
            hop_visibility="Implicit_Bridge_2Hop",
            gold_supporting_doc_ids=[
                title_to_doc_id["Huygens Atmospheric Probe"],
                title_to_doc_id["Saturnian Magnetospheric Relay"],
            ],
            gold_supporting_titles=["Huygens Atmospheric Probe", "Saturnian Magnetospheric Relay"],
        ),
        MultiHopQAItem(
            query_id="SYN_IMP_02",
            dataset="synthetic",
            question="Into what exterior masonry component does the structural rib adopted by Chartres Cathedral Nave transfer lateral thrust?",
            gold_answer="Limestone Pier Counterweights",
            question_type="bridge",
            hop_visibility="Implicit_Bridge_2Hop",
            gold_supporting_doc_ids=[
                title_to_doc_id["Chartres Cathedral Nave"],
                title_to_doc_id["High Gothic Masonry Mechanics"],
            ],
            gold_supporting_titles=["Chartres Cathedral Nave", "High Gothic Masonry Mechanics"],
        ),
        MultiHopQAItem(
            query_id="SYN_IMP_03",
            dataset="synthetic",
            question="What fencing mechanism in the lease protocol used by Chubby Lock Service prevents stale leader writes?",
            gold_answer="Majority Epoch Fence",
            question_type="bridge",
            hop_visibility="Implicit_Bridge_2Hop",
            gold_supporting_doc_ids=[
                title_to_doc_id["Chubby Lock Service"],
                title_to_doc_id["Fault Tolerant Consensus Notes"],
            ],
            gold_supporting_titles=["Chubby Lock Service", "Fault Tolerant Consensus Notes"],
        ),
        MultiHopQAItem(
            query_id="SYN_IMP_04",
            dataset="synthetic",
            question="What melting phenomenon is triggered when the dense slab descending at the Mariana Trench Margin dehydrates?",
            gold_answer="Hydrous Mantle Melting",
            question_type="bridge",
            hop_visibility="Implicit_Bridge_2Hop",
            gold_supporting_doc_ids=[
                title_to_doc_id["Mariana Trench Margin"],
                title_to_doc_id["Subduction Hydration Physics"],
            ],
            gold_supporting_titles=["Mariana Trench Margin", "Subduction Hydration Physics"],
        ),
        MultiHopQAItem(
            query_id="SYN_EXP_01",
            dataset="synthetic",
            question="Did Baroque Fugue Structure originate earlier than Classical Sonata Allegro Form?",
            gold_answer="yes",
            question_type="comparison",
            hop_visibility="Explicit_2Hop",
            gold_supporting_doc_ids=[
                title_to_doc_id["Baroque Fugue Structure"],
                title_to_doc_id["Classical Sonata Allegro Form"],
            ],
            gold_supporting_titles=["Baroque Fugue Structure", "Classical Sonata Allegro Form"],
        ),
        MultiHopQAItem(
            query_id="SYN_EXP_02",
            dataset="synthetic",
            question="Was Printing Press Mainz introduced before Telegraph Line Baltimore?",
            gold_answer="yes",
            question_type="comparison",
            hop_visibility="Explicit_2Hop",
            gold_supporting_doc_ids=[
                title_to_doc_id["Printing Press Mainz"],
                title_to_doc_id["Telegraph Line Baltimore"],
            ],
            gold_supporting_titles=["Printing Press Mainz", "Telegraph Line Baltimore"],
        ),
        MultiHopQAItem(
            query_id="SYN_EXP_03",
            dataset="synthetic",
            question="Are both Keck Observatory Maunakea and Arecibo Dish Observatory located in Puerto Rico?",
            gold_answer="no",
            question_type="comparison",
            hop_visibility="Explicit_2Hop",
            gold_supporting_doc_ids=[
                title_to_doc_id["Keck Observatory Maunakea"],
                title_to_doc_id["Arecibo Dish Observatory"],
            ],
            gold_supporting_titles=["Keck Observatory Maunakea", "Arecibo Dish Observatory"],
        ),
        MultiHopQAItem(
            query_id="SYN_EXP_04",
            dataset="synthetic",
            question="Do both Shinkansen Tokaido Line and TGV Sud Est Line use standard gauge rail?",
            gold_answer="yes",
            question_type="comparison",
            hop_visibility="Explicit_2Hop",
            gold_supporting_doc_ids=[
                title_to_doc_id["Shinkansen Tokaido Line"],
                title_to_doc_id["TGV Sud Est Line"],
            ],
            gold_supporting_titles=["Shinkansen Tokaido Line", "TGV Sud Est Line"],
        ),
    ]
    items.extend(build_oos_items(n_oos=4, doc_texts=doc_texts))
    return doc_texts, items, mock_payload_by_text


def _make_offline_qa_fn(items: List[MultiHopQAItem]):
    gold_by_q = {it.question: it for it in items}

    def _qa(question: str, evidence: str, method: str) -> str:
        it = gold_by_q.get(question)
        if it is None:
            return "FINAL_ANSWER: INSUFFICIENT_EVIDENCE"
        if it.scope == "OUT_OF_SCOPE":
            # Un-gated retrievers pass unrelated documents; simulate a forced small-SLM guess
            return "FINAL_ANSWER: unsupported claim from retrieved context" if (evidence or "").strip() else "FINAL_ANSWER: INSUFFICIENT_EVIDENCE"
        ev_low = (evidence or "").lower()
        if it.question_type == "comparison":
            # Requires evidence from both compared entities to answer accurately
            if all(t.lower().split()[0] in ev_low for t in it.gold_supporting_titles):
                return f"FINAL_ANSWER: {it.gold_answer}"
            return "FINAL_ANSWER: INSUFFICIENT_EVIDENCE"
        if it.gold_answer.lower() in ev_low:
            return f"FINAL_ANSWER: {it.gold_answer}"
        return "FINAL_ANSWER: INSUFFICIENT_EVIDENCE"

    return _qa


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Auto-Hyperontology v0.6.3 General-Domain Multi-Hop Validation Runner"
    )
    parser.add_argument("--dataset", choices=["hotpotqa", "2wikimultihopqa", "synthetic"], default="hotpotqa")
    parser.add_argument("--dataset-path", default=None, help="Optional local JSON/JSONL dataset snapshot")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--n-questions", type=int, default=50)
    parser.add_argument("--n-oos", type=int, default=20)
    parser.add_argument("--max-distractors-per-q", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "https://api.intuytia.com"))
    parser.add_argument("--compiler-model", default=DEFAULT_COMPILER_MODEL)
    parser.add_argument("--no-json-format", action="store_true")
    parser.add_argument("--decision-model", default=DEFAULT_DECISION_MODEL)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--embed-backend", choices=["auto", "ollama", "offline"], default="auto")
    parser.add_argument(
        "--student-models",
        default="4B=qwen3:4b-instruct-2507-q4_K_M,8B=qwen3:8b",
        help="Comma-separated TIER=MODEL list (ROCm MI210 compatible tags only)",
    )
    parser.add_argument("--navigator", choices=["systemone", "topsis"], default="systemone")
    parser.add_argument("--tau-bm25", type=float, default=10.0)
    parser.add_argument("--out-dir", default="outputs/general_domain_v063")
    parser.add_argument("--offline-dry-run", action="store_true", help="Run offline synthetic dry-run with zero HTTP calls")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.offline_dry_run:
        import json

        doc_texts, items, mock_payloads = build_offline_synthetic_suite()
        mock_client = OllamaClient(
            base_url="http://127.0.0.1:9",
            model=validate_rocm_model_tag(args.compiler_model),
            timeout=(5, 5),
        )

        def _fake_generate(prompt, system_prompt=None, **kwargs):
            for text, payload in mock_payloads.items():
                if text in prompt:
                    return json.dumps(payload)
            raise RuntimeError("No synthetic fixture matched prompt")

        with patch.object(mock_client, "generate", side_effect=_fake_generate):
            hyper, audit = compile_general_domain_hyperontology(
                doc_texts=doc_texts,
                client=mock_client,
                out_dir=out_dir,
                checkpoint_every=4,
                retry_deficient=False,
                strict_audit=True,
            )

        nav = build_navigator(navigator_kind="topsis")
        report = run_general_domain_benchmark(
            hyper=hyper,
            doc_texts=doc_texts,
            items=items,
            student_specs=[("OfflineSim", None)],
            navigator=nav,
            out_dir=out_dir,
            tau_bm25=args.tau_bm25,
            scale_tau_for_small_corpus=True,
            checkpoint_every=8,
            qa_fn=_make_offline_qa_fn(items),
            resume=False,
            embed_model=args.embed_model,
            embed_backend="offline",
        )
        print(f"[OFFLINE DRY-RUN] Audit passed={audit['passed']} | nodes={audit['n_nodes']} | edges={audit['n_edges']} | non_primes={audit['non_prime_node_count']}")
        print(f"[OFFLINE DRY-RUN] eff_tau_bm25={report['eff_tau_bm25']} | dense_backend={report['dense_backend']} | SoftCard={report['swf1_info']['soft_card']:.2f}/{len(items)}")
        print()
        print(report["markdown_table"])
        print()
        print("Paired Statistical Significance (vs. HyperOnto_2Hop_Bridge_ProvHybrid):")
        print(report["significance_markdown_table"])
        print()
        print(f"Artifacts saved to: {out_dir}")
        return 0

    # Live ROCm MI210 run
    compiler_model = validate_rocm_model_tag(args.compiler_model)
    decision_model = validate_rocm_model_tag(args.decision_model)
    embed_model = validate_rocm_model_tag(args.embed_model)
    student_specs = _parse_student_specs(args.student_models, base_url=args.ollama_url)

    if args.dataset == "synthetic":
        doc_texts, items, _ = build_offline_synthetic_suite()
    else:
        doc_texts, items = load_hf_multihop_dataset(
            dataset_name=args.dataset,
            split=args.split,
            n_questions=args.n_questions,
            n_oos=args.n_oos,
            max_distractors_per_q=args.max_distractors_per_q,
            seed=args.seed,
            dataset_path=args.dataset_path,
        )

    compiler_client = OllamaClient(
        base_url=args.ollama_url,
        model=compiler_model,
        temperature=0.1,
        timeout=(20, 90),
        json_format=not args.no_json_format,
    )
    hyper, audit = compile_general_domain_hyperontology(
        doc_texts=doc_texts,
        client=compiler_client,
        out_dir=out_dir,
        checkpoint_every=5,
        retry_deficient=True,
        strict_audit=False,
    )
    print(f"[AUDIT] passed={audit['passed']} | nodes={audit['n_nodes']} | edges={audit['n_edges']} | failures={len(audit['failures'])}")

    nav = build_navigator(
        navigator_kind=args.navigator,
        base_url=args.ollama_url,
        decision_model=decision_model,
    )
    report = run_general_domain_benchmark(
        hyper=hyper,
        doc_texts=doc_texts,
        items=items,
        student_specs=student_specs,
        navigator=nav,
        out_dir=out_dir,
        tau_bm25=args.tau_bm25,
        scale_tau_for_small_corpus=True,
        checkpoint_every=10,
        resume=True,
        embed_model=embed_model,
        embed_backend=args.embed_backend,
    )
    print(f"[DENSE BACKEND] {report['dense_backend']}")
    print(report["markdown_table"])
    print("\nPaired Statistical Significance (vs. HyperOnto_2Hop_Bridge_ProvHybrid):")
    print(report["significance_markdown_table"])
    print(f"\nArtifacts saved to: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
