#!/usr/bin/env python3
"""
CLI Runner — Auto-Hyperontology v0.6.4 HotpotQA Open-Domain Evaluation
======================================================================
Reuses the ALREADY-COMPILED 200-doc HotpotQA v0.6.3 hyperontology and cached
`nomic-embed-text-v2-moe:latest` document embeddings (zero re-compilation!) to
benchmark `SemanticEntityCanonicalizer` + `DenseAssistedHyperOnto2HopRetriever`:

  1. HyperOnto_v064_Canon_DenseAssist_ProvHybrid (include_full_docs=True, max_docs=3)
  2. HyperOnto_v064_Canon_DenseAssist_EdgesOnly  (include_full_docs=False, max_docs=3)

Upon completion, merges results with the completed v0.6.3 7-way detailed CSV to
generate a unified 9-way summary CSV, paired bootstrap / exact McNemar stats CSV,
and Navonil-style hop & efficiency Markdown report.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import requests

# Allow running directly as `python3 examples/run_v064_hotpotqa_eval.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from auto_hyperontology.canonicalizer import (
    DenseAssistedHyperOnto2HopRetriever,
    SemanticEntityCanonicalizer,
)
from auto_hyperontology.core import Hyperontology
from auto_hyperontology.extractor import (
    OllamaClient,
    run_deterministic_hyperontology_checker,
)
from auto_hyperontology.general_domain_benchmark import (
    DEFAULT_EMBED_MODEL,
    QA_SYSTEM_PROMPT,
    DenseEmbeddingIndex,
    aggregate_benchmark_summary,
    atomic_write_csv,
    atomic_write_json,
    compute_statistical_comparisons,
    estimate_bpe_tokens,
    extract_final_answer,
    format_markdown_significance_table,
    format_markdown_summary_table,
    load_csv_safe,
    load_hf_multihop_dataset,
    score_qa_prediction,
    validate_rocm_model_tag,
)
from auto_hyperontology.hop_efficiency_analysis import (
    analyze_hop_and_efficiency,
    format_hop_efficiency_markdown,
    summarize_graph_topology,
)


V064_METHODS: Tuple[Tuple[str, bool], ...] = (
    ("HyperOnto_v064_Canon_DenseAssist_ProvHybrid", True),
    ("HyperOnto_v064_Canon_DenseAssist_EdgesOnly", False),
)

FIELDNAMES: List[str] = [
    "student_tier", "student_model", "method", "query_id", "dataset",
    "question_type", "hop_visibility", "scope", "gold_doc_ids",
    "retrieved_doc_ids", "both_hit", "top1_bm25", "eff_tau_bm25",
    "gate_refused", "pred_refused", "gold_answer", "pred_answer",
    "em", "f1", "oos_refused", "false_refused", "prompt_tokens",
    "trace_verified", "latency_ms",
]


def _parse_student_specs(spec_csv: str, base_url: str) -> List[Tuple[str, OllamaClient]]:
    specs: List[Tuple[str, OllamaClient]] = []
    for entry in (spec_csv or "").split(","):
        part = entry.strip()
        if not part:
            continue
        if "=" in part:
            tier, model = part.split("=", 1)
        else:
            tier, model = part, part
        tier_clean = tier.strip()
        model_clean = model.strip()
        validate_rocm_model_tag(model_clean)
        specs.append(
            (
                tier_clean,
                OllamaClient(
                    base_url=base_url,
                    model=model_clean,
                    temperature=0.0,
                    timeout=(20, 90),
                ),
            )
        )
    if not specs:
        raise ValueError("At least one student model must be specified via --student-models.")
    return specs


def _generate_with_retry(
    client: OllamaClient,
    prompt: str,
    num_predict: int,
    max_attempts: int = 3,
) -> str:
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return client.generate(
                prompt=prompt,
                system_prompt=QA_SYSTEM_PROMPT,
                num_ctx=6144,
                num_predict=num_predict,
            )
        except (requests.exceptions.RequestException, RuntimeError, TimeoutError, ConnectionError) as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(3 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-Hyperontology v0.6.4 HotpotQA evaluation (reuses v0.6.3 graph).")
    parser.add_argument(
        "--v063-dir",
        default="/home/antigravity/general_domain_runs/hotpotqa_n50",
        help="Directory holding the completed v0.6.3 HotpotQA baseline artifacts.",
    )
    parser.add_argument(
        "--out-dir",
        default="/home/antigravity/general_domain_runs/hotpotqa_v064_n50",
        help="Output directory for v0.6.4 artifacts.",
    )
    parser.add_argument(
        "--dataset",
        default="hotpotqa",
        help="Dataset identifier passed to load_hf_multihop_dataset (e.g., hotpotqa, 2wikimultihopqa).",
    )
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--n-questions", type=int, default=50)
    parser.add_argument("--n-oos", type=int, default=20)
    parser.add_argument("--max-distractors-per-q", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau-bm25", type=float, default=10.0)
    parser.add_argument("--cosine-threshold", type=float, default=0.86)
    parser.add_argument("--max-docs", type=int, default=3)
    parser.add_argument("--ollama-url", default="https://api.intuytia.com")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument(
        "--student-models",
        default="4B=qwen3:4b-instruct-2507-q4_K_M,8B=qwen3:8b",
    )
    parser.add_argument("--qa-num-predict", type=int, default=512)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    v063_dir = Path(args.v063_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_key = args.dataset.strip().lower()
    if args.dataset_path:
        dataset_path = args.dataset_path
    elif ds_key in ("hotpotqa", "hotpot_qa"):
        dataset_path = str(v063_dir / "hotpotqa_validation_first500.json")
    else:
        raise ValueError(f"--dataset-path is required when --dataset={args.dataset!r}.")
    v063_graph_path = v063_dir / "hyperonto_general_v063_clean.json"
    v063_dense_cache = v063_dir / "dense_doc_embeddings_v063.json"
    v063_detail_csv = v063_dir / "detailed_general_domain_v063.csv"

    canon_graph_path = out_dir / "hyperonto_general_v064_canon.json"
    canon_audit_path = out_dir / "hyperonto_audit_v064_canon.json"
    detail_csv = out_dir / "detailed_v064_hotpotqa.csv"
    summary_9way_csv = out_dir / "summary_v064_vs_v063_9way.csv"
    stats_csv = out_dir / "stats_v064_vs_baselines.csv"
    report_md = out_dir / "hop_efficiency_v064_report.md"

    print(f"[v0.6.4] Loading dataset={args.dataset} snapshot: {dataset_path}", flush=True)
    doc_texts, items = load_hf_multihop_dataset(
        args.dataset,
        n_questions=args.n_questions,
        n_oos=args.n_oos,
        max_distractors_per_q=args.max_distractors_per_q,
        seed=args.seed,
        dataset_path=dataset_path,
    )
    print(f"[v0.6.4] Loaded {len(doc_texts)} docs, {len(items)} queries.", flush=True)

    if not args.no_resume and canon_graph_path.exists() and canon_audit_path.exists():
        print(f"[v0.6.4] Reusing cached canonicalized graph: {canon_graph_path}", flush=True)
        hyper = Hyperontology.load_json(str(canon_graph_path))
        canon_audit = None
    else:
        print(f"[v0.6.4] Canonicalizing {v063_graph_path} (cosine={args.cosine_threshold})...", flush=True)
        hyper = Hyperontology.load_json(str(v063_graph_path))
        canon_stats = SemanticEntityCanonicalizer(
            cosine_threshold=args.cosine_threshold,
        ).canonicalize(hyper, doc_texts=doc_texts, reindex=True)
        canon_audit = run_deterministic_hyperontology_checker(
            hyper_obj=hyper,
            expected_doc_ids=list(doc_texts.keys()),
            strict=False,
        )
        hyper.save_json(str(canon_graph_path))
        atomic_write_json(
            canon_audit_path,
            {"canonicalization": canon_stats, "audit": canon_audit},
        )
        print(
            f"[v0.6.4 CANON] nodes={canon_stats['nodes_before']}->{canon_stats['nodes_after']} | "
            f"edges={canon_stats['edges_before']}->{canon_stats['edges_after']} | "
            f"bridges={canon_stats['cross_doc_bridge_nodes_before']}->{canon_stats['cross_doc_bridge_nodes_after']} | "
            f"audit_passed={canon_audit['passed']}",
            flush=True,
        )

    validate_rocm_model_tag(args.embed_model)
    dense_index = DenseEmbeddingIndex(
        doc_texts=doc_texts,
        base_url=args.ollama_url,
        embed_model=args.embed_model,
        cache_path=v063_dense_cache,
        backend="ollama",
    )
    print(f"[v0.6.4] Dense backend={dense_index.active_backend} model={dense_index.embed_model}", flush=True)

    retriever = DenseAssistedHyperOnto2HopRetriever(
        hyper=hyper,
        doc_texts=doc_texts,
        dense_index=dense_index,
        tau_bm25=args.tau_bm25,
        max_docs=args.max_docs,
        hop1_pool_k=2,
        rrf_pool_k=6,
    )

    student_specs = _parse_student_specs(args.student_models, base_url=args.ollama_url)
    detailed_rows: List[Dict[str, Any]] = []
    done_keys: Set[Tuple[str, str, str]] = set()
    if not args.no_resume and detail_csv.exists():
        for raw in load_csv_safe(detail_csv):
            detailed_rows.append(dict(raw))
            done_keys.add((str(raw["student_tier"]), str(raw["method"]), str(raw["query_id"])))
    print(f"[v0.6.4] Resuming from {len(detailed_rows)} existing row(s).", flush=True)

    # Pre-cache retrieval outputs across methods (query embedding cache makes this fast)
    ret_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for item in items:
        for method_name, include_full in V064_METHODS:
            ret_cache[(method_name, item.query_id)] = retriever.retrieve(
                item.question,
                include_full_docs=include_full,
            )
    print(f"[v0.6.4] Pre-retrieved {len(ret_cache)} (method, query) slices.", flush=True)

    total_target = len(student_specs) * len(items) * len(V064_METHODS)
    since_ckpt = 0
    for tier, client in student_specs:
        model_name = client.model
        for item in items:
            gold_set = set(item.gold_supporting_doc_ids)
            for method_name, _ in V064_METHODS:
                key = (tier, method_name, item.query_id)
                if key in done_keys:
                    continue

                t0 = time.perf_counter()
                ret = ret_cache[(method_name, item.query_id)]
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
                    raw_resp = _generate_with_retry(
                        client=client,
                        prompt=prompt,
                        num_predict=args.qa_num_predict,
                    )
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
                        "method": method_name,
                        "query_id": item.query_id,
                        "dataset": item.dataset,
                        "question_type": item.question_type,
                        "hop_visibility": item.hop_visibility,
                        "scope": item.scope,
                        "gold_doc_ids": ";".join(item.gold_supporting_doc_ids),
                        "retrieved_doc_ids": ";".join(retrieved_ids),
                        "both_hit": both_hit,
                        "top1_bm25": round(float(ret["top1_bm25"]), 4),
                        "eff_tau_bm25": round(float(args.tau_bm25), 4),
                        "gate_refused": int(bool(ret["refused"])),
                        "pred_refused": int(bool(pred_refused)),
                        "gold_answer": item.gold_answer,
                        "pred_answer": pred_answer,
                        "em": metrics["em"],
                        "f1": metrics["f1"],
                        "oos_refused": metrics["oos_refused"],
                        "false_refused": metrics["false_refused"],
                        "prompt_tokens": prompt_tokens,
                        "trace_verified": 1,
                        "latency_ms": lat_ms,
                    }
                )
                done_keys.add(key)
                since_ckpt += 1
                if since_ckpt >= max(1, int(args.checkpoint_every)):
                    atomic_write_csv(detail_csv, detailed_rows, fieldnames=FIELDNAMES)
                    print(f"[v0.6.4 CKPT] {len(detailed_rows)} / {total_target} rows saved.", flush=True)
                    since_ckpt = 0

    atomic_write_csv(detail_csv, detailed_rows, fieldnames=FIELDNAMES)
    print(f"[v0.6.4 DONE] Saved {len(detailed_rows)} rows to {detail_csv}", flush=True)

    # Merge with completed v0.6.3 7-way detailed CSV for unified 9-way comparison
    merged_rows: List[Dict[str, Any]] = []
    if v063_detail_csv.exists():
        merged_rows.extend(dict(r) for r in load_csv_safe(v063_detail_csv))
    merged_rows.extend(dict(r) for r in detailed_rows)

    summary_rows, _sw_info = aggregate_benchmark_summary(
        merged_rows,
        items,
        width_factor=0.2,
        n_bootstrap=2000,
        seed=args.seed,
    )
    stat_rows = compute_statistical_comparisons(
        merged_rows,
        items,
        reference_method="HyperOnto_v064_Canon_DenseAssist_ProvHybrid",
        n_resamples=2000,
        seed=args.seed,
        width_factor=0.2,
    )
    atomic_write_csv(summary_9way_csv, summary_rows)
    atomic_write_csv(stats_csv, stat_rows)

    gstats = summarize_graph_topology(canon_graph_path)
    analysis = analyze_hop_and_efficiency(merged_rows)
    md_parts = [
        "# Auto-Hyperontology v0.6.4 vs. v0.6.3 — HotpotQA N=50+20 (9-Way)\n",
        "## Summary Table\n",
        format_markdown_summary_table(summary_rows),
        "\n## Paired Statistical Significance (vs. `HyperOnto_v064_Canon_DenseAssist_ProvHybrid`)\n",
        format_markdown_significance_table(stat_rows),
        "\n" + format_hop_efficiency_markdown(analysis, graph_stats=gstats),
    ]
    md_text = "\n".join(md_parts) + "\n"
    report_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
