"""
Auto-Hyperontology v0.6.4 — Hop & Efficiency Analysis Suite (JAIR)
==================================================================
Post-hoc analyzer generating publication-ready tables directly from
benchmark `detailed_*.csv` logs and optional compiled hyperontology JSON:

  1. Hop & Question-Type Breakdown:
       Explicit_2Hop vs. Implicit_Bridge_2Hop, bridge vs. comparison,
       Both-Hit %, EM %, F1 %, mean prompt tokens.
  2. Efficiency & Pareto Metrics:
       `mean_prompt_tokens`, `sw_f1_per_1k_tokens`, `oos_token_savings_pct`,
       `mean_latency_ms`, `median_latency_ms`.
  3. Markdown Report Formatter for direct manuscript inclusion.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _mean(vals: Sequence[float]) -> float:
    return (sum(vals) / float(len(vals))) if vals else 0.0


def _median(vals: Sequence[float]) -> float:
    return float(statistics.median(vals)) if vals else 0.0


def summarize_graph_topology(hyper_json_path: Union[str, Path]) -> Dict[str, Any]:
    """Compute cross-document bridge density metrics from a saved Hyperontology JSON."""
    data = json.loads(Path(hyper_json_path).read_text(encoding="utf-8"))
    nodes_raw = data.get("nodes", {})
    edges_raw = data.get("edges", {})
    nodes = list(nodes_raw.values()) if isinstance(nodes_raw, dict) else list(nodes_raw)
    edges = list(edges_raw.values()) if isinstance(edges_raw, dict) else list(edges_raw)
    n_nodes = len(nodes)
    n_edges = len(edges)
    cross_doc_nodes = sum(1 for n in nodes if len(set(n.get("domains") or [])) >= 2)
    arities = [len(e.get("nodes") or e.get("connects") or []) for e in edges]
    return {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "cross_doc_bridge_nodes": cross_doc_nodes,
        "cross_doc_bridge_pct": round(100.0 * cross_doc_nodes / n_nodes, 2) if n_nodes else 0.0,
        "mean_arity": round(_mean([float(a) for a in arities]), 2) if arities else 0.0,
        "nary_gt2_pct": round(100.0 * sum(1 for a in arities if a > 2) / n_edges, 2) if n_edges else 0.0,
    }


def analyze_hop_and_efficiency(
    detailed_rows: Sequence[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Compute hop-stratified accuracy/recall and token/latency efficiency metrics
    from `detailed_general_domain_*.csv` rows.
    """
    by_tm: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in detailed_rows:
        key = (str(r.get("student_tier", "")), str(r.get("method", "")))
        by_tm.setdefault(key, []).append(r)

    hop_rows: List[Dict[str, Any]] = []
    qtype_rows: List[Dict[str, Any]] = []
    efficiency_rows: List[Dict[str, Any]] = []

    for (tier, method), grp in sorted(by_tm.items()):
        in_grp = [r for r in grp if str(r.get("scope", "")) == "IN_SCOPE"]
        oos_grp = [r for r in grp if str(r.get("scope", "")) == "OUT_OF_SCOPE"]

        # 1. Hop visibility breakdown (in-scope)
        for vis in sorted({str(r.get("hop_visibility", "Unknown")) for r in in_grp}):
            sub = [r for r in in_grp if str(r.get("hop_visibility", "Unknown")) == vis]
            hop_rows.append(
                {
                    "student_tier": tier,
                    "method": method,
                    "hop_visibility": vis,
                    "n": len(sub),
                    "both_hit_pct": round(100.0 * _mean([_to_float(r.get("both_hit")) for r in sub]), 1),
                    "em_pct": round(100.0 * _mean([_to_float(r.get("em")) for r in sub]), 1),
                    "f1_pct": round(100.0 * _mean([_to_float(r.get("f1")) for r in sub]), 1),
                    "mean_prompt_tokens": round(_mean([_to_float(r.get("prompt_tokens")) for r in sub]), 1),
                }
            )

        # 2. Question type breakdown (bridge / comparison / etc.)
        for qt in sorted({str(r.get("question_type", "unknown")) for r in in_grp}):
            sub = [r for r in in_grp if str(r.get("question_type", "unknown")) == qt]
            qtype_rows.append(
                {
                    "student_tier": tier,
                    "method": method,
                    "question_type": qt,
                    "n": len(sub),
                    "both_hit_pct": round(100.0 * _mean([_to_float(r.get("both_hit")) for r in sub]), 1),
                    "em_pct": round(100.0 * _mean([_to_float(r.get("em")) for r in sub]), 1),
                    "f1_pct": round(100.0 * _mean([_to_float(r.get("f1")) for r in sub]), 1),
                    "mean_prompt_tokens": round(_mean([_to_float(r.get("prompt_tokens")) for r in sub]), 1),
                }
            )

        # 3. Efficiency & Pareto metrics
        all_tok = [_to_float(r.get("prompt_tokens")) for r in grp]
        in_tok = [_to_float(r.get("prompt_tokens")) for r in in_grp]
        oos_tok = [_to_float(r.get("prompt_tokens")) for r in oos_grp]
        lats = [_to_float(r.get("latency_ms")) for r in grp]
        mean_all_tok = _mean(all_tok)
        mean_in_tok = _mean(in_tok)
        mean_oos_tok = _mean(oos_tok)
        all_f1_pct = 100.0 * _mean([_to_float(r.get("f1")) for r in grp])
        in_f1_pct = 100.0 * _mean([_to_float(r.get("f1")) for r in in_grp])
        f1_per_1k = (all_f1_pct / (mean_all_tok / 1000.0)) if mean_all_tok > 0.0 else 0.0
        oos_savings = (
            max(0.0, 100.0 * (1.0 - (mean_oos_tok / mean_in_tok)))
            if (oos_grp and mean_in_tok > 0.0)
            else 0.0
        )

        efficiency_rows.append(
            {
                "student_tier": tier,
                "method": method,
                "n_all": len(grp),
                "n_in": len(in_grp),
                "n_oos": len(oos_grp),
                "in_f1_pct": round(in_f1_pct, 1),
                "all_f1_pct": round(all_f1_pct, 1),
                "oos_refusal_pct": round(100.0 * _mean([_to_float(r.get("oos_refused")) for r in oos_grp]), 1),
                "mean_prompt_tokens": round(mean_all_tok, 1),
                "in_mean_tokens": round(mean_in_tok, 1),
                "oos_mean_tokens": round(mean_oos_tok, 1),
                "oos_token_savings_pct": round(oos_savings, 1),
                "f1_per_1k_tokens": round(f1_per_1k, 1),
                "mean_latency_ms": round(_mean(lats), 1),
                "median_latency_ms": round(_median(lats), 1),
            }
        )

    efficiency_rows.sort(key=lambda r: (r["student_tier"], -r["f1_per_1k_tokens"], r["method"]))
    return {
        "hop_breakdown": hop_rows,
        "question_type_breakdown": qtype_rows,
        "efficiency": efficiency_rows,
    }


def load_detailed_csv(path: Union[str, Path]) -> List[Dict[str, Any]]:
    with Path(path).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def format_hop_efficiency_markdown(
    analysis: Dict[str, List[Dict[str, Any]]],
    graph_stats: Optional[Dict[str, Any]] = None,
) -> str:
    """Format hop & efficiency analysis tables as publication-ready Markdown."""
    parts: List[str] = []
    if graph_stats:
        parts.append(
            "### Graph Topology Summary\n"
            f"- Nodes: `{graph_stats['n_nodes']}` | Edges: `{graph_stats['n_edges']}` | "
            f"Cross-doc bridge nodes: `{graph_stats['cross_doc_bridge_nodes']}` "
            f"({graph_stats['cross_doc_bridge_pct']:.2f}%) | "
            f"Mean arity: `{graph_stats['mean_arity']:.2f}` | "
            f"n-ary (k>2): `{graph_stats['nary_gt2_pct']:.2f}%`"
        )

    parts.append("### Efficiency & Pareto Frontier")
    parts.append(
        "| Tier | Method | In F1 % | All F1 % | OOS Ref % | Mean Tok | OOS Savings % | F1 / 1k Tok | Mean ms | Med ms |"
    )
    parts.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in analysis.get("efficiency", []):
        parts.append(
            f"| {r['student_tier']} | `{r['method']}` | {r['in_f1_pct']:.1f} | {r['all_f1_pct']:.1f} | "
            f"{r['oos_refusal_pct']:.1f} | {r['mean_prompt_tokens']:.1f} | {r['oos_token_savings_pct']:.1f} | "
            f"{r['f1_per_1k_tokens']:.1f} | {r['mean_latency_ms']:.1f} | {r['median_latency_ms']:.1f} |"
        )

    parts.append("\n### Hop-Visibility Breakdown (In-Scope)")
    parts.append("| Tier | Method | Hop Visibility | N | Both-Hit % | EM % | F1 % | Mean Tok |")
    parts.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in analysis.get("hop_breakdown", []):
        parts.append(
            f"| {r['student_tier']} | `{r['method']}` | `{r['hop_visibility']}` | {r['n']} | "
            f"{r['both_hit_pct']:.1f} | {r['em_pct']:.1f} | {r['f1_pct']:.1f} | {r['mean_prompt_tokens']:.1f} |"
        )

    return "\n".join(parts)
