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
import math
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


# Verified total parameter counts (in Billions) from Ollama `/api/show` and model cards.
MODEL_PARAM_REGISTRY: Dict[str, float] = {
    "qwen2.5:0.5b": 0.5,
    "0.5b": 0.5,
    "qwen3:4b-instruct-2507-q4_k_m": 4.0,
    "4b": 4.0,
    "medgemma1.5:latest": 4.3,
    "qwen3:8b": 8.0,
    "8b": 8.0,
    "nimble-v3:9b-q4_k_m": 9.0,
    "phi4-reasoning:plus": 14.7,
    "medgemma2:26b": 26.0,
    "26b-30b": 26.0,
    "qwen3:30b-a3b-instruct-2507-q4_k_m": 30.5,
    "30b": 30.5,
    "gemma4:31b": 30.7,
    "nemotron-cascade-2:latest": 31.6,
    "qwen4:latest": 35.0,
    "qwen3.8-flash-next:125b-a6b-q4_k_m": 56.4,
    "nemotron-3.5-super:latest": 123.6,
    "ornith-1.5:122b-q4_k_m": 124.6,
}

_PROPRIETARY_PREFIXES: Tuple[str, ...] = ("gemini", "gpt-", "claude", "o1", "o3")
_PARAM_B_RE = re.compile(r"(\d+(?:\.\d+)?)\s*b\b", flags=re.IGNORECASE)


def infer_model_params_b(model_name: str = "", tier_label: str = "") -> Optional[float]:
    """Return total parameter count in billions for open-weight models, or None for proprietary APIs."""
    m_low = str(model_name or "").strip().lower()
    t_low = str(tier_label or "").strip().lower()
    for candidate in (m_low, t_low):
        if any(candidate.startswith(pref) for pref in _PROPRIETARY_PREFIXES):
            return None
    if m_low in MODEL_PARAM_REGISTRY:
        return MODEL_PARAM_REGISTRY[m_low]
    if t_low in MODEL_PARAM_REGISTRY:
        return MODEL_PARAM_REGISTRY[t_low]
    for candidate in (m_low, t_low):
        if not candidate:
            continue
        match = _PARAM_B_RE.search(candidate)
        if match:
            try:
                val = float(match.group(1))
                if val > 0.0:
                    return val
            except ValueError:
                pass
    return None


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
        params_b = infer_model_params_b(
            model_name=str(grp[0].get("student_model", grp[0].get("model_name", ""))),
            tier_label=tier,
        )
        f1_per_param_b = round(all_f1_pct / params_b, 2) if (params_b and params_b > 0.0) else None
        f1_per_log_param = (
            round(all_f1_pct / math.log10(params_b + 1.0), 1)
            if (params_b and params_b > 0.0)
            else None
        )

        efficiency_rows.append(
            {
                "student_tier": tier,
                "method": method,
                "params_b": params_b,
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
                "f1_per_param_b": f1_per_param_b,
                "f1_per_log_param": f1_per_log_param,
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
        "| Tier | Method | Params (B) | In F1 % | All F1 % | OOS Ref % | Mean Tok | OOS Savings % | F1 / 1k Tok | F1 / Param (B) | F1 / log10(B+1) | Mean ms | Med ms |"
    )
    parts.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in analysis.get("efficiency", []):
        p_str = f"{r['params_b']:.1f}" if r.get("params_b") is not None else "—"
        fpp_str = f"{r['f1_per_param_b']:.2f}" if r.get("f1_per_param_b") is not None else "—"
        fpl_str = f"{r['f1_per_log_param']:.1f}" if r.get("f1_per_log_param") is not None else "—"
        parts.append(
            f"| {r['student_tier']} | `{r['method']}` | {p_str} | {r['in_f1_pct']:.1f} | {r['all_f1_pct']:.1f} | "
            f"{r['oos_refusal_pct']:.1f} | {r['mean_prompt_tokens']:.1f} | {r['oos_token_savings_pct']:.1f} | "
            f"{r['f1_per_1k_tokens']:.1f} | {fpp_str} | {fpl_str} | {r['mean_latency_ms']:.1f} | {r['median_latency_ms']:.1f} |"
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
