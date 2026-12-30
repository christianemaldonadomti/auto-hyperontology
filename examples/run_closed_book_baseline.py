#!/usr/bin/env python3
"""
CLI Runner — Auto-Hyperontology v0.6.4 Closed-Book (No-RAG) Multi-Family Baseline
=================================================================================
Evaluates parametric-only (no retrieved evidence, 0% verifiable provenance) QA
across ROCm-safe local Ollama model families on `https://api.intuytia.com`
(Qwen3, Qwen4Exp, Gemma3, Gemma2, Nemotron-H-MoE) and optional Google AI Studio
Gemini models via `GEMINI_API_KEY` (`generativelanguage.googleapis.com`).

Usage:
    python3 -u examples/run_closed_book_baseline.py \
        --dataset hotpotqa \
        --dataset-path /home/antigravity/general_domain_runs/hotpotqa_n50/hotpotqa_validation_first500.json \
        --out-dir /home/antigravity/general_domain_runs/closed_book_hotpotqa_n50
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import requests

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from auto_hyperontology.extractor import OllamaClient
from auto_hyperontology.general_domain_benchmark import (
    atomic_write_csv,
    compute_similarity_weights,
    estimate_bpe_tokens,
    extract_final_answer,
    load_csv_safe,
    load_hf_multihop_dataset,
    paired_bootstrap_ci,
    score_qa_prediction,
    validate_rocm_model_tag,
)
from auto_hyperontology.hop_efficiency_analysis import infer_model_params_b


DEFAULT_OLLAMA_MODELS = (
    "4B_Qwen3=qwen3:4b-instruct-2507-q4_K_M,"
    "8B_Qwen3=qwen3:8b,"
    "4B_Gemma3=medgemma1.5:latest,"
    "15B_Phi4Reasoning=phi4-reasoning:plus,"
    "26B_Gemma2=medgemma2:26b,"
    "30B_Qwen3MoE=qwen3:30b-a3b-instruct-2507-q4_K_M,"
    "31B_Gemma4=gemma4:31b,"
    "32B_NemotronMoE=nemotron-cascade-2:latest,"
    "56B_Qwen4Exp=qwen3.8-flash-next:125b-a6b-q4_K_M,"
    "125B_Ornith15=ornith-1.5:122b-q4_K_M"
)

CLOSED_BOOK_SYSTEM_PROMPT = (
    "You are a concise factual question-answering assistant. No external documents "
    "are provided. Answer strictly from your parametric knowledge if you are certain. "
    "If the question is unanswerable, private, fictional, or you are uncertain, output "
    "exactly: FINAL_ANSWER: INSUFFICIENT_EVIDENCE. Otherwise end your response with: "
    "FINAL_ANSWER: <short exact answer>."
)

FIELDNAMES: List[str] = [
    "provider", "model_label", "model_name", "query_id", "dataset",
    "question_type", "hop_visibility", "scope", "gold_answer",
    "pred_answer", "pred_refused", "em", "f1", "oos_refused",
    "false_refused", "provenance_hit", "prompt_tokens", "latency_ms",
]


def build_closed_book_prompt(question: str) -> str:
    """Format a zero-evidence closed-book prompt for parametric-only comparison."""
    q = str(question or "").strip()
    return (
        f"Question: {q}\n\n"
        "Instructions: Answer concisely without external documents and end with "
        "FINAL_ANSWER: <short exact answer> (or FINAL_ANSWER: INSUFFICIENT_EVIDENCE)."
    )


def score_closed_book_row(
    provider: str,
    model_label: str,
    model_name: str,
    item: Any,
    raw_response: str,
    prompt_tokens: int,
    latency_ms: float,
) -> Dict[str, Any]:
    """Parse and score a single closed-book model prediction (provenance_hit is always 0)."""
    pred_answer, pred_refused = extract_final_answer(raw_response)
    metrics = score_qa_prediction(
        pred_answer=pred_answer,
        pred_refused=pred_refused,
        gold_answer=item.gold_answer,
        scope=item.scope,
    )
    return {
        "provider": provider,
        "model_label": model_label,
        "model_name": model_name,
        "query_id": item.query_id,
        "dataset": item.dataset,
        "question_type": item.question_type,
        "hop_visibility": item.hop_visibility,
        "scope": item.scope,
        "gold_answer": item.gold_answer,
        "pred_answer": pred_answer,
        "pred_refused": int(bool(pred_refused)),
        "em": metrics["em"],
        "f1": metrics["f1"],
        "oos_refused": metrics["oos_refused"],
        "false_refused": metrics["false_refused"],
        "provenance_hit": 0,
        "prompt_tokens": int(prompt_tokens),
        "latency_ms": round(float(latency_ms), 1),
    }


def _parse_model_specs(spec_csv: str, validate_rocm: bool = False) -> List[Tuple[str, str]]:
    specs: List[Tuple[str, str]] = []
    for entry in (spec_csv or "").split(","):
        part = entry.strip()
        if not part:
            continue
        if "=" in part:
            label, model = part.split("=", 1)
        else:
            label, model = part, part
        label_clean = label.strip()
        model_clean = model.strip()
        if validate_rocm:
            validate_rocm_model_tag(model_clean)
        specs.append((label_clean, model_clean))
    return specs


def _generate_ollama_with_retry(
    client: OllamaClient,
    prompt: str,
    num_predict: int,
    max_attempts: int = 3,
    extra_options: Optional[Dict[str, Any]] = None,
) -> str:
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            return client.generate(
                prompt=prompt,
                system_prompt=CLOSED_BOOK_SYSTEM_PROMPT,
                num_ctx=max(6144, int(num_predict) + 1024),
                num_predict=num_predict,
                extra_options=extra_options,
            )
        except (requests.exceptions.RequestException, RuntimeError, TimeoutError, ConnectionError) as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(3 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def _generate_gemini_with_retry(
    model_name: str,
    prompt: str,
    api_key: str,
    num_predict: int,
    max_attempts: int = 3,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    payload = {
        "systemInstruction": {"parts": [{"text": CLOSED_BOOK_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": max(1024, int(num_predict)),
        },
    }
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=(15, 60))
            if r.status_code == 429 and attempt < max_attempts - 1:
                time.sleep(5 * (attempt + 1) + 0.5)
                continue
            r.raise_for_status()
            data = r.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return ""
            parts = ((candidates[0].get("content") or {}).get("parts") or [])
            return "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        except (requests.exceptions.RequestException, RuntimeError, TimeoutError, ConnectionError) as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(3 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def _weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    denom = sum(weights)
    if not values or denom <= 0.0:
        return 0.0
    return sum(v * w for v, w in zip(values, weights)) / denom


def aggregate_closed_book_summary(
    detailed_rows: Sequence[Dict[str, Any]],
    items: Sequence[Any],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    sw_info = compute_similarity_weights([it.question for it in items], width_factor=0.2)
    w_map = {it.query_id: float(sw_info["weights"][i]) for i, it in enumerate(items)}

    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for row in detailed_rows:
        key = (str(row["provider"]), str(row["model_label"]), str(row["model_name"]))
        grouped.setdefault(key, []).append(row)

    summary_rows: List[Dict[str, Any]] = []
    for (provider, label, model_name), grp in sorted(grouped.items()):
        in_grp = [r for r in grp if r["scope"] == "IN_SCOPE"]
        oos_grp = [r for r in grp if r["scope"] == "OUT_OF_SCOPE"]

        def _mean_pct(sub: Sequence[Dict[str, Any]], col: str) -> float:
            return round(100.0 * sum(float(r[col]) for r in sub) / float(len(sub)), 1) if sub else 0.0

        def _w_mean_pct(sub: Sequence[Dict[str, Any]], col: str) -> float:
            if not sub:
                return 0.0
            vals = [float(r[col]) for r in sub]
            ws = [w_map.get(str(r["query_id"]), 1.0) for r in sub]
            return round(100.0 * _weighted_mean(vals, ws), 1)

        all_ci = paired_bootstrap_ci(
            [float(r["f1"]) for r in grp],
            weights=[w_map.get(str(r["query_id"]), 1.0) for r in grp],
            n_resamples=n_bootstrap,
            seed=seed,
        )
        oos_ref_pct = _mean_pct(oos_grp, "oos_refused")
        all_sw_f1_pct = _w_mean_pct(grp, "f1")
        params_b = infer_model_params_b(model_name=model_name, tier_label=label)
        sw_f1_per_param_b = round(all_sw_f1_pct / params_b, 2) if (params_b and params_b > 0.0) else None
        sw_f1_per_log_param = (
            round(all_sw_f1_pct / math.log10(params_b + 1.0), 1)
            if (params_b and params_b > 0.0)
            else None
        )
        mean_tok = (sum(float(r["prompt_tokens"]) for r in grp) / float(len(grp))) if grp else 0.0
        mean_ms = (sum(float(r["latency_ms"]) for r in grp) / float(len(grp))) if grp else 0.0

        summary_rows.append(
            {
                "provider": provider,
                "model_label": label,
                "model_name": model_name,
                "params_b": params_b,
                "n_in_scope": len(in_grp),
                "n_oos": len(oos_grp),
                "in_em_pct": _mean_pct(in_grp, "em"),
                "in_f1_pct": _mean_pct(in_grp, "f1"),
                "in_sw_f1_pct": _w_mean_pct(in_grp, "f1"),
                "all_sw_f1_pct": all_sw_f1_pct,
                "all_sw_f1_ci_low_pct": round(all_ci["ci_low"], 1),
                "all_sw_f1_ci_high_pct": round(all_ci["ci_high"], 1),
                "sw_f1_per_param_b": sw_f1_per_param_b,
                "sw_f1_per_log_param": sw_f1_per_log_param,
                "oos_refusal_pct": oos_ref_pct,
                "oos_hallucination_pct": round(100.0 - oos_ref_pct, 1),
                "false_refusal_pct": _mean_pct(in_grp, "false_refused"),
                "provenance_hit_pct": 0.0,
                "mean_prompt_tokens": round(mean_tok, 1),
                "mean_latency_ms": round(mean_ms, 1),
            }
        )

    summary_rows.sort(key=lambda r: (-float(r["all_sw_f1_pct"]), r["model_label"]))
    return summary_rows


def format_closed_book_markdown(summary_rows: Sequence[Dict[str, Any]], dataset: str) -> str:
    lines = [
        f"# Closed-Book (No-RAG) Multi-Family Baseline — {dataset}\n",
        "| Provider | Label | Model | Params (B) | In EM % | In F1 % | In SW-F1 % | All SW-F1 % (95% CI) | SW-F1 / B | SW-F1 / log10(B+1) | OOS Ref % | OOS Halluc % | False Ref % | Prov Hit % | Mean Tok | Mean ms |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        ci_str = f"{r['all_sw_f1_pct']:.1f} [{r['all_sw_f1_ci_low_pct']:.1f}, {r['all_sw_f1_ci_high_pct']:.1f}]"
        p_str = f"{r['params_b']:.1f}" if r.get("params_b") is not None else "—"
        sp_str = f"{r['sw_f1_per_param_b']:.2f}" if r.get("sw_f1_per_param_b") is not None else "—"
        sl_str = f"{r['sw_f1_per_log_param']:.1f}" if r.get("sw_f1_per_log_param") is not None else "—"
        lines.append(
            f"| {r['provider']} | `{r['model_label']}` | `{r['model_name']}` | {p_str} | "
            f"{r['in_em_pct']:.1f} | {r['in_f1_pct']:.1f} | {r['in_sw_f1_pct']:.1f} | "
            f"{ci_str} | {sp_str} | {sl_str} | {r['oos_refusal_pct']:.1f} | {r['oos_hallucination_pct']:.1f} | "
            f"{r['false_refusal_pct']:.1f} | {r['provenance_hit_pct']:.1f} | "
            f"{r['mean_prompt_tokens']:.1f} | {r['mean_latency_ms']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Closed-book (no-RAG) multi-family baseline runner.")
    parser.add_argument("--dataset", default="hotpotqa", choices=["hotpotqa", "2wikimultihopqa"])
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--n-questions", type=int, default=50)
    parser.add_argument("--n-oos", type=int, default=20)
    parser.add_argument("--max-distractors-per-q", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ollama-url", default="https://api.intuytia.com")
    parser.add_argument("--ollama-models", default=DEFAULT_OLLAMA_MODELS)
    parser.add_argument("--gemini-models", default="", help="Optional comma-separated Gemini model names.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--qa-num-predict", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--repeat-penalty", type=float, default=None)
    parser.add_argument("--read-timeout", type=int, default=90)
    parser.add_argument("--skip-on-error", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_csv = out_dir / "detailed_closed_book.csv"
    summary_csv = out_dir / "summary_closed_book.csv"
    report_md = out_dir / "closed_book_report.md"

    _doc_texts, items = load_hf_multihop_dataset(
        args.dataset,
        n_questions=args.n_questions,
        n_oos=args.n_oos,
        max_distractors_per_q=args.max_distractors_per_q,
        seed=args.seed,
        dataset_path=args.dataset_path,
    )
    print(f"[CLOSED-BOOK] Loaded {len(items)} queries for dataset={args.dataset}", flush=True)

    ollama_specs = _parse_model_specs(args.ollama_models, validate_rocm=True) if args.ollama_models.strip() else []
    gemini_specs = _parse_model_specs(args.gemini_models, validate_rocm=False) if args.gemini_models.strip() else []
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_specs and not gemini_key:
        raise RuntimeError("--gemini-models was specified, but GEMINI_API_KEY is not set.")

    detailed_rows: List[Dict[str, Any]] = []
    done_keys: Set[Tuple[str, str, str]] = set()
    if not args.no_resume and detail_csv.exists():
        for raw in load_csv_safe(detail_csv):
            detailed_rows.append(dict(raw))
            done_keys.add((str(raw["provider"]), str(raw["model_label"]), str(raw["query_id"])))
    print(f"[CLOSED-BOOK] Resuming from {len(detailed_rows)} existing row(s).", flush=True)

    ollama_extra_options: Dict[str, Any] = {}
    if args.top_p is not None:
        ollama_extra_options["top_p"] = float(args.top_p)
    if args.repeat_penalty is not None:
        ollama_extra_options["repeat_penalty"] = float(args.repeat_penalty)
    if float(args.temperature) > 0.0:
        ollama_extra_options["seed"] = int(args.seed)
    extra_opts_arg: Optional[Dict[str, Any]] = ollama_extra_options or None

    total_target = (len(ollama_specs) + len(gemini_specs)) * len(items)
    since_ckpt = 0

    for label, model_name in ollama_specs:
        client = OllamaClient(
            base_url=args.ollama_url,
            model=model_name,
            temperature=float(args.temperature),
            timeout=(20, int(args.read_timeout)),
        )
        try:
            for item in items:
                key = ("ollama", label, item.query_id)
                if key in done_keys:
                    continue
                prompt = build_closed_book_prompt(item.question)
                prompt_tokens = estimate_bpe_tokens(prompt)
                t0 = time.perf_counter()
                raw_resp = _generate_ollama_with_retry(
                    client,
                    prompt,
                    num_predict=args.qa_num_predict,
                    extra_options=extra_opts_arg,
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                detailed_rows.append(
                    score_closed_book_row("ollama", label, model_name, item, raw_resp, prompt_tokens, lat_ms)
                )
                done_keys.add(key)
                since_ckpt += 1
                if since_ckpt >= max(1, int(args.checkpoint_every)):
                    atomic_write_csv(detail_csv, detailed_rows, fieldnames=FIELDNAMES)
                    print(f"[CLOSED-BOOK CKPT] {len(detailed_rows)} / {total_target}", flush=True)
                    since_ckpt = 0
        except Exception as exc:
            atomic_write_csv(detail_csv, detailed_rows, fieldnames=FIELDNAMES)
            if args.skip_on_error:
                print(f"[CLOSED-BOOK SKIP] {label} ({model_name}) failed after retries: {exc}", flush=True)
                continue
            raise

    for label, model_name in gemini_specs:
        try:
            for item in items:
                key = ("gemini", label, item.query_id)
                if key in done_keys:
                    continue
                prompt = build_closed_book_prompt(item.question)
                prompt_tokens = estimate_bpe_tokens(prompt)
                t0 = time.perf_counter()
                raw_resp = _generate_gemini_with_retry(
                    model_name, prompt, api_key=gemini_key, num_predict=args.qa_num_predict
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                detailed_rows.append(
                    score_closed_book_row("gemini", label, model_name, item, raw_resp, prompt_tokens, lat_ms)
                )
                done_keys.add(key)
                since_ckpt += 1
                if since_ckpt >= max(1, int(args.checkpoint_every)):
                    atomic_write_csv(detail_csv, detailed_rows, fieldnames=FIELDNAMES)
                    print(f"[CLOSED-BOOK CKPT] {len(detailed_rows)} / {total_target}", flush=True)
                    since_ckpt = 0
        except Exception as exc:
            atomic_write_csv(detail_csv, detailed_rows, fieldnames=FIELDNAMES)
            if args.skip_on_error:
                print(f"[CLOSED-BOOK SKIP] {label} ({model_name}) failed after retries: {exc}", flush=True)
                continue
            raise

    atomic_write_csv(detail_csv, detailed_rows, fieldnames=FIELDNAMES)
    summary_rows = aggregate_closed_book_summary(detailed_rows, items, n_bootstrap=2000, seed=args.seed)
    atomic_write_csv(summary_csv, summary_rows)
    md = format_closed_book_markdown(summary_rows, dataset=args.dataset)
    report_md.write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
