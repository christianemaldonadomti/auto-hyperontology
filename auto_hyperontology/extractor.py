"""
Auto-Hyperontology: Semantic Extraction Pipeline & Ollama LLM Client
Grounded in Set Theory H = (X, E) and Basic Formal Ontology (BFO) categories.
All defaults use standard localhost endpoints and generic model identifiers.
Private tunnel endpoints and custom models must be provided via environment variables (.env).
"""

import json
import re
import requests
import uuid
from typing import List, Dict, Any, Optional, Sequence, Set
from auto_hyperontology.core import HyperNode, HyperEdge, BoundaryNode, Hyperontology, normalize_list_str
from auto_hyperontology.mtt_layers import (
    CRTCongruenceEncoder,
    DEFAULT_CRT_MODULI,
    LexicalFunctionCanonicalizer,
    extract_sngrams,
)
from auto_hyperontology.topology import _is_prime


JUNK_HEADER_NODES: Set[str] = {
    "pmid", "question", "background", "methods", "results",
    "conclusion", "conclusions", "purpose", "objective", "objectives",
    "patients_and_methods", "case_reports",
}

_HEURISTIC_EDGE_RE = re.compile(
    r"^h_[a-z0-9_]+_c\d+_s\d+$|^h_macro_raptor_l2_c\d+_",
    re.IGNORECASE,
)
_HEADER_LEAK_RE = re.compile(
    r"(?:^|\b)(?:LONG_ANSWER\s*:|FINAL_DECISION\s*:|PMID\s*:\s*\d+|QUESTION\s*:)",
)


class StrictExtractionError(RuntimeError, ValueError):
    """Raised when strict_no_fallback=True and LLM hyperontology compilation fails."""


def _is_junk_header_node(nid: str, name: str = "") -> bool:
    nid_norm = re.sub(r"[^a-z0-9]+", "_", (nid or "").lower()).strip("_")
    nid_stripped = re.sub(r"^n_", "", nid_norm)
    name_norm = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    return (
        nid_norm in JUNK_HEADER_NODES
        or nid_stripped in JUNK_HEADER_NODES
        or (bool(name_norm) and name_norm in JUNK_HEADER_NODES)
    )


def resolve_edge_doc_ids(
    edge: HyperEdge,
    known_doc_ids: Optional[Set[str]] = None,
) -> List[str]:
    """Deterministically resolves provenance document ID(s) associated with a HyperEdge."""
    matched: List[str] = []

    def _try_add(raw_val: Any) -> None:
        if raw_val is None:
            return
        cand = str(raw_val).strip()
        if not cand:
            return
        if known_doc_ids is None:
            if cand not in matched:
                matched.append(cand)
            return
        if cand in known_doc_ids:
            if cand not in matched:
                matched.append(cand)
            return
        low = cand.lower()
        for prefix in ("pmid_", "doc_", "id_"):
            if low.startswith(prefix):
                stripped = cand[len(prefix):]
                if stripped in known_doc_ids and stripped not in matched:
                    matched.append(stripped)
                    return
        for prefix in ("pmid_", "doc_"):
            prefixed = f"{prefix}{cand}"
            if prefixed in known_doc_ids and prefixed not in matched:
                matched.append(prefixed)
                return

    for container in (edge.provenance, edge.attributes):
        if isinstance(container, dict):
            for key in ("doc_id", "pmid", "source_id", "document_id", "doc"):
                if key in container:
                    _try_add(container.get(key))
            for list_key in ("doc_ids", "pmids", "source_ids"):
                vals = container.get(list_key)
                if isinstance(vals, (list, tuple, set)):
                    for v in vals:
                        _try_add(v)

    for dom in (edge.domain_scope or []):
        _try_add(dom)

    if not matched and known_doc_ids:
        eid = edge.id or ""
        for did in sorted(known_doc_ids, key=len, reverse=True):
            if (
                eid.startswith(f"h_{did}_")
                or eid.startswith(f"e_{did}_")
                or eid.startswith(f"{did}_")
                or eid == f"h_{did}"
                or eid == f"e_{did}"
            ):
                matched.append(did)
                break

    return matched


def estimate_bpe_tokens(text: str) -> int:
    if not text:
        return 0
    words = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
    return max(1, int(len(words) * 1.15))


def greedy_token_bounded_chunk(
    text: str,
    theta_max: int = 3000,
    overlap_sentences: int = 1
) -> List[str]:
    cleaned = re.sub(r"\r\n", "\n", text.strip())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n\n+", cleaned) if s.strip()]
    if not sentences:
        return []

    chunks: List[str] = []
    current_chunk: List[str] = []
    current_tokens = 0

    for sent in sentences:
        s_tokens = estimate_bpe_tokens(sent)
        if current_tokens + s_tokens > theta_max and current_chunk:
            chunks.append(" ".join(current_chunk))
            overlap = current_chunk[-overlap_sentences:] if overlap_sentences > 0 else []
            current_chunk = overlap + [sent]
            current_tokens = sum(estimate_bpe_tokens(x) for x in current_chunk)
        else:
            current_chunk.append(sent)
            current_tokens += s_tokens

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def sanitize_json_payload(raw_response: str) -> Dict[str, Any]:
    # Strip reasoning blocks (<think>...</think> and Ollama "Thinking... ...done thinking.")
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_response, flags=re.IGNORECASE)
    cleaned = re.sub(r"Thinking\.\.\.[\s\S]*?(?:\.\.\.)?done thinking\.?", "", cleaned, flags=re.IGNORECASE).strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if match:
        cleaned = match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            cleaned = cleaned[start:end + 1]

    cleaned = re.sub(r",\s*([\]}])", r"\1", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        try:
            return json.loads(cleaned.replace("'", '"'))
        except Exception:
            return {"nodes": [], "hyperedges": []}


def ollama_generate_stream(
    base_url: str,
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.1,
    num_ctx: int = 6144,
    num_predict: int = 2560,
    keep_alive: str = "20m",
    timeout: Any = (20, 90),
    headers: Optional[Dict[str, str]] = None,
    extra_options: Optional[Dict[str, Any]] = None,
    response_format: Optional[str] = None,
) -> str:
    """
    Cloudflare-safe streaming helper for Ollama `/api/generate`.
    Always streams NDJSON tokens with `think=False`, `keep_alive="20m"`, and `timeout=(20, 90)`.
    Pass `response_format="json"` to enable Ollama grammar-constrained JSON decoding.
    """
    url = f"{base_url.rstrip('/')}/api/generate"
    opts: Dict[str, Any] = {
        "temperature": temperature,
        "num_ctx": int(num_ctx),
        "num_predict": int(num_predict),
    }
    if extra_options:
        opts.update(extra_options)
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "think": False,
        "keep_alive": keep_alive,
        "options": opts,
    }
    if system_prompt:
        payload["system"] = system_prompt
    if response_format:
        payload["format"] = response_format

    req_headers = headers or {
        "Content-Type": "application/json",
        "ngrok-skip-browser-warning": "true",
        "User-Agent": "AutoHyperontology/0.6.3",
    }
    req_timeout = timeout if isinstance(timeout, tuple) else (20, int(timeout))
    res = requests.post(
        url,
        headers=req_headers,
        json=payload,
        stream=True,
        timeout=req_timeout,
    )
    try:
        res.raise_for_status()
        pieces: List[str] = []
        if hasattr(res, "iter_lines"):
            for raw_line in res.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = (
                    raw_line.decode("utf-8", errors="replace")
                    if isinstance(raw_line, (bytes, bytearray))
                    else str(raw_line)
                ).strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    if obj.get("error"):
                        raise RuntimeError(f"Ollama streaming error: {obj['error']}")
                    piece = obj.get("response")
                    if piece:
                        pieces.append(str(piece))
                    if obj.get("done") is True:
                        break
        if not pieces and hasattr(res, "json"):
            try:
                fallback_obj = res.json()
                if isinstance(fallback_obj, dict) and fallback_obj.get("response"):
                    pieces.append(str(fallback_obj["response"]))
            except Exception:
                pass
        return "".join(pieces)
    finally:
        if hasattr(res, "close"):
            res.close()


class OllamaClient:
    """
    Inference Interface for local/remote Ollama endpoints.
    Defaults safely to http://localhost:11434 with Cloudflare-safe streaming.
    """
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2:3b",
        temperature: float = 0.1,
        timeout: Any = (20, 90),
        json_format: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.json_format = bool(json_format)
        self.headers = {
            "Content-Type": "application/json",
            "ngrok-skip-browser-warning": "true",
            "User-Agent": "AutoHyperontology/0.6.3"
        }

    def is_available(self) -> bool:
        try:
            res = requests.get(f"{self.base_url}/api/tags", headers=self.headers, timeout=5)
            return res.status_code == 200
        except Exception:
            return False

    def list_models(self) -> List[str]:
        try:
            res = requests.get(f"{self.base_url}/api/tags", headers=self.headers, timeout=5)
            if res.status_code == 200:
                data = res.json()
                return [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            pass
        return []

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        num_ctx: int = 6144,
        num_predict: int = 2560,
        keep_alive: str = "20m",
        extra_options: Optional[Dict[str, Any]] = None,
        response_format: Optional[str] = None,
    ) -> str:
        return ollama_generate_stream(
            base_url=self.base_url,
            model=self.model,
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=self.temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
            keep_alive=keep_alive,
            timeout=self.timeout,
            headers=self.headers,
            extra_options=extra_options,
            response_format=response_format or ("json" if self.json_format else None),
        )


EXTRACTION_SYSTEM_PROMPT = """You are an expert formal hyperontology compiler (Proto-AGI schema).
Derive a rich n-ary hypergraph ontology from the provided text.

SCHEMA CONVENTIONS:
1. "nodes": list of objects, each with:
   - "id": snake_case string (e.g., "n_concept", "p_process")
   - "name": canonical name
   - "categories": 1+ from ["Concept", "Property", "Process", "Discipline", "Level", "Structure", "Molecule", "Function", "Evidence"]
   - "labels": list of descriptive keywords
   - "attributes": dictionary preserving definitions, mechanisms, quantitative findings, conditions, and outcomes.

2. "hyperedges": list of n-ary relations connecting 2+ node IDs simultaneously, each with:
   - "id": snake_case string (e.g., "h_pathway_1")
   - "type": e.g., "CausalLink", "StudyRelation", "PropertyCoverage", "Supports", "Composition"
   - "relation": specific predicate verb
   - "connects": list of participating node IDs
   - "constraints": dictionary of conditions (optional)
   - "notes": complete, detailed summary sentence explaining the mechanism or finding.

Return strictly valid JSON: {"nodes": [...], "hyperedges": [...]}"""


class AutoHyperontologyExtractor:
    def __init__(
        self,
        ollama_client: Optional[OllamaClient] = None,
        theta_max: int = 3000,
        strict_no_fallback: bool = True,
        system_prompt: Optional[str] = None,
    ):
        self.client = ollama_client or OllamaClient()
        self.theta_max = theta_max
        self.strict_no_fallback = bool(strict_no_fallback)
        self.system_prompt = system_prompt if system_prompt is not None else EXTRACTION_SYSTEM_PROMPT
        self.use_mtt_4layer = True
        self.lf_canonicalizer = LexicalFunctionCanonicalizer()
        self.mtt_extraction_stats: Dict[str, int] = {
            "edges_canonicalized": 0,
            "support_verb_promotions": 0,
            "symbolic_bypasses": 0,
        }

    def extract_from_text(
        self,
        text: str,
        default_domain: str = "General",
        doc_id: Optional[str] = None,
        strict_no_fallback: Optional[bool] = None,
    ) -> Hyperontology:
        strict = self.strict_no_fallback if strict_no_fallback is None else bool(strict_no_fallback)
        chunks = greedy_token_bounded_chunk(text, theta_max=self.theta_max)
        hyper = Hyperontology(name=f"CompiledOntology_{uuid.uuid4().hex[:6]}")

        for idx, chunk in enumerate(chunks):
            extracted_data = self._extract_chunk(
                chunk,
                default_domain,
                chunk_idx=idx,
                strict_no_fallback=strict,
            )
            self._merge_into_hyperontology(
                hyper,
                extracted_data,
                source_chunk=chunk,
                default_domain=default_domain,
                doc_id=doc_id,
                strict_no_fallback=strict,
            )

        if strict and chunks and len(hyper.edges) == 0:
            raise StrictExtractionError(
                "Strict no-fallback extraction yielded zero valid non-degenerate hyperedges."
            )

        return hyper

    def _extract_chunk(
        self,
        chunk: str,
        default_domain: str,
        chunk_idx: int,
        strict_no_fallback: Optional[bool] = None,
    ) -> Dict[str, Any]:
        strict = self.strict_no_fallback if strict_no_fallback is None else bool(strict_no_fallback)
        prompt = (
            f"Domain: {default_domain}\n\n"
            f"Source Text:\n{chunk}\n\n"
            f"Compile into Proto-AGI Hyperontology JSON:"
        )
        if strict:
            try:
                raw_out = self.client.generate(
                    prompt=prompt,
                    system_prompt=self.system_prompt,
                    num_ctx=6144,
                    num_predict=2560,
                )
            except Exception as exc:
                raise StrictExtractionError(
                    f"LLM extraction request failed on chunk {chunk_idx} (strict_no_fallback=True): {exc}"
                ) from exc
            data = sanitize_json_payload(raw_out)
            raw_edges = data.get("hyperedges") or data.get("edges") or []
            if not raw_edges:
                raise StrictExtractionError(
                    f"LLM extraction returned zero valid hyperedges on chunk {chunk_idx} (strict_no_fallback=True)."
                )
            return data

        if self.client.is_available():
            try:
                raw_out = self.client.generate(
                    prompt=prompt,
                    system_prompt=self.system_prompt,
                    num_ctx=6144,
                    num_predict=2560,
                )
                data = sanitize_json_payload(raw_out)
                if data.get("nodes") or data.get("hyperedges") or data.get("edges"):
                    return data
            except Exception:
                pass

        return self._heuristic_dyhsl_extraction(chunk, default_domain, chunk_idx)

    def _heuristic_dyhsl_extraction(self, chunk: str, default_domain: str, chunk_idx: int) -> Dict[str, Any]:
        nodes_dict: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []

        stopwords = {
            "The", "This", "That", "These", "Those", "When", "Where", "While",
            "However", "Therefore", "Furthermore", "Although", "Because", "In",
            "On", "At", "To", "For", "With", "From", "By", "As", "If", "It"
        }

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk) if s.strip()]
        chunk_root_concepts: List[str] = []

        for s_idx, sent in enumerate(sentences):
            raw_matches = re.findall(r"\b[A-Z][a-zA-Z0-9_\-]+(?:\s+[A-Z][a-zA-Z0-9_\-]+)*\b", sent)
            concepts = [m for m in raw_matches if m not in stopwords and len(m) > 2]

            if len(concepts) < 2:
                tech_terms = re.findall(r"\b[a-zA-Z]{5,}(?:\s+[a-zA-Z]{5,})\b", sent)
                concepts.extend(tech_terms[:4])

            unique_c = list(dict.fromkeys(concepts))[:5]
            if len(unique_c) >= 2:
                sent_node_ids = []
                for idx_c, c_name in enumerate(unique_c):
                    nid = re.sub(r"[^a-z0-9]+", "_", c_name.lower()).strip("_")
                    if not nid or _is_junk_header_node(nid, c_name):
                        continue
                    sent_node_ids.append(nid)
                    if nid not in nodes_dict:
                        cat = "Process" if any(sfx in nid for sfx in ["tion", "ing", "ment", "delay", "loss"]) else "Concept"
                        nodes_dict[nid] = {
                            "id": nid,
                            "name": c_name,
                            "domains": [default_domain],
                            "categories": [cat],
                            "labels": [w.lower() for w in c_name.split() if len(w) > 2],
                            "attributes": {"definitional_note": sent},
                            "raptor_layer": 0 if idx_c > 0 else 1
                        }
                    else:
                        if default_domain not in nodes_dict[nid]["domains"]:
                            nodes_dict[nid]["domains"].append(default_domain)
                        existing_note = nodes_dict[nid]["attributes"].get("definitional_note", "")
                        if sent not in existing_note and len(existing_note) < 350:
                            nodes_dict[nid]["attributes"]["definitional_note"] = (existing_note + " " + sent).strip()

                if len(sent_node_ids) >= 2:
                    total_w = sum(1.0 / (i + 1) for i in range(len(sent_node_ids)))
                    weights = {nid: round((1.0 / (i + 1)) / total_w, 4) for i, nid in enumerate(sent_node_ids)}
                    rel_type = "CausalLink" if any(w in sent.lower() for w in ["lead", "caus", "result", "induc", "trigger", "associat"]) else "StudyRelation"
                    edges.append({
                        "id": f"h_{default_domain.lower()}_c{chunk_idx}_s{s_idx}",
                        "type": rel_type,
                        "relation": "relates_in_context",
                        "connects": sent_node_ids,
                        "roles": {f"role_{i+1}": nid for i, nid in enumerate(sent_node_ids)},
                        "node_weights": weights,
                        "domain_scope": [default_domain],
                        "confidence": 0.92,
                        "raptor_layer": 0 if len(sent_node_ids) == 2 else 1,
                        "notes": sent,
                        "attributes": {"evidence_sentence": sent}
                    })
                    chunk_root_concepts.append(sent_node_ids[0])

        unique_roots = list(dict.fromkeys(chunk_root_concepts))[:6]
        if len(unique_roots) >= 2:
            for r_nid in unique_roots:
                if r_nid in nodes_dict:
                    nodes_dict[r_nid]["raptor_layer"] = 2
            edges.append({
                "id": f"h_macro_raptor_l2_c{chunk_idx}_{uuid.uuid4().hex[:4]}",
                "type": "StudyRelation",
                "relation": "synthesizes_findings",
                "connects": unique_roots,
                "domain_scope": [default_domain],
                "confidence": 0.95,
                "raptor_layer": 2,
                "notes": chunk[:400],
                "attributes": {"application": chunk[:400]}
            })

        return {"nodes": list(nodes_dict.values()), "hyperedges": edges}

    def _merge_into_hyperontology(
        self,
        hyper: Hyperontology,
        data: Dict[str, Any],
        source_chunk: str,
        default_domain: str = "General",
        doc_id: Optional[str] = None,
        strict_no_fallback: Optional[bool] = None,
    ):
        strict = self.strict_no_fallback if strict_no_fallback is None else bool(strict_no_fallback)
        for n_raw in data.get("nodes", []):
            if not isinstance(n_raw, dict):
                continue
            nid = str(n_raw.get("id", "")).strip()
            n_name = str(n_raw.get("name", nid)).strip()
            if not nid or _is_junk_header_node(nid, n_name):
                continue
            existing = hyper.get_node(nid)
            raw_attrs = n_raw.get("attributes", {})
            if not isinstance(raw_attrs, dict):
                raw_attrs = {"definitional_note": str(raw_attrs)}
            if not raw_attrs:
                raw_attrs = {"context_excerpt": source_chunk[:240]}

            if existing:
                for d in normalize_list_str(n_raw.get("domains", [default_domain])):
                    if d not in existing.domains:
                        existing.domains.append(d)
                for c in normalize_list_str(n_raw.get("categories", ["Concept"])):
                    if c not in existing.categories:
                        existing.categories.append(c)
                for lbl in normalize_list_str(n_raw.get("labels", [])):
                    if lbl not in existing.labels:
                        existing.labels.append(lbl)
                existing.attributes.update(raw_attrs)
                existing.raptor_layer = max(existing.raptor_layer, int(n_raw.get("raptor_layer", 0)))
                if existing.is_boundary:
                    hyper.boundary_nodes.add(existing.id)
            else:
                labels_list = normalize_list_str(n_raw.get("labels", n_raw.get("aliases", [])))
                prov_entry: Dict[str, Any] = {"chunk_preview": source_chunk[:120]}
                if doc_id is not None:
                    prov_entry["doc_id"] = str(doc_id)
                node = HyperNode(
                    id=nid,
                    name=n_name or nid,
                    domains=normalize_list_str(n_raw.get("domains", [default_domain])),
                    categories=normalize_list_str(n_raw.get("categories", ["Concept"])),
                    labels=labels_list,
                    attributes=raw_attrs,
                    aliases=normalize_list_str(n_raw.get("aliases", labels_list)),
                    raptor_layer=int(n_raw.get("raptor_layer", 0)),
                    provenance=[prov_entry],
                )
                hyper.add_node(node)

        raw_edges = data.get("hyperedges") or data.get("edges") or []
        min_arity = 2 if strict else 1
        for e_raw in raw_edges:
            if not isinstance(e_raw, dict):
                continue
            eid = str(e_raw.get("id") or f"h_{uuid.uuid4().hex[:8]}").strip()
            raw_connects = e_raw.get("connects") or e_raw.get("nodes") or []
            node_ids = [
                nid for nid in dict.fromkeys(normalize_list_str(raw_connects))
                if nid and not _is_junk_header_node(nid)
            ]

            if len(node_ids) < min_arity:
                continue

            for nid in node_ids:
                if not hyper.get_node(nid):
                    hyper.add_node(HyperNode(
                        id=nid,
                        name=nid.replace("_", " ").title(),
                        domains=[default_domain],
                        categories=["Concept"],
                        attributes={"context_excerpt": source_chunk[:200]}
                    ))

            combined_domains = set(normalize_list_str(e_raw.get("domain_scope", [default_domain])))
            for nid in node_ids:
                n_obj = hyper.get_node(nid)
                if n_obj:
                    combined_domains.update(n_obj.domains)

            notes_val = str(
                e_raw.get("notes")
                or (e_raw.get("attributes", {}) if isinstance(e_raw.get("attributes"), dict) else {}).get("application")
                or (e_raw.get("attributes", {}) if isinstance(e_raw.get("attributes"), dict) else {}).get("evidence_sentence")
                or source_chunk[:220]
            )
            if strict and len(notes_val.strip()) < 15:
                continue

            constraints_val = e_raw.get("constraints", {})
            if not isinstance(constraints_val, dict):
                constraints_val = {"rule": str(constraints_val)}

            raw_rel = str(e_raw.get("relation") or "relates")
            raw_rel_type = str(e_raw.get("type") or e_raw.get("relation_type") or "StudyRelation")
            explicit_lf = e_raw.get("lf_operator")
            if self.use_mtt_4layer:
                lf_info = self.lf_canonicalizer.canonicalize_edge(
                    relation=raw_rel,
                    relation_type=raw_rel_type,
                    notes=notes_val,
                    explicit_lf=str(explicit_lf) if explicit_lf else None,
                )
                self.mtt_extraction_stats["edges_canonicalized"] += 1
                if lf_info["support_verb_promoted"]:
                    self.mtt_extraction_stats["support_verb_promotions"] += 1
                if lf_info["bypassed"]:
                    self.mtt_extraction_stats["symbolic_bypasses"] += 1
                sngrams_list = extract_sngrams(f"{lf_info['canonical_relation']} {notes_val}", n_max=3)[:16]
            else:
                lf_info = {
                    "canonical_relation": raw_rel,
                    "lf_operator": "Neutral",
                    "lf_id": 0,
                    "lf_modifiers": [],
                    "support_verb_promoted": False,
                }
                sngrams_list = []

            prov_dict: Dict[str, Any] = (
                dict(e_raw["provenance"])
                if isinstance(e_raw.get("provenance"), dict)
                else {"source_chunk": source_chunk[:120]}
            )
            prov_dict.setdefault("source_chunk", source_chunk[:120])
            if doc_id is not None:
                prov_dict["doc_id"] = str(doc_id)

            edge = HyperEdge(
                id=eid,
                nodes=node_ids,
                relation_type=raw_rel_type,
                relation=lf_info["canonical_relation"],
                roles=e_raw.get("roles", {}),
                node_weights=e_raw.get("node_weights", {}),
                constraints=constraints_val,
                notes=notes_val,
                domain_scope=sorted(combined_domains),
                confidence=float(e_raw.get("confidence", 1.0)),
                raptor_layer=int(e_raw.get("raptor_layer", 1)),
                attributes=e_raw.get("attributes", {"notes": notes_val}),
                provenance=prov_dict,
                lf_operator=lf_info["lf_operator"],
                lf_id=lf_info["lf_id"],
                lf_modifiers=lf_info["lf_modifiers"],
                tier=int(e_raw.get("tier", e_raw.get("raptor_layer", 1)) or 1),
                sngrams=sngrams_list,
                support_verb_promoted=bool(lf_info["support_verb_promoted"]),
            )
            hyper.add_edge(edge)


def run_deterministic_hyperontology_checker(
    hyper_obj: Hyperontology,
    expected_doc_ids: Sequence[str],
    long_answers: Optional[Any] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Executes the 11-gate deterministic quality and integrity audit on a compiled Hyperontology.
    Raises `AssertionError` listing all failures when `strict=True` and any gate fails.
    """
    expected_ids = [str(d) for d in (expected_doc_ids or [])]
    expected_set = set(expected_ids)
    n_docs = len(expected_ids)
    n_nodes = len(hyper_obj.nodes)
    n_edges = len(hyper_obj.edges)
    failures: List[str] = []

    # 1. Edge density >= 2.5 * N_docs
    edge_density = (n_edges / float(n_docs)) if n_docs > 0 else float(n_edges)
    if n_docs > 0 and n_edges < 2.5 * n_docs:
        failures.append(
            f"Gate 1 (edge_density): {n_edges} edges < 2.5 * {n_docs} docs (density={edge_density:.3f})."
        )

    # 2. heuristic_edge_count == 0
    heuristic_edge_ids = [
        eid for eid in hyper_obj.edges.keys() if _HEURISTIC_EDGE_RE.search(eid)
    ]
    heuristic_edge_count = len(heuristic_edge_ids)
    if heuristic_edge_count != 0:
        failures.append(
            f"Gate 2 (heuristic_edge_count): found {heuristic_edge_count} heuristic fallback edges ({heuristic_edge_ids[:5]})."
        )

    # 3. junk_nodes == []
    junk_nodes = sorted(
        nid for nid, node in hyper_obj.nodes.items()
        if _is_junk_header_node(nid, node.name)
    )
    if junk_nodes:
        failures.append(
            f"Gate 3 (junk_nodes): found {len(junk_nodes)} section-header junk nodes ({junk_nodes})."
        )

    # 4. max_degree <= max(15, int(0.25 * n_docs)) (super-hub collapse guard)
    deg_counts: Dict[str, int] = {nid: 0 for nid in hyper_obj.nodes}
    for e in hyper_obj.edges.values():
        for nid in set(e.nodes):
            if nid in deg_counts:
                deg_counts[nid] += 1
    max_degree = max(deg_counts.values(), default=0)
    max_allowed_degree = max(15, int(0.25 * n_docs))
    if max_degree > max_allowed_degree:
        failures.append(
            f"Gate 4 (max_degree): max_degree={max_degree} exceeds super-hub limit {max_allowed_degree}."
        )

    # 5. dangling_ref_count == 0
    dangling_ref_count = sum(
        1
        for e in hyper_obj.edges.values()
        for nid in e.nodes
        if nid not in hyper_obj.nodes
    )
    if dangling_ref_count != 0:
        failures.append(
            f"Gate 5 (dangling_ref_count): found {dangling_ref_count} dangling node references in hyperedges."
        )

    # 6. orphan_fraction <= 0.25
    orphan_count = sum(1 for deg in deg_counts.values() if deg == 0)
    orphan_fraction = (orphan_count / float(n_nodes)) if n_nodes > 0 else 0.0
    if orphan_fraction > 0.25:
        failures.append(
            f"Gate 6 (orphan_fraction): orphan_fraction={orphan_fraction:.3f} > 0.25 ({orphan_count}/{n_nodes} nodes)."
        )

    # 7. degenerate_edge_count == 0 (len(set(e.nodes)) < 2 or len(e.notes.strip()) < 15)
    degenerate_edge_ids = [
        e.id
        for e in hyper_obj.edges.values()
        if len(set(e.nodes)) < 2 or len((e.notes or "").strip()) < 15
    ]
    degenerate_edge_count = len(degenerate_edge_ids)
    if degenerate_edge_count != 0:
        failures.append(
            f"Gate 7 (degenerate_edge_count): found {degenerate_edge_count} degenerate edges ({degenerate_edge_ids[:5]})."
        )

    # 8. clipped_edge_count == 0 (len(notes) == 400 without sentence-ending punctuation)
    clipped_edge_ids = [
        e.id
        for e in hyper_obj.edges.values()
        if len(e.notes or "") == 400 and (e.notes or "")[-1:] not in (".", "!", "?")
    ]
    clipped_edge_count = len(clipped_edge_ids)
    if clipped_edge_count != 0:
        failures.append(
            f"Gate 8 (clipped_edge_count): found {clipped_edge_count} 400-char clipped edges ({clipped_edge_ids[:5]})."
        )

    # 9. doc_coverage_2plus >= 0.95 (exports deficient_doc_ids)
    doc_edge_counts: Dict[str, int] = {did: 0 for did in expected_ids}
    for e in hyper_obj.edges.values():
        for did in resolve_edge_doc_ids(e, expected_set):
            if did in doc_edge_counts:
                doc_edge_counts[did] += 1
    deficient_doc_ids = [did for did in expected_ids if doc_edge_counts.get(did, 0) < 2]
    doc_coverage_2plus = (
        ((n_docs - len(deficient_doc_ids)) / float(n_docs)) if n_docs > 0 else 1.0
    )
    if n_docs > 0 and doc_coverage_2plus < 0.95:
        failures.append(
            f"Gate 9 (doc_coverage_2plus): coverage={doc_coverage_2plus:.3f} < 0.95 (deficient={deficient_doc_ids[:10]})."
        )

    # 10. invalid_crt_edge_count == 0 and non_prime_node_count == 0
    non_prime_node_ids = [
        nid for nid, node in hyper_obj.nodes.items()
        if not _is_prime(node.prime_label)  # type: ignore[arg-type]
    ]
    non_prime_node_count = len(non_prime_node_ids)
    crt_encoder = CRTCongruenceEncoder(DEFAULT_CRT_MODULI)
    invalid_crt_edge_ids: List[str] = []
    for e in hyper_obj.edges.values():
        if e.crt_key is None or isinstance(e.crt_key, bool) or not isinstance(e.crt_key, int):
            invalid_crt_edge_ids.append(e.id)
            continue
        if e.crt_key < 0 or e.crt_key >= crt_encoder.total_modulus:
            invalid_crt_edge_ids.append(e.id)
            continue
        sigma_m, dec_lf_id, dec_arity, dec_tier = crt_encoder.decode(e.crt_key)
        exp_lf = int(e.lf_id or 0) % crt_encoder.moduli[1]
        exp_arity = int(e.cardinality) % crt_encoder.moduli[2]
        exp_tier = int(e.tier or 0) % crt_encoder.moduli[3]
        if (dec_lf_id, dec_arity, dec_tier) != (exp_lf, exp_arity, exp_tier):
            invalid_crt_edge_ids.append(e.id)
            continue
        if all(
            nid in hyper_obj.nodes and isinstance(hyper_obj.nodes[nid].prime_label, int)
            for nid in e.nodes
        ):
            exp_sigma = 1
            for nid in e.nodes:
                exp_sigma = (exp_sigma * int(hyper_obj.nodes[nid].prime_label)) % crt_encoder.moduli[0]  # type: ignore[arg-type]
            if sigma_m != exp_sigma:
                invalid_crt_edge_ids.append(e.id)

    invalid_crt_edge_count = len(invalid_crt_edge_ids)
    if non_prime_node_count != 0 or invalid_crt_edge_count != 0:
        failures.append(
            f"Gate 10 (CRT & prime integrity): non_prime_node_count={non_prime_node_count}, "
            f"invalid_crt_edge_count={invalid_crt_edge_count}."
        )

    # 11. leaked_long_answer_ids == [] and header_leaked_edge_count == 0
    header_leaked_edge_ids = [
        e.id for e in hyper_obj.edges.values()
        if _HEADER_LEAK_RE.search(e.notes or "")
    ]
    header_leaked_edge_count = len(header_leaked_edge_ids)

    leaked_long_answer_ids: List[str] = []
    if long_answers:
        compiled_corpus_parts: List[str] = [e.notes or "" for e in hyper_obj.edges.values()]
        for node in hyper_obj.nodes.values():
            if isinstance(node.attributes, dict):
                for v in node.attributes.values():
                    if isinstance(v, str):
                        compiled_corpus_parts.append(v)
        compiled_blob = re.sub(r"\s+", " ", " ".join(compiled_corpus_parts).lower())

        if isinstance(long_answers, dict):
            la_items = list(long_answers.items())
        else:
            la_items = [(str(i), txt) for i, txt in enumerate(long_answers)]

        for la_id, la_txt in la_items:
            if not la_txt or not str(la_txt).strip():
                continue
            norm_la = re.sub(r"\s+", " ", str(la_txt).strip().lower())
            probe = norm_la[:120] if len(norm_la) >= 120 else norm_la
            if len(probe) >= 30 and probe in compiled_blob:
                leaked_long_answer_ids.append(str(la_id))

    if leaked_long_answer_ids or header_leaked_edge_count != 0:
        failures.append(
            f"Gate 11 (leakage): leaked_long_answer_ids={leaked_long_answer_ids}, "
            f"header_leaked_edge_count={header_leaked_edge_count}."
        )

    report: Dict[str, Any] = {
        "passed": len(failures) == 0,
        "n_docs": n_docs,
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "edge_density": round(edge_density, 4),
        "heuristic_edge_count": heuristic_edge_count,
        "junk_nodes": junk_nodes,
        "max_degree": max_degree,
        "max_allowed_degree": max_allowed_degree,
        "dangling_ref_count": dangling_ref_count,
        "orphan_fraction": round(orphan_fraction, 4),
        "degenerate_edge_count": degenerate_edge_count,
        "clipped_edge_count": clipped_edge_count,
        "doc_coverage_2plus": round(doc_coverage_2plus, 4),
        "deficient_doc_ids": deficient_doc_ids,
        "invalid_crt_edge_count": invalid_crt_edge_count,
        "non_prime_node_count": non_prime_node_count,
        "leaked_long_answer_ids": leaked_long_answer_ids,
        "header_leaked_edge_count": header_leaked_edge_count,
        "failures": failures,
    }
    if strict and failures:
        raise AssertionError(
            "Deterministic Hyperontology Audit failed:\n  - " + "\n  - ".join(failures)
        )
    return report
