"""
Auto-Hyperontology v0.6.4 — Open-Domain Semantic Entity Canonicalization
& Dense-Assisted 2-Hop Bridge Retrieval
========================================================================
Addresses the open-domain entity fragmentation bottleneck identified when
compiling encyclopedic corpora (e.g., HotpotQA / 2WikiMultiHopQA) lacking
standardized biomedical terminology:

  1. `SemanticEntityCanonicalizer`:
       - Step 1: Lexical & article-title anchor canonicalization across docs
         (normalizes surface names, aliases, labels, and extracts doc titles
         from headers or `doc_<slug>_<hash>` IDs).
       - Step 2: Cross-document semantic embedding alias merging via union-find
         connected components (`cosine >= cosine_threshold`), unioning domains,
         categories, labels, aliases, attributes, and provenance.
       - Step 3: Lossless hyperedge incidence rewrite (deduplicating node IDs,
         preserving `cardinality >= 2`, dropping only edges that collapse to
         `< 2` distinct nodes), full `node_to_edges` / `boundary_nodes` /
         `connectivity_degree` rebuild, and `TopologicalIndexer(hyper)` re-index.

  2. `DenseAssistedHyperOnto2HopRetriever`:
       - Anchors Hop-1 using Dense + BM25 Reciprocal Rank Fusion (RRF),
         traverses canonicalized cross-document bridge nodes & n-ary
         hyperedges to promote the strongest Hop-2 bridge document alongside
         compact proof-carrying hyperedges, and returns up to `max_docs=3`
         (strict budget parity with `Plaintext_Dense_Top3` and
         `Hybrid_BM25_Dense_RRF_Top3`) while preserving the OOS refusal gate.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from auto_hyperontology.core import HyperEdge, HyperNode, Hyperontology
from auto_hyperontology.general_domain_benchmark import (
    DenseEmbeddingIndex,
    _l2_normalize,
    offline_sngram_dense_embed_fn,
)
from auto_hyperontology.navigator import _BM25Index
from auto_hyperontology.topology import TopologicalIndexer


_TITLE_STOP_TOKENS: Set[str] = {
    "a", "an", "the", "of", "in", "on", "at", "for", "with", "by", "from", "and", "or",
}
_GENERIC_SINGLE_TOKENS: Set[str] = {
    "american", "british", "english", "french", "german", "chinese", "japanese",
    "film", "movie", "song", "album", "book", "novel", "series", "show", "band",
    "actor", "actress", "singer", "director", "writer", "author", "politician",
    "player", "coach", "city", "town", "village", "county", "state", "country",
    "university", "college", "school", "company", "organization", "team", "club",
    "year", "date", "time", "number", "name", "title", "person", "place", "event",
    "new", "old", "first", "second", "third", "united", "states", "national", "world",
}


def _norm_surface(text: str) -> str:
    """Normalize an entity name or title for deterministic cross-doc matching."""
    cleaned = str(text or "").strip().lower()
    # Strip trailing Wikipedia disambiguation parentheticals, e.g., " (1945 film)"
    cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _title_in_query(title_norm: str, q_norm: str) -> bool:
    """Return True if a canonical normalized document title appears as whole words in the query."""
    if not title_norm or len(title_norm) < 4:
        return False
    return re.search(rf"\b{re.escape(title_norm)}\b", q_norm) is not None


def _extract_doc_title(doc_id: str, text: str) -> str:
    """Infer canonical article title from text header or doc_<slug>_<hex> ID."""
    raw_text = str(text or "").strip()
    if raw_text:
        first_line = raw_text.splitlines()[0].strip()
        m = re.match(r"^(?:title|article|document)\s*:\s*(.+)$", first_line, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()
        if ":" in first_line and len(first_line.split(":", 1)[0]) <= 80:
            prefix = first_line.split(":", 1)[0].strip()
            if prefix and not prefix.lower().startswith(("http", "note", "abstract", "summary")):
                return prefix
    # Fallback: doc_kiss_and_tell_1945_film_ab12cd -> kiss and tell 1945 film
    stem = str(doc_id or "").strip()
    stem = re.sub(r"^doc_", "", stem)
    stem = re.sub(r"_[0-9a-f]{6,}$", "", stem)
    return stem.replace("_", " ").strip()


def _content_tokens(text: str) -> List[str]:
    norm = _norm_surface(text)
    return [t for t in norm.split() if len(t) >= 2 and t not in _TITLE_STOP_TOKENS]


class _UnionFind:
    def __init__(self, items: Sequence[str]):
        self.parent: Dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str, prefer_fn: Optional[Callable[[str, str], str]] = None) -> str:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if prefer_fn is not None:
            keep = prefer_fn(ra, rb)
            drop = rb if keep == ra else ra
        else:
            keep, drop = (ra, rb) if ra <= rb else (rb, ra)
        self.parent[drop] = keep
        return keep


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def _cross_doc_bridge_count(hyper: Hyperontology) -> int:
    return sum(1 for n in hyper.nodes.values() if len(set(n.domains or [])) >= 2)


def _node_doc_ids(edge: HyperEdge) -> Set[str]:
    docs: Set[str] = set()
    for d in (edge.domain_scope or []):
        if d:
            docs.add(str(d))
    if isinstance(edge.provenance, dict) and edge.provenance.get("doc_id"):
        docs.add(str(edge.provenance["doc_id"]))
    return docs


def _merge_node_into(target: HyperNode, source: HyperNode) -> None:
    for d in (source.domains or []):
        if d not in target.domains:
            target.domains.append(d)
    for c in (source.categories or []):
        if c not in target.categories:
            target.categories.append(c)
    for lbl in (source.labels or []):
        if lbl not in target.labels:
            target.labels.append(lbl)
    for alias in (source.aliases or []):
        if alias not in target.aliases:
            target.aliases.append(alias)
    if source.name and source.name != target.name and source.name not in target.aliases:
        target.aliases.append(source.name)
    if isinstance(source.attributes, dict):
        for k, v in source.attributes.items():
            target.attributes.setdefault(k, v)
    if isinstance(source.provenance, list):
        for p in source.provenance:
            if p not in target.provenance:
                target.provenance.append(p)


class SemanticEntityCanonicalizer:
    """
    Open-domain cross-document entity canonicalizer for Auto-Hyperontology v0.6.4.

    Performs:
      1. Article-title anchor linking & normalized exact-surface merging across docs.
      2. Semantic embedding cosine alias merging across distinct documents.
      3. Lossless hyperedge incidence rewrite + full `TopologicalIndexer` re-indexing.
    """

    def __init__(
        self,
        embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None,
        cosine_threshold: float = 0.86,
        min_surface_chars: int = 3,
        max_cluster_size: int = 25,
    ):
        self.embed_fn = embed_fn or offline_sngram_dense_embed_fn
        self.cosine_threshold = float(cosine_threshold)
        self.min_surface_chars = max(2, int(min_surface_chars))
        self.max_cluster_size = max(2, int(max_cluster_size))

    def _is_mergeable_surface(self, norm: str) -> bool:
        if len(norm) < self.min_surface_chars:
            return False
        toks = norm.split()
        if len(toks) == 1 and toks[0] in _GENERIC_SINGLE_TOKENS:
            return False
        if norm.isdigit():
            return False
        return True

    def _link_title_anchors(
        self,
        hyper: Hyperontology,
        doc_texts: Dict[str, str],
    ) -> int:
        """Annotate nodes with matching article doc_ids when a node uniquely names a doc title."""
        title_to_docs: Dict[str, List[str]] = {}
        for did, text in (doc_texts or {}).items():
            title = _extract_doc_title(did, text)
            norm = _norm_surface(title)
            if self._is_mergeable_surface(norm):
                title_to_docs.setdefault(norm, []).append(did)

        linked = 0
        for node in hyper.nodes.values():
            surfaces = {
                _norm_surface(node.name),
                _norm_surface(node.id.replace("_", " ")),
            }
            for surf in surfaces:
                if not self._is_mergeable_surface(surf):
                    continue
                matched_docs = title_to_docs.get(surf)
                if matched_docs and len(matched_docs) <= 3:
                    for did in matched_docs:
                        if did not in node.domains:
                            node.domains.append(did)
                            linked += 1
        return linked

    def canonicalize(
        self,
        hyper: Hyperontology,
        doc_texts: Optional[Dict[str, str]] = None,
        node_vectors: Optional[Dict[str, List[float]]] = None,
        reindex: bool = True,
    ) -> Dict[str, Any]:
        """Canonicalize `hyper` in place and return bridge-density summary metrics."""
        nodes_before = len(hyper.nodes)
        edges_before = len(hyper.edges)
        bridges_before = _cross_doc_bridge_count(hyper)
        doc_texts = doc_texts or {}

        if nodes_before == 0:
            return {
                "nodes_before": 0,
                "nodes_after": 0,
                "edges_before": edges_before,
                "edges_after": edges_before,
                "edges_dropped_degenerate": 0,
                "merges_performed": 0,
                "lexical_merges": 0,
                "semantic_merges": 0,
                "title_anchors_linked": 0,
                "cross_doc_bridge_nodes_before": 0,
                "cross_doc_bridge_nodes_after": 0,
            }

        # Step 1a: Link nodes to article titles (strengthens cross-doc provenance before merging)
        title_anchors_linked = self._link_title_anchors(hyper, doc_texts)

        node_ids = sorted(hyper.nodes.keys())
        uf = _UnionFind(node_ids)

        def _prefer(a: str, b: str) -> str:
            na, nb = hyper.nodes[a], hyper.nodes[b]
            score_a = (len(set(na.domains or [])), na.connectivity_degree, -len(a), a)
            score_b = (len(set(nb.domains or [])), nb.connectivity_degree, -len(b), b)
            return a if score_a >= score_b else b

        # Step 1b: Normalized exact-surface lexical merging across distinct documents
        # Uses only canonical node.name and node.id (excluding noisy type-descriptor aliases).
        surface_buckets: Dict[str, List[str]] = {}
        for nid in node_ids:
            node = hyper.nodes[nid]
            surfaces = {
                _norm_surface(node.name),
                _norm_surface(node.id.replace("_", " ")),
            }
            for surf in surfaces:
                if self._is_mergeable_surface(surf):
                    surface_buckets.setdefault(surf, []).append(nid)

        lexical_merges = 0
        for surf, bucket in sorted(surface_buckets.items()):
            uniq = sorted(set(bucket))
            if len(uniq) < 2 or len(uniq) > self.max_cluster_size:
                continue
            anchor = uniq[0]
            for other in uniq[1:]:
                dom_a = set(hyper.nodes[uf.find(anchor)].domains or [])
                dom_b = set(hyper.nodes[uf.find(other)].domains or [])
                if dom_a and dom_b and dom_a != dom_b and uf.find(anchor) != uf.find(other):
                    uf.union(anchor, other, prefer_fn=_prefer)
                    lexical_merges += 1
                elif not dom_a or not dom_b:
                    if uf.find(anchor) != uf.find(other):
                        uf.union(anchor, other, prefer_fn=_prefer)
                        lexical_merges += 1

        # Step 2: Semantic embedding cosine alias merging across distinct documents
        # Only embed canonical representatives not yet collapsed
        rep_ids = sorted({uf.find(nid) for nid in node_ids})
        rep_texts: Dict[str, str] = {}
        for nid in rep_ids:
            n = hyper.nodes[nid]
            label_str = " ".join(str(x) for x in (n.labels or [])[:3])
            rep_texts[nid] = f"{n.name} {label_str}".strip() or nid

        if node_vectors is not None:
            vecs = {
                nid: _l2_normalize(node_vectors[nid])
                for nid in rep_ids
                if nid in node_vectors and node_vectors[nid]
            }
            missing = [nid for nid in rep_ids if nid not in vecs]
            if missing:
                raw = self.embed_fn([rep_texts[nid] for nid in missing])
                for nid, v in zip(missing, raw):
                    vecs[nid] = _l2_normalize(v)
        else:
            raw = self.embed_fn([rep_texts[nid] for nid in rep_ids])
            vecs = {nid: _l2_normalize(v) for nid, v in zip(rep_ids, raw)}

        # Precompute component sizes and domain sets to prevent giant chain merges
        comp_sizes: Counter[str] = Counter(uf.find(nid) for nid in node_ids)
        semantic_merges = 0
        rep_domains: Dict[str, Set[str]] = {
            nid: set(hyper.nodes[nid].domains or []) for nid in rep_ids
        }
        rep_tokens: Dict[str, Set[str]] = {
            nid: set(_content_tokens(hyper.nodes[nid].name)) for nid in rep_ids
        }

        for i in range(len(rep_ids)):
            a = rep_ids[i]
            ra = uf.find(a)
            va = vecs.get(a)
            if not va:
                continue
            dom_a = rep_domains.get(a, set())
            toks_a = rep_tokens.get(a, set())
            if not toks_a:
                continue
            for j in range(i + 1, len(rep_ids)):
                b = rep_ids[j]
                rb = uf.find(b)
                if ra == rb:
                    continue
                if comp_sizes[ra] + comp_sizes[rb] > self.max_cluster_size:
                    continue
                dom_b = rep_domains.get(b, set())
                # Only merge across distinct documents to preserve fine-grained intra-doc relations
                if dom_a and dom_b and dom_a.issubset(dom_b) and dom_b.issubset(dom_a):
                    continue
                toks_b = rep_tokens.get(b, set())
                if not toks_b:
                    continue
                # Guard against unrelated short acronyms/numbers matching via embedding geometry
                norm_a = _norm_surface(hyper.nodes[a].name)
                norm_b = _norm_surface(hyper.nodes[b].name)
                if not (self._is_mergeable_surface(norm_a) and self._is_mergeable_surface(norm_b)):
                    continue
                # Require at least minimal lexical overlap or high semantic cosine (>= thresh + 0.04)
                sim = _dot(va, vecs.get(b, ()))
                has_tok_overlap = bool(toks_a & toks_b)
                if sim >= self.cosine_threshold and (has_tok_overlap or sim >= min(0.98, self.cosine_threshold + 0.04)):
                    new_root = uf.union(ra, rb, prefer_fn=_prefer)
                    old_root = rb if new_root == ra else ra
                    comp_sizes[new_root] += comp_sizes.pop(old_root, 0)
                    ra = new_root
                    semantic_merges += 1

        # Step 3: Materialize node merges and rewrite hyperedges losslessly
        id_map: Dict[str, str] = {nid: uf.find(nid) for nid in node_ids}
        merges_performed = sum(1 for src, dst in id_map.items() if src != dst)

        if merges_performed > 0:
            new_nodes: Dict[str, HyperNode] = {}
            for nid in node_ids:
                if id_map[nid] == nid:
                    new_nodes[nid] = hyper.nodes[nid]
            for nid in node_ids:
                rep = id_map[nid]
                if rep != nid:
                    _merge_node_into(new_nodes[rep], hyper.nodes[nid])

            new_edges: Dict[str, HyperEdge] = {}
            edges_dropped = 0
            for eid, edge in hyper.edges.items():
                remapped: List[str] = []
                seen_n: Set[str] = set()
                new_roles: Dict[str, str] = {}
                new_weights: Dict[str, float] = {}
                for orig_n in edge.nodes:
                    canon_n = id_map.get(orig_n, orig_n)
                    if canon_n not in new_nodes:
                        continue
                    if canon_n not in seen_n:
                        seen_n.add(canon_n)
                        remapped.append(canon_n)
                    if isinstance(edge.roles, dict) and orig_n in edge.roles:
                        new_roles.setdefault(canon_n, edge.roles[orig_n])
                    if isinstance(edge.node_weights, dict) and orig_n in edge.node_weights:
                        new_weights[canon_n] = max(new_weights.get(canon_n, 0.0), float(edge.node_weights[orig_n]))

                if len(remapped) < 2:
                    edges_dropped += 1
                    continue

                edge.nodes = remapped
                edge.roles = new_roles
                edge.node_weights = new_weights
                edge.ordinal_slots = [
                    (idx + 1, nid, float(new_weights.get(nid, round(1.0 / len(remapped), 4))))
                    for idx, nid in enumerate(remapped)
                ]
                new_edges[eid] = edge

            hyper.nodes = new_nodes
            hyper.edges = new_edges
        else:
            edges_dropped = 0

        # Rebuild incidence map, degrees, and boundary node set cleanly
        hyper.node_to_edges = {}
        for eid, edge in hyper.edges.items():
            for nid in edge.nodes:
                if nid in hyper.nodes:
                    hyper.node_to_edges.setdefault(nid, set()).add(eid)
        hyper.boundary_nodes = set()
        for nid, node in hyper.nodes.items():
            node.connectivity_degree = len(hyper.node_to_edges.get(nid, set()))
            if len(set(node.domains or [])) >= 2:
                hyper.boundary_nodes.add(nid)

        if reindex:
            TopologicalIndexer(hyper)

        return {
            "nodes_before": nodes_before,
            "nodes_after": len(hyper.nodes),
            "edges_before": edges_before,
            "edges_after": len(hyper.edges),
            "edges_dropped_degenerate": edges_dropped,
            "merges_performed": merges_performed,
            "lexical_merges": lexical_merges,
            "semantic_merges": semantic_merges,
            "title_anchors_linked": title_anchors_linked,
            "cross_doc_bridge_nodes_before": bridges_before,
            "cross_doc_bridge_nodes_after": _cross_doc_bridge_count(hyper),
        }


class DenseAssistedHyperOnto2HopRetriever:
    """
    Open-domain v0.6.4 retriever combining Dense + BM25 RRF Hop-1 anchoring
    with canonicalized n-ary hypergraph 2-hop bridge promotion under strict
    `max_docs=3` budget parity with `Plaintext_Dense_Top3` and
    `Hybrid_BM25_Dense_RRF_Top3`.
    """

    def __init__(
        self,
        hyper: Hyperontology,
        doc_texts: Dict[str, str],
        dense_index: Optional[DenseEmbeddingIndex] = None,
        tau_bm25: float = 0.0,
        max_docs: int = 3,
        max_bridge_edges: int = 4,
        hop1_pool_k: int = 2,
        rrf_pool_k: int = 6,
    ):
        self.hyper = hyper
        self.doc_texts = {str(k): str(v) for k, v in (doc_texts or {}).items()}
        self.bm25 = _BM25Index(self.doc_texts)
        self.dense_index = dense_index or DenseEmbeddingIndex(self.doc_texts, backend="offline")
        self.tau_bm25 = float(tau_bm25)
        self.max_docs = max(1, int(max_docs))
        self.max_bridge_edges = max(1, int(max_bridge_edges))
        self.hop1_pool_k = max(1, int(hop1_pool_k))
        self.rrf_pool_k = max(self.max_docs, int(rrf_pool_k))

        # Precompute doc -> incident edges & doc -> canonical node IDs
        self.doc_to_edges: Dict[str, List[HyperEdge]] = {}
        self.doc_to_nodes: Dict[str, Set[str]] = {}
        for edge in self.hyper.edges.values():
            for did in _node_doc_ids(edge):
                if did in self.doc_texts:
                    self.doc_to_edges.setdefault(did, []).append(edge)
                    self.doc_to_nodes.setdefault(did, set()).update(edge.nodes)
        for nid, node in self.hyper.nodes.items():
            for did in (node.domains or []):
                if did in self.doc_texts:
                    self.doc_to_nodes.setdefault(str(did), set()).add(nid)

        # IDF weighting over canonical nodes (rewards rare bridge entities over generic hubs)
        n_docs = max(1, len(self.doc_texts))
        df: Counter[str] = Counter()
        for nodes in self.doc_to_nodes.values():
            for nid in nodes:
                df[nid] += 1
        self.node_idf: Dict[str, float] = {
            nid: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0 for nid, count in df.items()
        }

        # Precompute doc -> title tokens for implicit Hop-2 entity-to-title bridge linking
        self.doc_title_norms: Dict[str, str] = {
            did: _norm_surface(_extract_doc_title(did, text))
            for did, text in self.doc_texts.items()
        }
        self.title_to_doc: Dict[str, List[str]] = {}
        for did, norm in self.doc_title_norms.items():
            if len(norm) >= 3 and norm not in _GENERIC_SINGLE_TOKENS:
                self.title_to_doc.setdefault(norm, []).append(did)

    def _find_hop2_candidates(
        self,
        seed_docs: Sequence[str],
        rrf_scores: Dict[str, float],
        dense_scores: Dict[str, float],
    ) -> Tuple[List[Tuple[str, float]], List[HyperEdge]]:
        seed_set = set(seed_docs)
        hop2_scores: Dict[str, float] = {}
        bridge_edges: List[Tuple[float, HyperEdge]] = []
        seen_edge_ids: Set[str] = set()

        for s_did in seed_docs:
            s_nodes = self.doc_to_nodes.get(s_did, set())
            for nid in s_nodes:
                node = self.hyper.get_node(nid)
                if node is None:
                    continue
                idf = self.node_idf.get(nid, 1.0)
                # Direct canonical cross-doc bridge
                neighbor_docs: Set[str] = {str(d) for d in (node.domains or []) if str(d) in self.doc_texts}
                for e in self.hyper.get_incident_edges(nid):
                    neighbor_docs.update(d for d in _node_doc_ids(e) if d in self.doc_texts)
                # Implicit entity -> Wikipedia title bridge (canonical name/id only)
                for surf in (
                    _norm_surface(node.name),
                    _norm_surface(node.id.replace("_", " ")),
                ):
                    for t_did in self.title_to_doc.get(surf, ()):
                        neighbor_docs.add(t_did)

                if len(neighbor_docs) > 15:
                    # Suppress noisy ultra-hubs
                    continue

                for n_did in neighbor_docs:
                    if n_did == s_did:
                        continue
                    graph_sig = idf * (1.0 / math.sqrt(max(1, len(neighbor_docs) - 1)))
                    rrf_sig = 30.0 * rrf_scores.get(n_did, 0.0)
                    dense_sig = 1.5 * max(0.0, dense_scores.get(n_did, 0.0))
                    # Record proof-carrying bridge edges for any cross-doc link (including intra-seed pairs)
                    for e in self.hyper.get_incident_edges(nid):
                        if e.id not in seen_edge_ids and (n_did in _node_doc_ids(e) or s_did in _node_doc_ids(e)):
                            seen_edge_ids.add(e.id)
                            bridge_edges.append((graph_sig + rrf_sig, e))
                    if n_did in seed_set:
                        continue
                    # Combine IDF graph bridge signal with RRF & dense relevance for new Hop-2 promotion
                    hop2_scores[n_did] = hop2_scores.get(n_did, 0.0) + graph_sig + 0.15 * (rrf_sig + dense_sig)

        # Also boost remaining RRF pool candidates that share title/entity mention with seed docs
        for cand_did in rrf_scores.keys():
            if cand_did in seed_set:
                continue
            cand_norm = self.doc_title_norms.get(cand_did, "")
            if not cand_norm or len(cand_norm) < 4:
                continue
            for s_did in seed_docs:
                s_text_norm = _norm_surface(self.doc_texts.get(s_did, ""))
                if cand_norm in s_text_norm:
                    hop2_scores[cand_did] = hop2_scores.get(cand_did, 0.0) + 2.0 + 30.0 * rrf_scores.get(cand_did, 0.0)

        ranked_docs = sorted(hop2_scores.items(), key=lambda x: (-x[1], x[0]))
        bridge_edges.sort(key=lambda x: (-x[0], x[1].id))
        return ranked_docs, [e for _, e in bridge_edges[: self.max_bridge_edges]]

    def retrieve(
        self,
        question: str,
        nav_refused: bool = False,
        include_full_docs: bool = True,
    ) -> Dict[str, Any]:
        bm25_50 = self.bm25.rank(question, top_k=min(50, max(1, len(self.doc_texts))))
        top1_bm25 = float(bm25_50[0][1]) if bm25_50 else 0.0

        if nav_refused or (self.tau_bm25 > 0.0 and top1_bm25 < self.tau_bm25):
            return {
                "refused": True,
                "retrieved_doc_ids": [],
                "bridge_edges": [],
                "evidence": "",
                "top1_bm25": top1_bm25,
                "hop1_docs": [],
                "hop2_docs": [],
            }

        dense_50 = self.dense_index.rank(question, top_k=min(50, max(1, len(self.doc_texts))))
        dense_scores = dict(dense_50)
        rrf_k = 60
        rrf_scores: Dict[str, float] = {}
        for rank_idx, (did, _) in enumerate(bm25_50, start=1):
            rrf_scores[did] = rrf_scores.get(did, 0.0) + (1.0 / float(rrf_k + rank_idx))
        for rank_idx, (did, _) in enumerate(dense_50, start=1):
            rrf_scores[did] = rrf_scores.get(did, 0.0) + (1.0 / float(rrf_k + rank_idx))

        rrf_ranked = sorted(rrf_scores.items(), key=lambda x: (-x[1], x[0]))
        rrf_pool = dict(rrf_ranked[: self.rrf_pool_k])

        # Query-coverage-aware Hop-1 anchoring: protect distinct explicitly named entities
        # (e.g. parallel/comparison queries) from eviction by a 2-hop neighbor of Entity A.
        q_norm = _norm_surface(question)
        top_cands = list(dict.fromkeys([d for d, _ in dense_50[:15]] + [d for d, _ in rrf_ranked[:15]]))
        explicit_docs = [
            d for d in top_cands if _title_in_query(self.doc_title_norms.get(d, ""), q_norm)
        ]
        seen_titles: Set[str] = set()
        distinct_explicit: List[str] = []
        for d in sorted(explicit_docs, key=lambda x: -dense_scores.get(x, 0.0)):
            tn = self.doc_title_norms.get(d, "")
            if tn not in seen_titles:
                seen_titles.add(tn)
                distinct_explicit.append(d)

        hop1_docs: List[str] = (
            list(distinct_explicit[:2])
            if distinct_explicit
            else [did for did, _ in rrf_ranked[: self.hop1_pool_k]]
        )
        if len(hop1_docs) < self.hop1_pool_k:
            for did, _ in rrf_ranked:
                if len(hop1_docs) >= self.hop1_pool_k:
                    break
                if did not in hop1_docs:
                    hop1_docs.append(did)

        hop2_ranked, bridge_edges = self._find_hop2_candidates(
            seed_docs=hop1_docs,
            rrf_scores=rrf_pool,
            dense_scores=dense_scores,
        )

        # Assemble up to max_docs (default 3):
        # 1. Anchor up to max(1, max_docs - 1) distinct explicitly mentioned docs.
        # 2. Ensure top-1 RRF anchor is present if room remains.
        # 3. Inject top-1 canonicalized hypergraph bridge doc not already selected.
        # 4. Backfill remaining slot(s) from dense_50, then rrf_ranked.
        selected: List[str] = []
        max_explicit_anchors = max(1, self.max_docs - 1)
        for d in distinct_explicit[:max_explicit_anchors]:
            if d not in selected:
                selected.append(d)
        if rrf_ranked and rrf_ranked[0][0] not in selected and len(selected) < self.max_docs:
            selected.append(rrf_ranked[0][0])
        for cand, _ in hop2_ranked:
            if len(selected) >= self.max_docs:
                break
            if cand not in selected:
                selected.append(cand)
                break
        for d, _ in dense_50:
            if len(selected) >= self.max_docs:
                break
            if d not in selected:
                selected.append(d)
        for did, _ in rrf_ranked:
            if len(selected) >= self.max_docs:
                break
            if did not in selected:
                selected.append(did)

        # Filter bridge edges to those touching at least one selected document (fallback to top edges)
        selected_set = set(selected)
        filtered_edges = [e for e in bridge_edges if _node_doc_ids(e) & selected_set]
        evidence_edges = filtered_edges if filtered_edges else bridge_edges

        # Build proof-carrying evidence block
        sections: List[str] = []
        if evidence_edges:
            edge_lines = [
                f"- [{e.id}] ({e.relation_type}:{e.lf_operator}) {e.relation}: {e.notes}"
                for e in evidence_edges
            ]
            sections.append("[Canonical Bridge Hyperedges]\n" + "\n".join(edge_lines))
        if include_full_docs:
            for did in selected:
                sections.append(f"[Document {did}]\n{self.doc_texts.get(did, '')}".strip())

        return {
            "refused": False,
            "retrieved_doc_ids": selected,
            "bridge_edges": evidence_edges,
            "evidence": "\n\n".join(sections).strip(),
            "top1_bm25": top1_bm25,
            "hop1_docs": hop1_docs,
            "hop2_docs": [d for d, _ in hop2_ranked[:2]],
        }
