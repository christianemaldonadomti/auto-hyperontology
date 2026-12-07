# Auto-Hyperontology (`Hyper-RAG` v0.4.0)

[![PyPI version](https://img.shields.io/badge/pypi-v0.4.0-blue.svg)](https://pypi.org/project/auto-hyperontology/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Author](https://img.shields.io/badge/Author-christianemaldonadomti-orange.svg)](https://github.com/christianemaldonadomti)

> **Universal $n$-ary Mathematical Hyperontology RAG, Proto-AGI v4.0 Forensic Reasoning (`[THINK]`/`[REF]`/`[NAT]`), and OEIS A320228 Ordinal-Cardinal Mixing for Local LLMs (Ollama).**  
> Developed by [Dr. Christian Efraín Maldonado-Sifuentes](https://github.com/christianemaldonadomti) (CIC-IPN / SECIHTI / TRAI-L).

---

## 🚀 Live Evaluation Benchmark (PubMedQA: `Hyper-RAG` vs. `Okapi BM25 Flat RAG`)

Recent live evaluation over real biomedical articles from **Hugging Face `qiaojin/PubMedQA`** (`pqa_labeled`) demonstrates the decisive quality and grounding advantages of compiling knowledge into an $n$-ary hypergraph ontology $H = (X, E)$ compared to standard chunk-based retrieval:

```
===================================================================================================
MÉTRICA                                      | Flat Text RAG (BM25) | Hyper-RAG v4.0 (Ours) | Ganancia
---------------------------------------------------------------------------------------------------
Faithfulness (Soporte Factual de Claims) ↑  |        70.3%         |        81.1%          |  +10.8%
Tokens no Fundamentados (Alucinación) ↓     |        29.7%         |        18.9%          |  -10.8% (36% menos alucinación)
Recall de Conceptos Clave (Ground-Truth) ↑   |        39.9%         |        51.9%          |  +12.0%
===================================================================================================
```

> **⚡ Optimization Roadmap Note on Prompt Token Footprint:**  
> In the current Proto-AGI v4.0 forensic release, the initial expansion stage serializes the complete neighborhood subgraph (`CURRENT GRAPH SLICE`) containing rich node attributes, edge constraints, and provenance notes into the prompt (~5,000 prompt tokens on multi-document slices vs. ~456 tokens for 3 isolated BM25 text chunks).  
> **We are currently actively developing a topological compression phase to drastically reduce prompt token overhead** by combining:
> 1. Dynamic cardinality thresholding to prune peripheral node attributes before prompt generation.
> 2. Compressing multi-hop slices through Chinese Remainder Theorem (CRT) coprime remainder indexing.
> 3. Prime Stride Sparse Attention projections to achieve sub-linear prompt token footprints without sacrificing the +10.8% faithfulness gain.

---

## Core Architecture (Proto-AGI v4.0 Forensic + OEIS A320228)

1. **Rich Node & $n$-ary Hyperedge Schema (`biol1.json` compatible):**
   * **Nodes:** `id`, `name`, `categories`, `labels`, and rich `attributes` preserving all definitions, quantitative findings, mechanisms, and examples.
   * **Hyperedges:** `id`, `type`, `relation`, `connects`, `constraints`, and detailed `notes`.
2. **Semantic Bridge:** Extracts 3 core English domain nouns via the LLM to bridge natural-language and multilingual queries directly into the ontology namespace.
3. **1-Hop Neighborhood Subgraph Expansion + $F_{OC}$ Ordinal-Cardinal Mixing:**
   $$R_{score}(H_e) = \alpha \cdot \text{Sim}(Q, H_e) + \beta \cdot \text{PrimeWeight}(|H_e|) \cdot \frac{1}{\text{Pos}(H_e)}$$
   Loads all connected neighbor nodes and serializes the complete `CURRENT GRAPH SLICE` JSON.
4. **Structured ReAct Forensic Output:** Generates `[THINK]` (internal topological trace), `[REF]` (technical explanation citing `[node_id]` and `[edge_id]`), and `[NAT]` (fluid natural language synthesis).

---

## Installation & Configuration

```bash
pip install auto-hyperontology
```

To configure private local or remote Ollama endpoints without exposing credentials in code, copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

And set your variables:
```bash
OLLAMA_ENDPOINT=http://localhost:11434
OLLAMA_EXTRACTION_MODEL=llama3.2:3b
OLLAMA_REASONING_MODEL=llama3.2:3b
```

---

## Academic Citations

```bibtex
@article{maldonado2025systemic,
  title={Systemic Knowledge Compilation: Operationalizing n-ary Hypergraphs for Local LLM Reasoning},
  author={Maldonado-Sifuentes, Christian Efra{\'\i}n and Sol{\'\i}s-Gamboa, Samuel and Vargas-Santiago, Mariano and Heras-Sanchez, Maria del Carmen and Lechuga-Gutierrez, Luis},
  journal={POLIBITS},
  volume={67},
  number={1},
  pages={27--32},
  year={2025}
}

@article{maldonado2025ordinal,
  title={Ordinal-Cardinal Mixing in Hyperontology Construction: A Theoretic Framework for Optimizing Large-to-Small LLM Knowledge Distillation and Adaptive Retrieval via OEIS A320228 Dynamics},
  author={Maldonado-Sifuentes, Christian Efra{\'\i}n},
  journal={Center for Computing Research (CIC-IPN)},
  year={2025}
}
```


---

## Branch `feat/4layer-mtt-kolesnikova` (v0.5.0) — 4-Layer Neurosymbolic Architecture

This alternate branch extends `auto-hyperontology` (v0.4.0) with the **4-Layer Neurosymbolic Hyperontology Architecture** developed in collaboration with the CIC-IPN computational linguistics line (Kolesnikova, Sidorov, Gelbukh & Batyrshin), strictly enforcing the **Orthogonality Invariant** across four partitioned subspaces:

1. **Layer 1 ($\Pi_{\text{syn}}$ — Surface Syntactic-Semantic)**:
   - Dependency-inspired **syntactic n-grams (sn-grams)** serialized in Sidorov's bifurcated bracket-and-comma metalanguage $\mu(\tau)$ (`extract_sngrams`).
   - **Soft Cosine Similarity** (Gelbukh & Batyrshin) over a symmetric Positive Semi-Definite (PSD) feature similarity matrix $S$ built via normalized Gram projection (`build_psd_similarity_matrix`, `soft_cosine_similarity`). Collapses to standard cosine when $S = I$.
2. **Layer 2 ($\Pi_{\text{lf}}$ — Meaning-Text Theory Lexical Functions)**:
   - Complete catalog of **65 Simple Standard Mel'čuk Lexical Functions** (`MELCUK_LEXICAL_FUNCTIONS`, IDs `1..65`, plus `0 = Neutral`).
   - Deterministic **support-verb promotion** (`Oper1`, `Oper2`, `Func0`, `Labor12` in English & Spanish), **operator tagging** (`CausFunc0`, `LiquFunc0`, `Incep`, `Cont`, `Fin`, `Fact0`, `AntiFact0`, `Manif`, `Instr`, `Propt`), **intensity modifiers** (`Magn`, `AntiMagn`, `Plus`, `Minus`, `Ver`, `AntiVer`, `Bon`, `AntiBon`), and automatic **symbolic bypass** for SMILES/equations/tabular inputs (`LexicalFunctionCanonicalizer`).
3. **Layer 3 ($\Pi_{\text{ord/card}}$ — Ordinal-Cardinal Hyperedges & Canonical Merging)**:
   - Extended `HyperEdge` schema storing `lf_operator`, `lf_id`, `lf_modifiers`, `ordinal_slots`, `tier`, `sngrams`, and `crt_key` while remaining 100% backwards-compatible with `biol1.json` / v0.4.0.
   - `Hyperontology.canonical_merge_edges(tau_merge=0.72)` merges near-duplicate hyperedges only when participant slots align, LF polarity classes are compatible (`lf_classes_compatible`), and Layer 1 Soft Cosine $\ge \tau_{\text{merge}}$.
4. **Layer 4 ($\Pi_{\text{arith}}$ — CRT Congruence Keys & Prime-Jump Retrieval)**:
   - Lossless Chinese Remainder Theorem encoder (`CRTCongruenceEncoder`) over pairwise-coprime moduli `(997, 97, 31, 13)` packing `(sigma_mod, lf_id, arity, tier)`.
   - `prime_jump_traverse` with coprime prime stride $\Delta_s = p_s$.
   - Normalized retrieval scoring $R_\lambda$ (`schedule_normalized_retrieval`), greedy token-budgeted edge selection (`select_under_token_budget`), and peripheral node attribute pruning (`compact=True`).

### Dual-Branch PubMedQA Comparison Notebook
Run `notebooks/Auto_Hyperontology_Colab_Branch_Comparison.ipynb` in Google Colab to compile and benchmark hyperontologies from both `main` (v0.4.0) and `feat/4layer-mtt-kolesnikova` (v0.5.0) against Flat BM25 RAG on `qiaojin/PubMedQA`, saving full logs, CSVs, hyperontology JSONs, and plots to Google Drive.
