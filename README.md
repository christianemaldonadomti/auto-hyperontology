# Auto-Hyperontology (`Hyper-RAG` v0.5.0)

[Release](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fchristianemaldonadomti%2Fauto-hyperontology%2Freleases%2Ftag%2Fv0.5.0)
[](https://arxiv.org/abs/2612.16054)
[License](https://www.google.com/search?q=https%3A%2F%2Fopensource.org%2Flicenses%2FApache-2.0)
[Python 3.9+](https://www.google.com/search?q=https%3A%2F%2Fwww.python.org%2Fdownloads%2F)
[Tests](https://www.google.com/search?q=tests%2Ftest_4layer_mtt.py)

> **A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation (`Hyper-RAG` v0.5.0)**  
> Integrating **Syntactic $n$-Grams**, **PSD Soft Cosine Measure**, **Meaning-Text Theory Lexical Functions**, **Attributed $n$-Ary Hyperedges**, and **Lossless CRT Arithmetic Congruence Indexing** for frozen local LLMs (Ollama).
>
> **Paper:** [arXiv:2612.16054](https://arxiv.org/abs/2612.16054) (`cs.CL` / `cs.AI`)  
> **Authors:** Christian Efraín Maldonado-Sifuentes, Olga Kolesnikova, Grigori Sidorov, Alexander Gelbukh, and Ildar Batyrshin  
> **Affiliations:** CIC-IPN · SECIHTI · TRAI-L (Mexico)

---

## Overview

Retrieval-Augmented Generation (RAG) with local and sovereign language models faces a structural trade-off:
- **Flat lexical chunk retrieval (BM25 / dense chunks)** preserves surface wording on single-document lookup, but loses $n$-ary clinical co-occurrence and degrades on cross-study multi-hop synthesis.
- **Pairwise knowledge graphs** fragment multi-argument clinical mechanisms into disconnected triples and can conflate opposite predicate polarities (e.g., *causes* vs. *prevents*).

`auto-hyperontology v0.5.0` resolves both limitations with a **Four-Layer Neurosymbolic Hyperontology Architecture** governed by a formal **Orthogonality Invariant**.

> **Terminological Note:** Throughout this repository and paper, **"layer"** refers to a **modular symbolic representational tier** (analogous to database indexing strata or network protocol layers)—**not** a neural network layer in the deep-learning sense. The underlying local LLM remains completely frozen and unedited.

&lt;!-- Optional: save the infographic poster to docs/poster_4layer_v05.jpg and uncomment below
&lt;p align=&quot;center&quot;&gt;
  &lt;img src=&quot;docs/poster_4layer_v05.jpg&quot; alt=&quot;Four-Layer Neurosymbolic Hyperontology Architecture Poster&quot; width=&quot;760&quot;&gt;
&lt;/p&gt;
--&gt;

---

## Four-Layer Neurosymbolic Architecture (Orthogonality Invariant)

Every hyperedge $e \in E$ is maintained across four independent, non-interfering coordinate projections ($\Pi_{\mathrm{syn}} \perp \Pi_{\mathrm{lf}} \perp \Pi_{\mathrm{ord/card}} \perp \Pi_{\mathrm{arith}}$) so refining one tier never corrupts another:

1. **Layer 1 ($\Pi_{\mathrm{syn}}$) — Syntactic $n$-Grams & PSD Soft Cosine Measure** (`auto_hyperontology/mtt_layers.py`):
   - Extracts dependency-based **syntactic $n$-grams (sn-grams)** serialized in Sidorov's bifurcated bracket-and-comma metalanguage $\mu(\tau)$ (e.g., `inhibits[metformin,gluconeogenesis]`) via `extract_sngrams`.
   - Builds a guaranteed **Positive Semi-Definite (PSD)** feature similarity matrix $S_{\mathrm{PSD}}$ via normalized Gram projection (`build_psd_similarity_matrix`) and scores matches with the **Gelbukh–Sidorov Soft Cosine Measure** (`soft_cosine_similarity`), collapsing identically to standard cosine when $S = I$.
2. **Layer 2 ($\Pi_{\mathrm{lf}}$) — Meaning-Text Theory Lexical Functions** (`LexicalFunctionCanonicalizer`):
   - Deterministic catalog of **65 Simple Standard Mel'čuk Lexical Functions** (`MELCUK_LEXICAL_FUNCTIONS`, IDs `1..65`, plus `0 = Neutral`).
   - Bilingual English/Spanish **support-verb promotion** (`Oper1`, `Oper2`, `Func0`, `Labor12`), **symbolic-domain bypass** (SMILES, equations, numeric tables), and a hard **clinical polarity guardrail** (`lf_classes_compatible`) that blocks merging opposite operators (`CausFunc0` vs. `LiquFunc0`, `Fact0` vs. `AntiFact0`, `Ver` vs. `AntiVer`, `Bon` vs. `AntiBon`, `Magn` vs. `AntiMagn`, `Incep` vs. `Fin`).
3. **Layer 3 ($\Pi_{\mathrm{ord/card}}$) — Attributed $n$-Ary Hyperedges & Canonical Merging** (`core.py`):
   - Stores rich $n$-ary hyperedges with `lf_operator`, `lf_id`, `lf_modifiers`, `ordinal_slots`, `tier`, `sngrams`, and `crt_key` while remaining **100% backwards-compatible** with `v0.4.0` / `biol1.json` schemas.
   - `Hyperontology.canonical_merge_edges(tau_merge=0.72)` merges near-duplicate hyperedges only when participant overlap $\ge 0.75$, LF polarities are compatible, and PSD Soft Cosine $\ge \tau_{\mathrm{merge}}$.
4. **Layer 4 ($\Pi_{\mathrm{arith}}$) — Lossless CRT Keys, Normalized $R_\lambda$, & Budget Pruning** (`topology.py`, `reasoner.py`):
   - Packs `(sigma_mod, lf_id, arity, tier)` into a single lossless 32-bit integer via the **Chinese Remainder Theorem** (`CRTCongruenceEncoder`) over pairwise-coprime moduli `(997, 97, 31, 13)`.
   - Ranks candidate hyperedges using normalized convex scoring $R_\lambda(e, q) = 0.55\,\widehat{S}_{\mathrm{sem}} + 0.45\,\widehat{S}_{\mathrm{topo}}$ (`schedule_normalized_retrieval`), coprime `prime_jump_traverse`, greedy token-budgeted slice selection (`select_under_token_budget`), and peripheral node attribute pruning (`compact=True`).

---

## Experimental Benchmarks (`qiaojin/PubMedQA`)

### Rigorous 5-System Blind Ablation (3 Independent Model Families)
- **Teacher (Compiler):** `medgemma2:26b` · **Student (Reasoner):** `intuyt:macro` · **Blind Randomized Judge:** `qwen3:30b-a3b-instruct-2507-q8_0` (`temperature = 0.0`)
- **Suites:** Standard PubMedQA (6 tasks), Multi-Hop Cross-Study Synthesis (3 tasks), Adversarial Out-of-Scope Refusal (5 tasks) — 70 blind-judged outputs with 95% bootstrap CIs ($B = 2{,}000$).

| System | PubMedQA Faithfulness | PubMedQA Correctness | Decision Acc (Y/N/M) | Multi-Hop Synthesis | Adversarial Refusal | Mean Prompt Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Flat Text RAG (Okapi BM25) | ~82% | ~82% | 83% | 81.7% | 100% | ~540 |
| Hyper-RAG `v0.4.0` (prior release) | ~76% | ~77% | **100%** | 85.0% | 100% | ~3,600 |
| `MTT v0.5.0` (Ablation: $S = I$) | ~83% | ~72% | **100%** | **93.3%** | 100% | ~3,410 |
| **`MTT v0.5.0` (Full 4-Layer)** | **~94%** | **~96%** | **100%** | 91.7% | **100%** | **~3,360** |
| `MTT v0.5.0` (Budget 1600t) | ~87% | ~90% | **100%** | 46.7% | 100% | ~1,530 |

**Key Takeaways:**
- Restoring Layer 1 PSD Soft Cosine ($S_{\mathrm{PSD}}$) alongside Layer 2 Mel'čuk LFs lifts clinical correctness from **~72% ($S=I$) to ~96% (Full 4-Layer)** while collapsing 95% bootstrap confidence intervals from **$\pm 25\%$ to $\pm 3\%$**.
- Achieves **91.7%** on multi-hop cross-study synthesis (**+10.0 pts** over BM25) and strictly **Pareto-dominates** both `v0.4.0` and `S=I` at **~96% composite clinical quality** with fewer prompt tokens than `v0.4.0`.

---

## Installation & Quick Start

### 1. Install from Source or PyPI
```bash
git clone https://github.com/christianemaldonadomti/auto-hyperontology.git
cd auto-hyperontology
pip install -e .
```
*(Or install the published package via `pip install auto-hyperontology`.)*

### 2. Configure Your Local or Remote Ollama Endpoint
```bash
cp .env.example .env
```
Edit `.env`:
```env
OLLAMA_ENDPOINT=http://localhost:11434
OLLAMA_EXTRACTION_MODEL=medgemma2:26b
OLLAMA_REASONING_MODEL=intuyt:macro
```

### 3. Verify the 4-Layer Neurosymbolic Stack
```bash
pytest tests/test_4layer_mtt.py -v
```
All **13 unit tests** validate sn-gram serialization, PSD Gram projection, Soft Cosine collapse at $S=I$, 65-LF canonicalization, bilingual support-verb promotion, polarity guardrails, lossless CRT encode/decode round-trips, `R_lambda` ranking, and token-budget pruning.

### 4. Reproducible Evaluation Notebooks
- `notebooks/Auto_Hyperontology_Colab_Benchmark.ipynb` — End-to-end PubMedQA benchmark against Okapi BM25.
- `notebooks/Auto_Hyperontology_Colab_DualBranch_v3.ipynb` — Multi-teacher (`qwen38flash` / `medgemma2`) comparison between `v0.4.0` and `v0.5.0`.

---

## Citation

If you use `auto-hyperontology v0.5.0` in your research, please cite our arXiv preprint ([arXiv:2612.16054](https://arxiv.org/abs/2612.16054)):

```bibtex
@misc{maldonado2026fourlayer,
  title={A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Syntactic n-Grams, Soft Cosine Measure, Meaning-Text Lexical Functions, and Arithmetic Congruence Indexing},
  author={Maldonado-Sifuentes, Christian Efra{\'\i}n and Kolesnikova, Olga and Sidorov, Grigori and Gelbukh, Alexander and Batyrshin, Ildar},
  year={2026},
  eprint={2612.16054},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  doi={10.48550/arXiv.2612.16054},
  url={https://arxiv.org/abs/2612.16054}
}
```

For the foundational `v0.4.0` hyperontology and OEIS A320228 ordinal-cardinal framework:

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
```

## License

Released under the **Apache License 2.0**. See `LICENSE` for details.
