"""
Auto-Hyperontology Package
Universal n-ary mathematical hyperontologies, OEIS A320228 Ordinal-Cardinal mixing,
Sabidussi-Vizing prime factorization, Proto-AGI v4.0 Forensic Reasoning, and
v0.6.0 Decision-Model Hyperontology Navigation.
"""

from auto_hyperontology.core import HyperNode, HyperEdge, BoundaryNode, Hyperontology, normalize_node_weights
from auto_hyperontology.topology import (
    TopologicalIndexer,
    oeis_a320228_weight,
    f_oc_retrieval_score,
    prime_weight,
    is_prime,
    PRIMES,
    OEIS_A320228_SEQ,
)
from auto_hyperontology.extractor import (
    AutoHyperontologyExtractor,
    OllamaClient,
    greedy_token_bounded_chunk,
    estimate_bpe_tokens,
    sanitize_json_payload,
)
from auto_hyperontology.reasoner import ProtoAGIReasoner, AMEMetrics, ReasoningResult
from auto_hyperontology.rag import HyperRAG
from auto_hyperontology.benchmark import (
    RealFlatTextRAG,
    evaluate_response_grounding,
    run_live_rag_benchmark,
)
from auto_hyperontology.mtt_layers import (
    MELCUK_LEXICAL_FUNCTIONS,
    LF_ID_TO_SYMBOL,
    LexicalFunctionCanonicalizer,
    CRTCongruenceEncoder,
    DEFAULT_CRT_MODULI,
    extract_sngrams,
    build_psd_similarity_matrix,
    soft_cosine_similarity,
    sngram_feature_vector,
    prime_jump_traverse,
    lf_classes_compatible,
)
from auto_hyperontology.inspector import (
    inspect_hyperontology,
    print_hyperontology_audit,
    generate_interactive_html,
)
from auto_hyperontology.navigator import (
    NavigationAction,
    VALID_ACTIONS,
    NavigationState,
    NavigationStep,
    NavigationTrace,
    verify_proof_carrying_trace,
    BaseNavigator,
    HeuristicNavigator,
    DecisionTreeNavigator,
    TOPSISNavigator,
    SystemOneNavigator,
)

__all__ = [
    "HyperRAG",
    "HyperNode",
    "HyperEdge",
    "BoundaryNode",
    "Hyperontology",
    "normalize_node_weights",
    "TopologicalIndexer",
    "oeis_a320228_weight",
    "f_oc_retrieval_score",
    "prime_weight",
    "is_prime",
    "PRIMES",
    "OEIS_A320228_SEQ",
    "AutoHyperontologyExtractor",
    "OllamaClient",
    "greedy_token_bounded_chunk",
    "estimate_bpe_tokens",
    "sanitize_json_payload",
    "ProtoAGIReasoner",
    "AMEMetrics",
    "ReasoningResult",
    "RealFlatTextRAG",
    "evaluate_response_grounding",
    "run_live_rag_benchmark",
    "inspect_hyperontology",
    "print_hyperontology_audit",
    "generate_interactive_html",
    "MELCUK_LEXICAL_FUNCTIONS",
    "LF_ID_TO_SYMBOL",
    "LexicalFunctionCanonicalizer",
    "CRTCongruenceEncoder",
    "DEFAULT_CRT_MODULI",
    "extract_sngrams",
    "build_psd_similarity_matrix",
    "soft_cosine_similarity",
    "sngram_feature_vector",
    "prime_jump_traverse",
    "lf_classes_compatible",
    "NavigationAction",
    "VALID_ACTIONS",
    "NavigationState",
    "NavigationStep",
    "NavigationTrace",
    "verify_proof_carrying_trace",
    "BaseNavigator",
    "HeuristicNavigator",
    "DecisionTreeNavigator",
    "TOPSISNavigator",
    "SystemOneNavigator",
]