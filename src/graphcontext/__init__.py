"""Public API for the focused GraphContext working-set prototype."""

from .engine import EngineResult, InferenceEngine, MLXEngine, MockEngine
from .evaluation import (
    AnswerScorer,
    BenchmarkExample,
    BenchmarkPolicy,
    BenchmarkRunConfig,
    BenchmarkRunner,
    BenchmarkSession,
    BenchmarkTurn,
    RulerStringMatchScorer,
    generate_ruler_variable_tracking,
)
from .page import ContextPage, PageKind, PromptMessage, SourceSpan
from .policy import (
    AdaptiveWorkingSetPolicy,
    FullContextPolicy,
    GraphExpansionPolicy,
    GraphWorkingSetPolicy,
    OracleEvidencePolicy,
    ReplacementPolicy,
    RetrievalOnlyPolicy,
    WorkingSetOverflow,
    WorkingSetPlan,
)
from .runtime import (
    ContextSnapshot,
    GenerationStats,
    GraphContext,
    PageSearchHit,
    RuntimeInspection,
)

__all__ = [
    "AdaptiveWorkingSetPolicy",
    "AnswerScorer",
    "BenchmarkExample",
    "BenchmarkPolicy",
    "BenchmarkRunConfig",
    "BenchmarkRunner",
    "BenchmarkSession",
    "BenchmarkTurn",
    "ContextPage",
    "ContextSnapshot",
    "GraphContext",
    "EngineResult",
    "FullContextPolicy",
    "GenerationStats",
    "GraphExpansionPolicy",
    "GraphWorkingSetPolicy",
    "InferenceEngine",
    "MLXEngine",
    "MockEngine",
    "OracleEvidencePolicy",
    "PageKind",
    "PageSearchHit",
    "PromptMessage",
    "ReplacementPolicy",
    "RetrievalOnlyPolicy",
    "RulerStringMatchScorer",
    "RuntimeInspection",
    "SourceSpan",
    "WorkingSetOverflow",
    "WorkingSetPlan",
    "generate_ruler_variable_tracking",
]
