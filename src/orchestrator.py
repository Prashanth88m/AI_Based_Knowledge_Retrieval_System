"""Sequential M2.4 query orchestration across the existing agents."""

from dataclasses import asdict, dataclass
from typing import Callable

from src.clarification_agent import (
    ClarificationAssessment,
    clarification_agent,
)
from src.conversation_memory_agent import conversation_memory_agent
from src.query_understanding import (
    QueryUnderstandingResult,
    understand_query,
)
from src.response_generation import (
    NO_EVIDENCE_ANSWER,
    ResponseGenerationResult,
    SourceAttribution,
    generate_response,
)
from src.retrieval_agent import RetrievalResponse, RetrievalResult, retrieve


@dataclass(frozen=True)
class PipelineError:
    """Sanitized stage error for the UI and structured response."""

    stage: str
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OrchestrationResponse:
    """Consistent result from query understanding through answer generation."""

    original_query: str
    query_understanding: QueryUnderstandingResult
    retrieval_response: RetrievalResponse | None
    response_generation: ResponseGenerationResult | None
    processing_status: str
    message: str
    error_info: PipelineError | None = None
    clarification: ClarificationAssessment | None = None
    resolved_query: str | None = None
    diagnostics_enabled: bool = False

    @property
    def retrieval_results(self) -> tuple[RetrievalResult, ...]:
        if self.retrieval_response is None:
            return ()
        return self.retrieval_response.results

    @property
    def generated_answer(self) -> str | None:
        if self.response_generation is None:
            return None
        return self.response_generation.answer

    @property
    def answer_confidence(self) -> float | None:
        if self.response_generation is None:
            return None
        return self.response_generation.confidence_score

    @property
    def sources(self) -> tuple[SourceAttribution, ...]:
        if self.response_generation is None:
            return ()
        return self.response_generation.sources

    def to_dict(self) -> dict:
        generation = self.response_generation
        retrieval = self.retrieval_response
        return {
            "original_query": self.original_query,
            "query_classification": self.query_understanding.query_type,
            "query_understanding": self.query_understanding.to_dict(),
            "classification_confidence": self.query_understanding.classification_confidence,
            "retrieval_results": [
                result.to_dict() for result in self.retrieval_results
            ],
            "retrieval_status": retrieval.status if retrieval is not None else None,
            "generated_answer": self.generated_answer,
            "answer_confidence": self.answer_confidence,
            "confidence_level": (
                generation.confidence_level if generation is not None else None
            ),
            "generation_mode": (
                generation.generation_mode if generation is not None else "not_generated"
            ),
            "sources": [source.to_dict() for source in self.sources],
            "processing_status": self.processing_status,
            "message": self.message,
            "error_info": self.error_info.to_dict() if self.error_info else None,
            "clarification": (
                self.clarification.to_dict() if self.clarification else None
            ),
            "resolved_query": self.resolved_query or self.original_query,
        }

    def to_diagnostic_dict(self) -> dict:
        retrieval = self.retrieval_response
        generation = self.response_generation
        query_understanding = self.query_understanding
        return {
            "diagnostics_enabled": self.diagnostics_enabled,
            "query_processing": {
                "original_query": self.original_query,
                "resolved_query": self.resolved_query or self.original_query,
                "intent": query_understanding.query_type,
                "intent_confidence": query_understanding.classification_confidence,
                "routing_decision": query_understanding.routing_decision,
                "requires_clarification": query_understanding.requires_clarification,
                "clarification": (
                    self.clarification.to_dict() if self.clarification else None
                ),
            },
            "retrieval": {
                "query": retrieval.original_query if retrieval else None,
                "status": retrieval.status if retrieval else "not_run",
                "min_relevance_score": (
                    retrieval.min_relevance_score if retrieval else None
                ),
                "score_semantics": (
                    "relevance_score = clamp(1 - cosine_distance, 0, 1); "
                    "scores are not probabilities"
                ),
                "candidates": (
                    [
                        candidate.to_dict()
                        for candidate in retrieval.candidate_diagnostics
                    ]
                    if retrieval
                    else []
                ),
                "selected_chunks": [
                    result.to_dict() for result in self.retrieval_results
                ],
            },
            "answer_generation": (
                generation.to_diagnostic_dict()
                if generation
                else {
                    "generation_mode": "not_generated",
                    "status": self.processing_status,
                    "answerable": None,
                    "final_answer": None,
                    "rejection_reason": (
                        self.message
                        if self.processing_status
                        in {"clarification_required", "error"}
                        else None
                    ),
                    "evidence_selection": {
                        "considered_passages": [],
                        "selected_passages": [],
                        "unused_passages": [],
                        "selected_sentences": [],
                        "confidence_components": {
                            "mean_selected_passage_relevance": None,
                            "answer_coverage": None,
                            "formula": (
                                "mean_selected_passage_relevance * answer_coverage"
                            ),
                            "is_probability": False,
                        },
                    },
                    "citations": [],
                    "confidence": None,
                }
            ),
            "processing_status": self.processing_status,
            "pipeline_error": self.error_info.to_dict() if self.error_info else None,
        }


RetrievalFunction = Callable[..., RetrievalResponse]
GenerationFunction = Callable[..., ResponseGenerationResult]


def _failure(
    query: str,
    understanding: QueryUnderstandingResult,
    stage: str,
    exc: Exception,
    retrieval: RetrievalResponse | None = None,
    resolved_query: str | None = None,
    diagnostics_enabled: bool = False,
) -> OrchestrationResponse:
    return OrchestrationResponse(
        original_query=query,
        query_understanding=understanding,
        retrieval_response=retrieval,
        response_generation=None,
        processing_status="error",
        message=f"{stage.title()} failed; no further processing was performed.",
        error_info=PipelineError(
            stage=stage,
            code=type(exc).__name__,
            message=f"{stage.title()} stage failed ({type(exc).__name__}).",
        ),
        resolved_query=resolved_query,
        diagnostics_enabled=diagnostics_enabled,
    )


def orchestrate_query(
    query: str,
    top_k: int = 3,
    min_relevance_score: float = 0.30,
    *,
    retrieval_function: RetrievalFunction | None = None,
    generation_function: GenerationFunction | None = None,
    conversation_context: str | None = None,
    include_diagnostics: bool = False,
) -> OrchestrationResponse:
    """Run retrieval (including existing query classification), then generation.

    Classification is obtained from the Retrieval Agent's existing structured
    response. This avoids a second classifier implementation or retrieval pass.
    Detailed source-text diagnostics are opt-in and excluded from ``to_dict``.
    """
    run_retrieval = retrieval_function or retrieve
    run_generation = generation_function or generate_response
    context = conversation_context.strip() if conversation_context else ""
    resolved_query = (
        conversation_memory_agent.resolve_query(query, context)
        if context
        else query.strip()
    )
    clarification = clarification_agent.assess(query, context)
    if clarification.requires_clarification:
        return OrchestrationResponse(
            original_query=query,
            query_understanding=understand_query(query),
            retrieval_response=None,
            response_generation=None,
            processing_status="clarification_required",
            message=clarification.follow_up_question or "Could you clarify your question?",
            clarification=clarification,
            resolved_query=resolved_query,
            diagnostics_enabled=include_diagnostics,
        )

    try:
        retrieval_options = (
            {"include_diagnostics": True} if include_diagnostics else {}
        )
        retrieval_response = run_retrieval(
            resolved_query,
            top_k=top_k,
            min_relevance_score=min_relevance_score,
            **retrieval_options,
        )
    except Exception as exc:
        return _failure(
            query,
            understand_query(query),
            "retrieval",
            exc,
            resolved_query=resolved_query,
            diagnostics_enabled=include_diagnostics,
        )

    understanding = retrieval_response.query_understanding
    if understanding.requires_clarification:
        return OrchestrationResponse(
            original_query=query,
            query_understanding=understanding,
            retrieval_response=retrieval_response,
            response_generation=None,
            processing_status="clarification_required",
            message="Please refine the question with a specific topic before continuing.",
            clarification=clarification_agent.assess(query, context),
            resolved_query=resolved_query,
            diagnostics_enabled=include_diagnostics,
        )

    generation_options = (
        {"include_diagnostics": True} if include_diagnostics else {}
    )
    if retrieval_response.status != "retrieved":
        try:
            generation = run_generation(
                resolved_query,
                understanding,
                (),
                **generation_options,
            )
        except Exception as exc:
            return _failure(
                query,
                understanding,
                "response_generation",
                exc,
                retrieval_response,
                resolved_query,
                include_diagnostics,
            )
        message = (
            "The knowledge base is empty."
            if retrieval_response.status == "empty_knowledge_base"
            else NO_EVIDENCE_ANSWER
        )
        return OrchestrationResponse(
            original_query=query,
            query_understanding=understanding,
            retrieval_response=retrieval_response,
            response_generation=generation,
            processing_status="no_evidence",
            message=message,
            resolved_query=resolved_query,
            diagnostics_enabled=include_diagnostics,
        )

    try:
        generation = run_generation(
            resolved_query,
            understanding,
            retrieval_response.results,
            **generation_options,
        )
    except Exception as exc:
        return _failure(
            query,
            understanding,
            "response_generation",
            exc,
            retrieval_response,
            resolved_query,
            include_diagnostics,
        )

    if generation.status == "insufficient_evidence":
        processing_status = "no_evidence"
        message = NO_EVIDENCE_ANSWER
    elif generation.status == "low_confidence":
        processing_status = "low_confidence"
        message = (
            "An answer was prepared, but the retrieved evidence has low confidence."
        )
    elif generation.generation_mode == "extractive_fallback":
        processing_status = "completed_with_fallback"
        message = "An extractive answer was assembled from retrieved passages."
    else:
        processing_status = "completed"
        message = "An answer was generated from retrieved evidence."

    error_info = None
    if generation.error_code is not None:
        error_info = PipelineError(
            stage="response_generation",
            code=generation.error_code,
            message=generation.error_message or "LLM generation failed; fallback used.",
        )

    return OrchestrationResponse(
        original_query=query,
        query_understanding=understanding,
        retrieval_response=retrieval_response,
        response_generation=generation,
        processing_status=processing_status,
        message=message,
        error_info=error_info,
        resolved_query=resolved_query,
        diagnostics_enabled=include_diagnostics,
    )
