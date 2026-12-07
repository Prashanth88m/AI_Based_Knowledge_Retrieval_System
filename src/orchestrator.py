"""Sequential M2.4 query orchestration across the existing agents."""

from dataclasses import asdict, dataclass
from typing import Callable

from src.query_understanding import QueryUnderstandingResult, understand_query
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
        }


RetrievalFunction = Callable[..., RetrievalResponse]
GenerationFunction = Callable[..., ResponseGenerationResult]


def _failure(
    query: str,
    understanding: QueryUnderstandingResult,
    stage: str,
    exc: Exception,
    retrieval: RetrievalResponse | None = None,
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
    )


def orchestrate_query(
    query: str,
    top_k: int = 3,
    min_relevance_score: float = 0.30,
    *,
    retrieval_function: RetrievalFunction | None = None,
    generation_function: GenerationFunction | None = None,
) -> OrchestrationResponse:
    """Run retrieval (including existing query classification), then generation.

    Classification is obtained from the Retrieval Agent's existing structured
    response. This avoids a second classifier implementation or retrieval pass.
    """
    run_retrieval = retrieval_function or retrieve
    run_generation = generation_function or generate_response

    try:
        retrieval_response = run_retrieval(
            query,
            top_k=top_k,
            min_relevance_score=min_relevance_score,
        )
    except Exception as exc:
        return _failure(
            query,
            understand_query(query),
            "retrieval",
            exc,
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
        )

    if retrieval_response.status != "retrieved":
        try:
            generation = run_generation(
                query,
                understanding,
                (),
            )
        except Exception as exc:
            return _failure(
                query,
                understanding,
                "response_generation",
                exc,
                retrieval_response,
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
        )

    try:
        generation = run_generation(
            query,
            understanding,
            retrieval_response.results,
        )
    except Exception as exc:
        return _failure(
            query,
            understanding,
            "response_generation",
            exc,
            retrieval_response,
        )

    if generation.status == "low_confidence":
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
    )
