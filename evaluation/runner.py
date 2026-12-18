"""Run the held-out corpus through the production pipeline and score its output."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sqlite3
import tempfile
from typing import Any
import unicodedata
from unittest.mock import patch

from src import vector_store
from src.conversation_memory_agent import conversation_memory_agent
from src.document_loader import extract_document
from src.orchestrator import orchestrate_query
from src.text_chunker import split_document

from evaluation.build_corpus import CORPUS_DIR, ROOT, build_corpus


DATASET_PATH = ROOT / "questions.json"
DEFAULT_OUTPUT_DIR = ROOT / "results"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
    "can", "could", "do", "does", "for", "from", "how", "in", "into",
    "is", "it", "its", "of", "on", "or", "that", "the", "their", "them",
    "these", "this", "those", "to", "was", "what", "when", "where", "which",
    "who", "why", "with",
}


def _normalise(text: str) -> str:
    return " ".join(
        unicodedata.normalize("NFKC", text).casefold().split()
    )


def _tokens(text: str) -> set[str]:
    return {
        token.casefold()
        for token in TOKEN_PATTERN.findall(text)
        if len(token) > 2 and token.casefold() not in STOPWORDS
    }


def _sentences(text: str) -> list[str]:
    return [
        sentence.strip(" \t\r\n-•")
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
        if sentence.strip(" \t\r\n-•")
    ]


def _matching_quotes(
    passages: list[dict[str, Any]],
    expected: list[dict[str, str]],
) -> list[dict[str, str]]:
    matched = []
    for item in expected:
        quote = _normalise(item["quote"])
        if any(quote in _normalise(passage["text"]) for passage in passages):
            matched.append(item)
    return matched


def _ingestion_metrics(dataset: dict[str, Any], chunk_settings: dict[str, int]) -> dict:
    document_results = {}
    totals = Counter()
    for filename, checks in dataset["ingestion_checks"].items():
        file_path = CORPUS_DIR / filename
        document = extract_document(filename, file_path.read_bytes())
        text = document.text
        chunks = split_document(
            document,
            chunk_settings["chunk_size"],
            chunk_settings["chunk_overlap"],
        )
        lowered_text = _normalise(text)
        lowered_chunks = [_normalise(chunk.text) for chunk in chunks]

        heading_values = checks.get("headings", [])
        text_values = checks.get("text_spans", [])
        chunk_values = checks.get("chunk_spans", [])
        relationship_values = checks.get("relationships", [])
        found_headings = [
            item for item in heading_values if _normalise(item) in lowered_text
        ]
        found_text = [
            item for item in text_values if _normalise(item) in lowered_text
        ]
        found_relationships = [
            item for item in relationship_values if _normalise(item) in lowered_text
        ]
        heading_positions = [
            lowered_text.find(_normalise(item))
            for item in heading_values
            if _normalise(item) in lowered_text
        ]
        heading_order_expected = max(0, len(heading_positions) - 1)
        heading_order_matches = sum(
            left < right
            for left, right in zip(heading_positions, heading_positions[1:])
        )
        found_chunks = [
            item
            for item in chunk_values
            if any(_normalise(item) in chunk for chunk in lowered_chunks)
        ]
        checks_and_matches = (
            ("headings", heading_values, found_headings),
            ("text_spans", text_values, found_text),
            ("relationships", relationship_values, found_relationships),
            ("chunk_spans", chunk_values, found_chunks),
        )
        metrics = {}
        for name, expected, found in checks_and_matches:
            metrics[name] = {
                "expected": len(expected),
                "matched": len(found),
                "score": len(found) / len(expected) if expected else None,
                "missing": [item for item in expected if item not in found],
            }
            totals[f"{name}_expected"] += len(expected)
            totals[f"{name}_matched"] += len(found)
        metrics["heading_order"] = {
            "expected": heading_order_expected,
            "matched": heading_order_matches,
            "score": (
                heading_order_matches / heading_order_expected
                if heading_order_expected
                else 1.0
            ),
        }
        totals["heading_order_expected"] += heading_order_expected
        totals["heading_order_matched"] += heading_order_matches
        block_values = document.blocks
        chunk_metadata = [chunk.metadata for chunk in chunks]
        document_results[filename] = {
            "extracted_characters": len(text),
            "chunk_count": len(chunks),
            "structure": {
                "pages": sorted({
                    block.page for block in block_values if block.page is not None
                }),
                "heading_paths": list(dict.fromkeys(
                    tuple(block.heading_path)
                    for block in block_values
                    if block.heading_path and block.kind != "heading"
                )),
                "paragraph_count": sum(
                    block.kind in {"paragraph", "list_item"} for block in block_values
                ),
                "table_count": len({
                    block.table_index
                    for block in block_values
                    if block.table_index is not None
                }),
                "table_row_count": sum(
                    block.kind == "table_row" for block in block_values
                ),
                "chunks_with_source_metadata": sum(
                    bool(metadata.get("source_document")) for metadata in chunk_metadata
                ),
                "chunks_with_section_metadata": sum(
                    bool(metadata.get("heading_path")) for metadata in chunk_metadata
                ),
            },
            "metrics": metrics,
        }

    aggregate = {}
    for name in (
        "headings",
        "heading_order",
        "text_spans",
        "relationships",
        "chunk_spans",
    ):
        expected = totals[f"{name}_expected"]
        matched = totals[f"{name}_matched"]
        aggregate[name] = {
            "expected": expected,
            "matched": matched,
            "score": matched / expected if expected else None,
        }
    return {"aggregate": aggregate, "documents": document_results}


def _generate_programmatic_questions(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    """Derive generic section-summary and row-lookup questions from the fixtures."""
    generated = []
    for filename, checks in dataset["ingestion_checks"].items():
        file_path = CORPUS_DIR / filename
        document = extract_document(filename, file_path.read_bytes())
        headings = checks.get("headings", [])

        if file_path.suffix.casefold() == ".csv":
            with file_path.open("r", encoding="utf-8-sig", newline="") as source:
                rows = list(csv.DictReader(source))
            for row in rows:
                period = row["period"]
                district = row["district"]
                service = row["service"]
                expected_row = " ; ".join(
                    f"{column}: {value}" for column, value in row.items()
                )
                generated.append(
                    {
                        "id": f"generated-row-{period}-{district}-{service}".casefold(),
                        "origin": "programmatic",
                        "intent": "generated_csv_lookup",
                        "query": (
                            f"What metrics are recorded for the {district} {service} "
                            f"in {period}?"
                        ),
                        "answerable": True,
                        "evidence": [
                            {"document": filename, "quote": expected_row}
                        ],
                        "claims": [],
                    }
                )
            continue

        heading_lines = []
        for heading in headings:
            target = _normalise(heading).strip(" :")
            heading_lines.append(
                next(
                    (
                        index for index, block in enumerate(document.blocks)
                        if block.kind == "heading"
                        and _normalise(block.text).strip(" :") == target
                    ),
                    None,
                )
            )
        existing_headings = [
            (line_number, heading)
            for line_number, heading in zip(heading_lines, headings)
            if line_number is not None
        ]
        for index, (line_number, heading) in enumerate(existing_headings):
            next_heading_line = (
                existing_headings[index + 1][0]
                if index + 1 < len(existing_headings)
                else len(document.blocks)
            )
            section = " ".join(
                block.text
                for block in document.blocks[line_number + 1:next_heading_line]
                if block.kind in {"paragraph", "list_item"}
            )
            first_sentence = next(
                (
                    sentence
                    for sentence in _sentences(section)
                    if sentence.endswith((".", "!", "?"))
                    and len(_tokens(sentence)) >= 5
                ),
                None,
            )
            if not first_sentence:
                continue
            slug = re.sub(r"[^a-z0-9]+", "-", heading.casefold()).strip("-")
            generated.append(
                {
                    "id": f"generated-section-{file_path.stem}-{slug}".casefold(),
                    "origin": "programmatic",
                    "intent": "generated_section_summary",
                    "query": f"Summarize the '{heading}' section.",
                    "answerable": True,
                    "evidence": [
                        {"document": filename, "quote": first_sentence}
                    ],
                    "claims": [],
                }
            )
    return generated


def _answer_quality(
    answer: str,
    cited_passages: list[dict[str, Any]],
    question: dict[str, Any],
) -> dict[str, Any]:
    claims = question["claims"]
    matched_claims = [claim for claim in claims if _normalise(claim) in _normalise(answer)]
    source_text = " ".join(passage["text"] for passage in cited_passages)
    supported_claims = [
        claim for claim in matched_claims if _normalise(claim) in _normalise(source_text)
    ]
    is_abstention = answer.strip().casefold().startswith(
        "the knowledge base does not contain enough relevant information"
    )
    answer_sentences = [] if is_abstention else _sentences(answer)
    evidence_tokens = set().union(
        *(_tokens(passage["text"]) for passage in cited_passages)
    ) if cited_passages else set()
    supported_sentences = []
    for sentence in answer_sentences:
        sentence_tokens = _tokens(sentence)
        if not sentence_tokens:
            continue
        overlap = len(sentence_tokens & evidence_tokens) / len(sentence_tokens)
        if overlap >= 0.8:
            supported_sentences.append(sentence)

    topic_and_reference = _tokens(question["query"])
    topic_and_reference.update(
        _tokens(" ".join(item["quote"] for item in question["evidence"]))
    )
    answer_tokens = set() if is_abstention else _tokens(answer)
    relevance = (
        len(answer_tokens & topic_and_reference) / len(answer_tokens)
        if answer_tokens
        else 0.0
    )
    repeated_pairs = []
    for index, sentence in enumerate(answer_sentences):
        current_tokens = _tokens(sentence)
        for other in answer_sentences[:index]:
            other_tokens = _tokens(other)
            union = current_tokens | other_tokens
            similarity = (
                len(current_tokens & other_tokens) / len(union)
                if union
                else 0.0
            )
            if similarity >= 0.85:
                repeated_pairs.append((other, sentence))
                break

    return {
        "reference_claims": {
            "expected": len(claims),
            "matched": len(matched_claims),
            "score": len(matched_claims) / len(claims) if claims else None,
            "missing": [claim for claim in claims if claim not in matched_claims],
        },
        "reference_claim_correctness_proxy": (
            len(supported_claims) / len(matched_claims)
            if matched_claims
            else (1.0 if not claims else 0.0)
        ),
        "unsupported_reference_claims": [
            claim for claim in matched_claims if claim not in supported_claims
        ],
        "relevance_proxy": round(relevance, 3),
        "sentence_count": len(answer_sentences),
        "lexically_supported_sentences": len(supported_sentences),
        "unsupported_claim_rate_proxy": (
            round(
                (len(answer_sentences) - len(supported_sentences))
                / len(answer_sentences),
                3,
            )
            if answer_sentences
            else 0.0
        ),
        "repeated_sentence_pairs": repeated_pairs,
    }


def _reference_evidence_diagnostics(
    question: dict[str, Any],
    trace: dict[str, Any],
) -> dict[str, Any]:
    retrieval_candidates = trace["retrieval"]["candidates"]
    generation = trace["answer_generation"]
    selection = generation["evidence_selection"]
    considered = selection["considered_passages"]
    selected = selection["selected_passages"]
    selected_sentences = selection["selected_sentences"]
    citations = generation["citations"]

    evidence_usage = []
    not_used = []
    for item in question["evidence"]:
        document = item["document"]
        quote = item["quote"]
        expected_document = document.casefold()

        def matches_document_and_quote(passage: dict[str, Any]) -> bool:
            passage_document = (
                passage.get("source_document")
                or passage.get("document")
                or ""
            )
            passage_text = passage.get("retrieved_text") or passage.get("text") or ""
            return (
                passage_document.casefold() == expected_document
                and _normalise(quote) in _normalise(passage_text)
            )

        candidate_ids = [
            passage["chunk_id"]
            for passage in retrieval_candidates
            if matches_document_and_quote(passage)
        ]
        considered_ids = [
            passage["chunk_id"]
            for passage in considered
            if matches_document_and_quote(passage)
        ]
        selected_ids = [
            passage["chunk_id"]
            for passage in selected
            if matches_document_and_quote(passage)
        ]
        cited_ids = [
            passage["chunk_id"]
            for passage in citations
            if matches_document_and_quote(passage)
        ]
        sentence_ids = [
            sentence["chunk_id"]
            for sentence in selected_sentences
            if (
                (sentence.get("source_document") or "").casefold()
                == expected_document
                and _normalise(quote) in _normalise(sentence["text"])
            )
        ]

        if not candidate_ids:
            disposition = "not_retrieved"
        elif not considered_ids:
            disposition = "retrieved_but_not_considered"
        elif not selected_ids:
            disposition = "considered_but_not_selected"
        elif sentence_ids:
            disposition = "selected_sentence_matches_reference"
        else:
            disposition = "selected_passage_but_sentence_not_matched"

        record = {
            "document": document,
            "quote": quote,
            "retrieved_candidate_chunk_ids": candidate_ids,
            "considered_chunk_ids": considered_ids,
            "selected_passage_chunk_ids": selected_ids,
            "selected_sentence_chunk_ids": sentence_ids,
            "cited_chunk_ids": cited_ids,
            "disposition": disposition,
        }
        evidence_usage.append(record)
        if not sentence_ids:
            not_used.append(record)

    return {
        "reference_evidence": evidence_usage,
        "relevant_evidence_not_used": not_used,
        "matching_is_literal": True,
    }


def _evaluate_question(
    question: dict[str, Any],
    retrieval_settings: dict[str, Any],
) -> dict[str, Any]:
    conversation = question.get("conversation")
    context_text = ""
    expected_query = question["query"]
    follow_up_context_retained = None
    if conversation:
        prior_response = orchestrate_query(
            conversation["prior_query"],
            top_k=retrieval_settings["top_k"],
            min_relevance_score=retrieval_settings["min_relevance_score"],
        )
        memory = [
            conversation_memory_agent.build_entry(
                conversation["prior_query"],
                prior_response,
            )
        ]
        context = conversation_memory_agent.select_context(question["query"], memory)
        context_text = context.text
        follow_up_context_retained = bool(
            context_text and conversation["prior_query"] in context_text
        )
        expected_query = conversation["expected_resolved_query"]

    response = orchestrate_query(
        question["query"],
        top_k=retrieval_settings["top_k"],
        min_relevance_score=retrieval_settings["min_relevance_score"],
        conversation_context=context_text,
        include_diagnostics=True,
    )
    diagnostics = response.to_diagnostic_dict()
    diagnostics["evaluation_evidence_usage"] = _reference_evidence_diagnostics(
        question,
        diagnostics,
    )
    retrieval_results = [
        {
            "chunk_id": result.chunk_id,
            "document": result.source_document,
            "chunk_index": result.chunk_index,
            "relevance": round(result.relevance_score, 4),
            "text": result.retrieved_text,
        }
        for result in response.retrieval_results
    ]
    cited_passages = [
        {
            "evidence_id": source.evidence_id,
            "chunk_id": source.chunk_id,
            "document": source.source_document,
            "text": source.retrieved_text,
        }
        for source in response.sources
    ]
    evidence = question["evidence"]
    retrieved_matches = _matching_quotes(retrieval_results, evidence)
    top_k_results = retrieval_results[:retrieval_settings["top_k"]]
    top_k_matches = _matching_quotes(top_k_results, evidence)
    citation_matches = _matching_quotes(cited_passages, evidence)
    answer = response.generated_answer or ""
    quality = _answer_quality(answer, cited_passages, question)

    relevant_citations = sum(
        bool(_matching_quotes([passage], evidence))
        for passage in cited_passages
    )
    citation_precision = (
        relevant_citations / len(cited_passages) if cited_passages else 0.0
    )
    citation_recall = len(citation_matches) / len(evidence) if evidence else (
        1.0 if not cited_passages else 0.0
    )
    abstained = (
        response.processing_status == "no_evidence"
        or (
            response.response_generation is not None
            and response.response_generation.status == "insufficient_evidence"
        )
    )
    first_relevant_rank = next(
        (
            rank
            for rank, passage in enumerate(retrieval_results, start=1)
            if _matching_quotes([passage], evidence)
        ),
        None,
    )
    evidence_coverage = len(retrieved_matches) / len(evidence) if evidence else (
        1.0 if not retrieval_results else 0.0
    )
    recall_at_k = len(top_k_matches) / len(evidence) if evidence else (
        1.0 if not top_k_results else 0.0
    )
    resolved_query = response.resolved_query or question["query"]
    context_resolution = None
    if conversation:
        context_resolution = {
            "expected": expected_query,
            "actual": resolved_query,
            "correct": resolved_query.casefold() == expected_query.casefold(),
            "context_retained": follow_up_context_retained,
            "search_query_matches_resolution": (
                response.retrieval_response is not None
                and response.retrieval_response.original_query.casefold()
                == expected_query.casefold()
            ),
            "prior_topic_leaked_into_resolved_query": (
                conversation["prior_query"].casefold()
                in resolved_query.casefold()
                and resolved_query.casefold() != expected_query.casefold()
            ),
        }

    failures = []
    if question["answerable"] and len(retrieved_matches) != len(evidence):
        failures.append("retrieval evidence incomplete")
    if (
        question["answerable"]
        and quality["reference_claims"]["expected"]
        and quality["reference_claims"]["score"] != 1.0
    ):
        failures.append("answer omitted reference claim(s)")
    if not question["answerable"] and not abstained:
        failures.append("expected insufficient-evidence abstention")
    if citation_recall < 1.0:
        failures.append("citation evidence recall incomplete")
    if citation_precision < 1.0 and cited_passages:
        failures.append("citation precision below 100%")
    if context_resolution and not context_resolution["correct"]:
        failures.append("contextual follow-up was not resolved as expected")

    return {
        "id": question["id"],
        "origin": question.get("origin", "manually_annotated"),
        "intent": question["intent"],
        "query": question["query"],
        "answerable": question["answerable"],
        "resolved_query": resolved_query,
        "retrieval_status": (
            response.retrieval_response.status
            if response.retrieval_response is not None
            else "not_run"
        ),
        "retrieval_recall": round(recall_at_k, 3),
        "evidence_coverage": round(evidence_coverage, 3),
        "first_relevant_rank": first_relevant_rank,
        "reciprocal_rank": (
            round(1 / first_relevant_rank, 3)
            if first_relevant_rank is not None
            else 0.0
        ),
        "relevant_evidence": {
            "expected": len(evidence),
            "retrieved": len(retrieved_matches),
            "retrieved_quotes": [item["quote"] for item in retrieved_matches],
            "missing_quotes": [
                item["quote"] for item in evidence if item not in retrieved_matches
            ],
        },
        "answer": answer,
        "answer_status": (
            response.response_generation.status
            if response.response_generation is not None
            else response.processing_status
        ),
        "generation_mode": (
            response.response_generation.generation_mode
            if response.response_generation is not None
            else "none"
        ),
        "confidence": response.answer_confidence,
        "answer_quality": quality,
        "citations": {
            "precision": round(citation_precision, 3),
            "recall": round(citation_recall, 3),
            "cited_documents": [item["document"] for item in cited_passages],
            "relevant_reference_quotes": [
                item["quote"] for item in citation_matches
            ],
        },
        "sentence_evidence_support_proxy": (
            1.0 - quality["unsupported_claim_rate_proxy"]
        ),
        "abstained": abstained,
        "context_resolution": context_resolution,
        "retrieval_results": retrieval_results,
        "diagnostics": diagnostics,
        "failures": failures,
    }


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def run_evaluation(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    build_fixtures: bool = True,
) -> tuple[dict[str, Any], str]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if build_fixtures:
        build_corpus()

    retrieval_settings = dataset["defaults"]
    ingestion = _ingestion_metrics(dataset, retrieval_settings)
    questions = [
        *dataset["questions"],
        *_generate_programmatic_questions(dataset),
    ]
    question_results = []

    with tempfile.TemporaryDirectory(prefix="nexus-evaluation-") as directory:
        isolated_database = Path(directory) / "evaluation-only.db"
        with patch.object(vector_store, "DB_PATH", isolated_database):
            for filename in sorted(dataset["ingestion_checks"]):
                document = extract_document(
                    filename,
                    (CORPUS_DIR / filename).read_bytes(),
                )
                chunks = split_document(
                    document,
                    retrieval_settings["chunk_size"],
                    retrieval_settings["chunk_overlap"],
                )
                vector_store.add_chunks(chunks, filename)

            with patch.dict(os.environ, {"NEXUS_LLM_API_KEY": ""}):
                question_results = [
                    _evaluate_question(question, retrieval_settings)
                    for question in questions
                ]

    answerable = [item for item in question_results if item["answerable"]]
    answerable_evidence = [
        item["retrieval_recall"] for item in answerable
    ]
    evidence_coverages = [
        item["evidence_coverage"] for item in answerable
    ]
    ranks = [item["reciprocal_rank"] for item in answerable]
    citation_precisions = [
        item["citations"]["precision"] for item in answerable
    ]
    citation_recalls = [item["citations"]["recall"] for item in answerable]
    claim_scores = [
        item["answer_quality"]["reference_claims"]["score"]
        for item in answerable
        if item["answer_quality"]["reference_claims"]["score"] is not None
    ]
    correctness_scores = [
        item["answer_quality"]["reference_claim_correctness_proxy"]
        for item in answerable
        if item["answer_quality"]["reference_claims"]["expected"]
    ]
    unsupported_rates = [
        item["answer_quality"]["unsupported_claim_rate_proxy"]
        for item in answerable
    ]
    relevance_scores = [
        item["answer_quality"]["relevance_proxy"] for item in answerable
    ]
    repeated_sentence_pairs = sum(
        len(item["answer_quality"]["repeated_sentence_pairs"])
        for item in answerable
    )
    total_answer_sentences = sum(
        item["answer_quality"]["sentence_count"] for item in answerable
    )
    followups = [
        item for item in question_results if item["context_resolution"] is not None
    ]
    abstention_cases = [
        item for item in question_results if not item["answerable"]
    ]
    expected_abstentions = sum(item["abstained"] for item in abstention_cases)
    summary = {
        "question_count": len(question_results),
        "manual_question_count": sum(
            item["origin"] == "manually_annotated"
            for item in question_results
        ),
        "programmatic_question_count": sum(
            item["origin"] == "programmatic"
            for item in question_results
        ),
        "answerable_question_count": len(answerable),
        "recall_at_k": _mean(answerable_evidence),
        "mean_reciprocal_rank": _mean(ranks),
        "relevant_evidence_coverage": _mean(evidence_coverages),
        "answer_correctness_proxy": _mean(correctness_scores),
        "reference_claim_completeness": _mean(claim_scores),
        "answer_relevance_proxy": _mean(relevance_scores),
        "repetition_rate_proxy": (
            round(repeated_sentence_pairs / total_answer_sentences, 3)
            if total_answer_sentences
            else 0.0
        ),
        "unsupported_claim_rate_proxy": _mean(unsupported_rates),
        "citation_precision": _mean(citation_precisions),
        "citation_recall": _mean(citation_recalls),
        "sentence_evidence_support_proxy": _mean(
            [1.0 - value for value in unsupported_rates]
        ),
        "abstention_accuracy": (
            expected_abstentions / len(abstention_cases)
            if abstention_cases
            else None
        ),
        "follow_up_resolution_accuracy": (
            sum(item["context_resolution"]["correct"] for item in followups)
            / len(followups)
            if followups
            else None
        ),
        "follow_up_context_retention": (
            sum(item["context_resolution"]["context_retained"] for item in followups)
            / len(followups)
            if followups
            else None
        ),
        "evaluation_mode": "production retrieval + extractive fallback; provider disabled",
        "retrieval_settings": retrieval_settings,
    }
    payload = {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_model": vector_store.MODEL_NAME,
        "runtime": {
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "packages": {
                name: importlib.metadata.version(name)
                for name in (
                    "sentence-transformers",
                    "transformers",
                    "torch",
                    "pypdf",
                    "python-docx",
                )
            },
        },
        "input_sha256": {
            filename: hashlib.sha256((CORPUS_DIR / filename).read_bytes()).hexdigest()
            for filename in sorted(dataset["ingestion_checks"])
        } | {
            "questions.json": hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
        },
        "summary": summary,
        "ingestion": ingestion,
        "questions": question_results,
    }
    report = render_markdown_report(payload)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "baseline.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "baseline.md").write_text(report, encoding="utf-8")
    return payload, report


def render_markdown_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# NEXUS Evaluation Baseline",
        "",
        f"- Generated (UTC): `{payload['generated_at_utc']}`",
        f"- Embedding model: `{payload['embedding_model']}`",
        f"- Runtime: Python `{payload['runtime']['python']}`, SQLite "
        f"`{payload['runtime']['sqlite']}`",
        f"- Dependency versions: `{payload['runtime']['packages']}`",
        f"- Mode: {summary['evaluation_mode']}",
        f"- Questions: {summary['question_count']} "
        f"({summary['manual_question_count']} manual, "
        f"{summary['programmatic_question_count']} programmatic)",
        f"- Retrieval settings: `{summary['retrieval_settings']}`",
        "",
        "## Aggregate scores",
        "",
        "| Metric | Score |",
        "|---|---:|",
    ]
    metric_names = (
        ("Recall@K", "recall_at_k"),
        ("Mean reciprocal rank", "mean_reciprocal_rank"),
        ("Relevant evidence coverage", "relevant_evidence_coverage"),
        ("Answer correctness (cited-reference proxy)", "answer_correctness_proxy"),
        ("Reference-claim completeness", "reference_claim_completeness"),
        ("Answer relevance (lexical proxy)", "answer_relevance_proxy"),
        ("Repetition rate (near-duplicate sentence proxy)", "repetition_rate_proxy"),
        ("Unsupported-sentence rate (lexical proxy)", "unsupported_claim_rate_proxy"),
        ("Citation precision", "citation_precision"),
        ("Citation recall", "citation_recall"),
        ("Answer-sentence evidence support (lexical proxy)", "sentence_evidence_support_proxy"),
        ("Insufficient-evidence abstention accuracy", "abstention_accuracy"),
        ("Follow-up resolution accuracy", "follow_up_resolution_accuracy"),
        ("Follow-up context retention", "follow_up_context_retention"),
    )
    for label, key in metric_names:
        value = summary[key]
        display = "n/a" if value is None else f"{value:.1%}"
        lines.append(f"| {label} | {display} |")

    lines.extend(
        (
            "",
            "## Ingestion and chunking",
            "",
            "| Check | Matched / expected | Score |",
            "|---|---:|---:|",
        )
    )
    for name, metric in payload["ingestion"]["aggregate"].items():
        score = "n/a" if metric["score"] is None else f"{metric['score']:.1%}"
        lines.append(
            f"| {name.replace('_', ' ').title()} | "
            f"{metric['matched']} / {metric['expected']} | {score} |"
        )
    lines.extend(
        (
            "",
            "## Individual questions",
            "",
            "| ID | Origin | Intent | Recall@K | Coverage | MRR | Claims | Citation P/R | Status |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        )
    )
    for item in payload["questions"]:
        claims = item["answer_quality"]["reference_claims"]["score"]
        claim_display = "n/a" if claims is None else f"{claims:.0%}"
        lines.append(
            f"| {item['id']} | {item['origin']} | {item['intent']} | "
            f"{item['retrieval_recall']:.0%} | {item['evidence_coverage']:.0%} | "
            f"{item['reciprocal_rank']:.2f} | "
            f"{claim_display} | {item['citations']['precision']:.0%}/"
            f"{item['citations']['recall']:.0%} | {item['answer_status']} |"
        )

    failures = [item for item in payload["questions"] if item["failures"]]
    lines.extend(("", "## Failures", ""))
    if failures:
        for item in failures:
            lines.append(f"### {item['id']}: {item['query']}")
            lines.append("")
            for failure in item["failures"]:
                lines.append(f"- {failure}")
            if item["relevant_evidence"]["missing_quotes"]:
                lines.append(
                    "- Missing retrieved evidence: "
                    + "; ".join(item["relevant_evidence"]["missing_quotes"])
                )
            if item["answer_quality"]["reference_claims"]["missing"]:
                lines.append(
                    "- Missing reference claims: "
                    + "; ".join(item["answer_quality"]["reference_claims"]["missing"])
                )
            lines.extend(("", "**Baseline answer:**", "", item["answer"] or "_(empty)_", ""))
    else:
        lines.append("No failures recorded.")

    lines.extend(
        (
            "",
            "## Metric caveats",
            "",
            "These are deterministic corpus-specific diagnostics, not human judgments "
            "or calibrated probabilities. Reference-claim matching is literal substring "
            "matching. The unsupported-claim rate and answer relevance are lexical "
            "proxies; they can misclassify valid paraphrases and miss contradictions. "
            "Citation precision/recall are evaluated at retrieved-chunk granularity. "
            "The annotated corpus is small and must not be used as a tuning target; "
            "future evaluations should add a separate held-out corpus.",
            "",
        )
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for baseline.md and baseline.json.",
    )
    parser.add_argument(
        "--no-build-corpus",
        action="store_true",
        help="Use the already generated evaluation fixtures.",
    )
    arguments = parser.parse_args()
    payload, report = run_evaluation(
        output_dir=arguments.output_dir,
        build_fixtures=not arguments.no_build_corpus,
    )
    print(report)
    print(
        f"\nSaved baseline results to "
        f"{arguments.output_dir / 'baseline.md'} and "
        f"{arguments.output_dir / 'baseline.json'}"
    )


if __name__ == "__main__":
    main()
