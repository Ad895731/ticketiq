"""Grounded RAG resolution chain with similarity gating and Gemini structured output."""
from __future__ import annotations

from typing import Callable

from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.models.ticket import Ticket
from backend.app.schemas.ml import StructuredResolution, SuggestResponse, SuggestSourceItem
from backend.app.services.ml.retriever import SimilarityRetriever

ESCALATION_MESSAGE = (
    "No sufficiently similar resolved tickets found. Please escalate to a Senior Specialist."
)

SYSTEM_PROMPT = (
    "You are an enterprise IT support resolution assistant. "
    "Generate step-by-step resolution instructions grounded STRICTLY in the historical "
    "resolved tickets provided in the context. Never invent commands, URLs, or actions "
    "not supported by the retrieved resolutions, and cite the source ticket IDs."
)

LLMInvoker = Callable[[Ticket, list], StructuredResolution]


class GroundedRAGService:
    """Retrieve resolved historical matches, enforce similarity threshold, and generate fixes."""

    def __init__(
        self,
        retriever: SimilarityRetriever,
        similarity_threshold: float | None = None,
        llm_invoker: LLMInvoker | None = None,
    ) -> None:
        settings = get_settings()
        self.retriever = retriever
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else settings.SIMILARITY_THRESHOLD
        )
        self.llm_invoker = llm_invoker

    def suggest_resolution(self, db: Session, ticket: Ticket) -> SuggestResponse:
        """Produce a grounded resolution or escalate early if no match passes the threshold."""
        matches = self.retriever.search(
            db=db,
            query_text=f"{ticket.title} {ticket.description}",
            limit=3,
            status_filter="Resolved",
            exclude_ticket_id=str(ticket.id),
        )
        qualifying = [
            m
            for m in matches
            if m.similarity_score >= self.similarity_threshold and (m.resolution_notes or "").strip()
        ]

        if not qualifying:
            return SuggestResponse(
                ticket_id=str(ticket.id),
                grounded=False,
                suggested_fix=ESCALATION_MESSAGE,
                sources=[],
                confidence_note=(
                    f"No resolved tickets met the {self.similarity_threshold:.2f} similarity gate."
                ),
            )

        structured = self._generate_structured(ticket, qualifying)
        source_map = {m.id: m for m in qualifying}
        cited_sources: list[SuggestSourceItem] = []
        for source_id in structured.sources:
            match = source_map.get(source_id)
            if match is not None:
                cited_sources.append(
                    SuggestSourceItem(
                        ticket_id=match.id,
                        title=match.title,
                        similarity_score=match.similarity_score,
                    )
                )
        if not cited_sources:
            cited_sources = [
                SuggestSourceItem(
                    ticket_id=m.id,
                    title=m.title,
                    similarity_score=m.similarity_score,
                )
                for m in qualifying
            ]

        return SuggestResponse(
            ticket_id=str(ticket.id),
            grounded=True,
            suggested_fix=structured.suggested_fix,
            sources=cited_sources,
            confidence_note=structured.confidence_note,
        )

    def _generate_structured(self, ticket: Ticket, qualifying: list) -> StructuredResolution:
        if self.llm_invoker is not None:
            return self.llm_invoker(ticket, qualifying)

        settings = get_settings()
        if settings.GEMINI_API_KEY:
            return self._invoke_gemini(ticket, qualifying, settings.GEMINI_API_KEY, settings.GEMINI_MODEL)
        return self._extractive_grounded_summary(qualifying)

    @staticmethod
    def _invoke_gemini(
        ticket: Ticket,
        qualifying: list,
        api_key: str,
        model_name: str,
    ) -> StructuredResolution:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_google_genai import ChatGoogleGenerativeAI

        context_blocks = "\n\n".join(
            f"[Ticket ID: {m.id}] (Similarity: {m.similarity_score:.2f})\n"
            f"Title: {m.title}\n"
            f"Resolution: {m.resolution_notes}"
            for m in qualifying
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                (
                    "human",
                    "Incoming Ticket:\nTitle: {title}\nDescription: {description}\n\n"
                    "Retrieved Historical Resolutions:\n{context}",
                ),
            ]
        )
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0,
        ).with_structured_output(StructuredResolution)
        chain = prompt | llm
        return chain.invoke(
            {
                "title": ticket.title,
                "description": ticket.description,
                "context": context_blocks,
            }
        )

    @staticmethod
    def _extractive_grounded_summary(qualifying: list) -> StructuredResolution:
        steps = "\n".join(
            f"{idx}. [{m.title}] {m.resolution_notes.strip()}"
            for idx, m in enumerate(qualifying, start=1)
        )
        top_score = max(m.similarity_score for m in qualifying)
        return StructuredResolution(
            suggested_fix=steps,
            sources=[m.id for m in qualifying],
            confidence_note=(
                f"Grounded in {len(qualifying)} resolved ticket(s) "
                f"(top similarity: {top_score:.2f}; extractive mode active without GEMINI_API_KEY)."
            ),
        )
