"""Semantic vector search, grounded RAG Q&A chat, and conversation endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_current_user, get_rag_service
from app.models.domain import (
    CitationReference,
    ConversationRecord,
    MessageRecord,
    RetrievedChunk,
    UserProfile,
)
from app.schemas.rag import (
    CitationResponse,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationSummaryResponse,
    MessageResponse,
    RagChatRequest,
    RagChatResponse,
    RagSearchChunkResponse,
    RagSearchRequest,
    RagSearchResponse,
)
from app.services.rag import RagService

router = APIRouter(prefix="/rag", tags=["rag"])


def _to_search_chunk_response(chunk: RetrievedChunk) -> RagSearchChunkResponse:
    return RagSearchChunkResponse(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        document_title=chunk.document_title,
        original_filename=chunk.original_filename,
        mime_type=chunk.mime_type,
        chunk_index=chunk.chunk_index,
        chunk_text=chunk.chunk_text,
        similarity=chunk.similarity,
        page_number=chunk.page_number,
        section=chunk.section,
        paragraph_start=chunk.paragraph_start,
        paragraph_end=chunk.paragraph_end,
        embedding_model=chunk.embedding_model,
    )


def _to_citation_response(citation: CitationReference) -> CitationResponse:
    return CitationResponse(
        citation_number=citation.citation_number,
        chunk_id=citation.chunk_id,
        document_id=citation.document_id,
        document_title=citation.document_title,
        original_filename=citation.original_filename,
        mime_type=citation.mime_type,
        chunk_index=citation.chunk_index,
        similarity=citation.similarity,
        excerpt=citation.excerpt,
        chunk_text=citation.chunk_text,
        page_number=citation.page_number,
        section=citation.section,
        paragraph_start=citation.paragraph_start,
        paragraph_end=citation.paragraph_end,
    )


def _to_conversation_summary(conv: ConversationRecord) -> ConversationSummaryResponse:
    return ConversationSummaryResponse(
        id=conv.id,
        user_id=conv.user_id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


def _to_message_response(msg: MessageRecord) -> MessageResponse:
    return MessageResponse(
        id=msg.id,
        conversation_id=msg.conversation_id,
        role=msg.role,
        content=msg.content,
        created_at=msg.created_at,
    )


@router.post(
    "/search",
    response_model=RagSearchResponse,
    summary="Semantic vector search across authorized ready documents",
)
def search_documents(
    payload: RagSearchRequest,
    current_user: UserProfile = Depends(get_current_user),
    rag_service: RagService = Depends(get_rag_service),
) -> RagSearchResponse:
    """Embed query with Voyage AI (`query` input_type) and run permission-filtered pgvector search."""
    hits = rag_service.search(
        actor=current_user,
        query=payload.query,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
        document_ids=payload.document_ids,
    )
    items = [_to_search_chunk_response(hit) for hit in hits]
    return RagSearchResponse(query=payload.query, items=items, total=len(items))


@router.post(
    "/chat",
    response_model=RagChatResponse,
    summary="Ask a grounded pharmaceutical question across authorized ready documents",
)
def rag_chat(
    payload: RagChatRequest,
    current_user: UserProfile = Depends(get_current_user),
    rag_service: RagService = Depends(get_rag_service),
) -> RagChatResponse:
    """Retrieve authorized chunks, generate a grounded LLM answer with citations, and save history."""
    result = rag_service.chat(
        actor=current_user,
        question=payload.question,
        conversation_id=payload.conversation_id,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
        document_ids=payload.document_ids,
    )
    return RagChatResponse(
        conversation_id=result.conversation_id,
        user_message_id=result.user_message_id,
        assistant_message_id=result.assistant_message_id,
        answer=result.answer,
        citations=[_to_citation_response(c) for c in result.citations],
        insufficient_evidence=result.insufficient_evidence,
        provider=result.provider,
        model=result.model,
    )


@router.get(
    "/conversations",
    response_model=ConversationListResponse,
    summary="List caller's RAG Q&A conversations",
)
def list_conversations(
    current_user: UserProfile = Depends(get_current_user),
    rag_service: RagService = Depends(get_rag_service),
) -> ConversationListResponse:
    """Return conversations owned by the authenticated user."""
    items = [
        _to_conversation_summary(conv)
        for conv in rag_service.list_conversations(actor=current_user)
    ]
    return ConversationListResponse(items=items, total=len(items))


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Get a caller-owned conversation and its messages",
)
def get_conversation(
    conversation_id: UUID,
    current_user: UserProfile = Depends(get_current_user),
    rag_service: RagService = Depends(get_rag_service),
) -> ConversationDetailResponse:
    """Return a caller-owned conversation and ordered message turns."""
    conv, messages = rag_service.get_conversation_detail(
        actor=current_user,
        conversation_id=conversation_id,
    )
    return ConversationDetailResponse(
        conversation=_to_conversation_summary(conv),
        messages=[_to_message_response(m) for m in messages],
    )


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a caller-owned conversation",
)
def delete_conversation(
    conversation_id: UUID,
    current_user: UserProfile = Depends(get_current_user),
    rag_service: RagService = Depends(get_rag_service),
) -> Response:
    """Delete a caller-owned conversation and its messages."""
    rag_service.delete_conversation(
        actor=current_user,
        conversation_id=conversation_id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
