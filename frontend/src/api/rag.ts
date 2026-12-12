import { getApiClient } from '../lib/apiClient';
import type {
  ConversationDetailResponse,
  ConversationListResponse,
  RagChatRequest,
  RagChatResponse,
  RagSearchRequest,
  RagSearchResponse,
} from '../types/api';

export async function searchDocuments(
  payload: RagSearchRequest,
): Promise<RagSearchResponse> {
  const response = await getApiClient().post<RagSearchResponse>(
    '/api/v1/rag/search',
    payload,
  );
  return response.data;
}

export async function sendRagChat(payload: RagChatRequest): Promise<RagChatResponse> {
  const response = await getApiClient().post<RagChatResponse>(
    '/api/v1/rag/chat',
    payload,
    { timeout: 60_000 },
  );
  return response.data;
}

export async function listConversations(): Promise<ConversationListResponse> {
  const response = await getApiClient().get<ConversationListResponse>(
    '/api/v1/rag/conversations',
  );
  return response.data;
}

export async function getConversationDetail(
  conversationId: string,
): Promise<ConversationDetailResponse> {
  const response = await getApiClient().get<ConversationDetailResponse>(
    `/api/v1/rag/conversations/${encodeURIComponent(conversationId)}`,
  );
  return response.data;
}

export async function deleteConversation(conversationId: string): Promise<void> {
  await getApiClient().delete(
    `/api/v1/rag/conversations/${encodeURIComponent(conversationId)}`,
  );
}
