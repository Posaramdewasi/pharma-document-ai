/**
 * TypeScript API contracts matching FastAPI Pydantic schemas (`backend/app/schemas/`).
 *
 * Uses string literal unions instead of runtime `enum` to satisfy
 * `erasableSyntaxOnly` and `verbatimModuleSyntax`.
 */

export type UserRole = 'admin' | 'employee';

export type DocumentStatus =
  | 'pending'
  | 'processing'
  | 'ready'
  | 'failed'
  | 'archived';

export type PermissionLevel = 'read' | 'write' | 'admin';

export type IngestionJobStatus =
  | 'queued'
  | 'processing'
  | 'succeeded'
  | 'failed'
  | 'cancelled';

export type MessageRole = 'user' | 'assistant' | 'system';

// ---------------------------------------------------------------------------
// Auth & Admin (`auth.py`, `admin.py`)
// ---------------------------------------------------------------------------

export interface UserProfileResponse {
  id: string;
  full_name: string | null;
  role: UserRole;
  created_at: string | null;
  updated_at: string | null;
}

export interface AdminRoleUpdateRequest {
  role: UserRole;
}

export interface AdminProfileListResponse {
  items: UserProfileResponse[];
  total: number;
}

// ---------------------------------------------------------------------------
// Documents, Permissions & Ingestion (`documents.py`)
// ---------------------------------------------------------------------------

export interface DocumentResponse {
  id: string;
  owner_id: string;
  title: string;
  original_filename: string;
  mime_type: string;
  file_size: number;
  status: DocumentStatus;
  created_at: string;
  updated_at: string;
}

export interface DocumentListResponse {
  items: DocumentResponse[];
  total: number;
}

export interface DocumentUpdateRequest {
  title: string;
}

export interface DocumentDownloadResponse {
  document_id: string;
  signed_url: string;
  expires_in: number;
}

export interface DocumentArchiveResponse {
  document: DocumentResponse;
  message: string;
}

export interface PermissionCreateRequest {
  user_id: string;
  permission_level?: PermissionLevel;
}

export interface PermissionUpdateRequest {
  permission_level: PermissionLevel;
}

export interface PermissionResponse {
  id: string;
  document_id: string;
  user_id: string;
  granted_by: string;
  permission_level: PermissionLevel;
  created_at: string;
}

export interface PermissionListResponse {
  document_id: string;
  items: PermissionResponse[];
  total: number;
}

export interface IngestionJobResponse {
  id: string;
  document_id: string;
  status: IngestionJobStatus;
  attempts: number;
  error_message: string | null;
  next_retry_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface DocumentProcessingStatusResponse {
  document_id: string;
  document_status: DocumentStatus;
  latest_job: IngestionJobResponse | null;
}

export interface RetryIngestionResponse {
  document_id: string;
  document_status: DocumentStatus;
  job: IngestionJobResponse;
}

// ---------------------------------------------------------------------------
// RAG Search, Grounded Q&A & Conversations (`rag.py`)
// ---------------------------------------------------------------------------

export interface RagSearchRequest {
  query: string;
  top_k?: number | null;
  min_similarity?: number | null;
  document_ids?: string[] | null;
}

export interface RagSearchChunkResponse {
  chunk_id: string;
  document_id: string;
  document_title: string;
  original_filename: string;
  mime_type: string;
  chunk_index: number;
  chunk_text: string;
  similarity: number;
  page_number: number | null;
  section: string | null;
  paragraph_start: number | null;
  paragraph_end: number | null;
  embedding_model: string | null;
}

export interface RagSearchResponse {
  query: string;
  items: RagSearchChunkResponse[];
  total: number;
}

export interface RagChatRequest {
  question: string;
  conversation_id?: string | null;
  top_k?: number | null;
  min_similarity?: number | null;
  document_ids?: string[] | null;
}

export interface CitationResponse {
  citation_number: number;
  chunk_id: string;
  document_id: string;
  document_title: string;
  original_filename: string;
  mime_type: string;
  chunk_index: number;
  similarity: number;
  excerpt: string;
  chunk_text?: string;
  page_number: number | null;
  section: string | null;
  paragraph_start: number | null;
  paragraph_end: number | null;
}

export interface RagChatResponse {
  conversation_id: string;
  user_message_id: string;
  assistant_message_id: string;
  answer: string;
  citations: CitationResponse[];
  insufficient_evidence: boolean;
  provider: string | null;
  model: string | null;
}

export interface ConversationSummaryResponse {
  id: string;
  user_id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  items: ConversationSummaryResponse[];
  total: number;
}

export interface MessageResponse {
  id: string;
  conversation_id: string;
  role: MessageRole;
  content: string;
  created_at: string;
}

export interface ConversationDetailResponse {
  conversation: ConversationSummaryResponse;
  messages: MessageResponse[];
}
