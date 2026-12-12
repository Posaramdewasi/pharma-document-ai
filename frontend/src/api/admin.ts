import { getApiClient } from '../lib/apiClient';
import type {
  AdminProfileListResponse,
  AdminRoleUpdateRequest,
  UserProfileResponse,
} from '../types/api';

export async function listAdminUsers(): Promise<AdminProfileListResponse> {
  const response = await getApiClient().get<AdminProfileListResponse>('/api/v1/admin/users');
  return response.data;
}

export async function updateAdminUserRole(
  userId: string,
  payload: AdminRoleUpdateRequest,
): Promise<UserProfileResponse> {
  const response = await getApiClient().patch<UserProfileResponse>(
    `/api/v1/admin/users/${encodeURIComponent(userId)}/role`,
    payload,
  );
  return response.data;
}
