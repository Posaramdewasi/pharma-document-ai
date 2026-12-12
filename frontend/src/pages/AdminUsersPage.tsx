import { useCallback, useEffect, useMemo, useState } from 'react';

import { listAdminUsers, updateAdminUserRole } from '../api/admin';
import { useAuth } from '../auth/useAuth';
import { ConfirmDialog } from '../components/ui/ConfirmDialog';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorAlert } from '../components/ui/ErrorAlert';
import { LoadingSpinner } from '../components/ui/LoadingSpinner';
import { StatusBadge } from '../components/ui/StatusBadge';
import { normalizeApiError } from '../lib/apiClient';
import type { UserProfileResponse, UserRole } from '../types/api';
import { formatTimestamp } from '../utils/format';

export function AdminUsersPage() {
  const { profile: currentUser, refreshProfile } = useAuth();
  const [users, setUsers] = useState<UserProfileResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [reloadTick, setReloadTick] = useState(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');

  const [pendingRoleChange, setPendingRoleChange] = useState<{
    user: UserProfileResponse;
    targetRole: UserRole;
  } | null>(null);
  const [updatingRole, setUpdatingRole] = useState(false);

  const loadUsers = useCallback(() => {
    setLoading(true);
    setReloadTick((n) => n + 1);
  }, []);

  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const res = await listAdminUsers();
        if (!active) {
          return;
        }
        setUsers(res.items);
        setErrorMessage(null);
      } catch (err) {
        if (!active) {
          return;
        }
        setErrorMessage(normalizeApiError(err).message);
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    })();
    return () => {
      active = false;
    };
  }, [reloadTick]);

  const filteredUsers = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) {
      return users;
    }
    return users.filter(
      (u) =>
        (u.full_name ?? '').toLowerCase().includes(q) ||
        u.id.toLowerCase().includes(q) ||
        u.role.toLowerCase().includes(q),
    );
  }, [users, searchQuery]);

  const handleConfirmRoleChange = async () => {
    if (!pendingRoleChange) {
      return;
    }
    setUpdatingRole(true);
    setActionError(null);
    setActionSuccess(null);

    try {
      const updated = await updateAdminUserRole(pendingRoleChange.user.id, {
        role: pendingRoleChange.targetRole,
      });
      setUsers((prev) => prev.map((u) => (u.id === updated.id ? updated : u)));
      setActionSuccess(
        `Updated role for ${updated.full_name || updated.id} to ${updated.role}.`,
      );
      if (currentUser && updated.id === currentUser.id) {
        await refreshProfile();
      }
      setPendingRoleChange(null);
    } catch (err) {
      setActionError(normalizeApiError(err).message);
      setPendingRoleChange(null);
    } finally {
      setUpdatingRole(false);
    }
  };

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1>User & Role Management</h1>
          <p className="muted-text">
            View provisioned profiles and manage authoritative workspace roles.
          </p>
        </div>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={loading}
          onClick={() => void loadUsers()}
        >
          Refresh
        </button>
      </div>

      {errorMessage ? (
        <ErrorAlert
          title="Unable to load users"
          message={errorMessage}
          onRetry={() => void loadUsers()}
        />
      ) : null}

      {actionError ? (
        <ErrorAlert
          title="Role update rejected"
          message={actionError}
          onDismiss={() => setActionError(null)}
        />
      ) : null}

      {actionSuccess ? (
        <div className="alert-banner alert-info" role="status" aria-live="polite">
          <div className="alert-content">
            <p className="alert-message">{actionSuccess}</p>
          </div>
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={() => setActionSuccess(null)}
          >
            Dismiss
          </button>
        </div>
      ) : null}

      <div className="panel toolbar-panel">
        <div className="form-field">
          <label htmlFor="admin-user-search">Filter provisioned users</label>
          <input
            id="admin-user-search"
            type="search"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search by full name, user UUID, or role"
          />
        </div>
      </div>

      {loading ? (
        <div className="panel">
          <LoadingSpinner label="Loading provisioned profiles..." size="lg" />
        </div>
      ) : filteredUsers.length === 0 ? (
        <div className="panel">
          <EmptyState
            title="No matching user profiles"
            description="No provisioned user profiles matched your filter criteria."
          />
        </div>
      ) : (
        <>
          <div className="panel table-panel desktop-only">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Full Name</th>
                  <th>User UUID</th>
                  <th>Role</th>
                  <th>Created</th>
                  <th>Updated</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {filteredUsers.map((user) => {
                  const nextRole: UserRole =
                    user.role === 'admin' ? 'employee' : 'admin';
                  const isSelf = currentUser?.id === user.id;
                  return (
                    <tr key={user.id}>
                      <td>
                        {user.full_name || '—'}
                        {isSelf ? ' (You)' : ''}
                      </td>
                      <td className="mono-cell">{user.id}</td>
                      <td>
                        <StatusBadge value={user.role} />
                      </td>
                      <td>{formatTimestamp(user.created_at)}</td>
                      <td>{formatTimestamp(user.updated_at)}</td>
                      <td>
                        <button
                          type="button"
                          className="btn btn-sm btn-secondary"
                          onClick={() =>
                            setPendingRoleChange({ user, targetRole: nextRole })
                          }
                        >
                          {nextRole === 'admin'
                            ? 'Promote to Admin'
                            : 'Demote to Employee'}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="mobile-card-list mobile-only">
            {filteredUsers.map((user) => {
              const nextRole: UserRole =
                user.role === 'admin' ? 'employee' : 'admin';
              const isSelf = currentUser?.id === user.id;
              return (
                <article key={user.id} className="panel mobile-doc-card">
                  <div className="mobile-card-top">
                    <strong>
                      {user.full_name || 'Unnamed User'}
                      {isSelf ? ' (You)' : ''}
                    </strong>
                    <StatusBadge value={user.role} />
                  </div>
                  <p className="mono-cell">{user.id}</p>
                  <p className="item-subtext">
                    Created {formatTimestamp(user.created_at)} · Updated{' '}
                    {formatTimestamp(user.updated_at)}
                  </p>
                  <div className="mobile-card-actions">
                    <button
                      type="button"
                      className="btn btn-sm btn-secondary"
                      onClick={() =>
                        setPendingRoleChange({ user, targetRole: nextRole })
                      }
                    >
                      {nextRole === 'admin'
                        ? 'Promote to Admin'
                        : 'Demote to Employee'}
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </>
      )}

      <ConfirmDialog
        open={pendingRoleChange !== null}
        title="Confirm role change"
        description={
          pendingRoleChange
            ? `Change role for "${pendingRoleChange.user.full_name || pendingRoleChange.user.id}" from ${pendingRoleChange.user.role} to ${pendingRoleChange.targetRole}? Backend policy enforces self-demotion and last-admin safeguards.`
            : ''
        }
        confirmLabel="Update Role"
        destructive={pendingRoleChange?.targetRole === 'employee'}
        busy={updatingRole}
        onCancel={() => setPendingRoleChange(null)}
        onConfirm={() => void handleConfirmRoleChange()}
      />
    </div>
  );
}
