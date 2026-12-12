import type {
  DocumentStatus,
  IngestionJobStatus,
  PermissionLevel,
  UserRole,
} from '../../types/api';

type BadgeValue = DocumentStatus | IngestionJobStatus | PermissionLevel | UserRole;

const BADGE_VARIANTS: Record<string, { label: string; tone: string }> = {
  ready: { label: 'Ready', tone: 'success' },
  succeeded: { label: 'Succeeded', tone: 'success' },
  pending: { label: 'Pending', tone: 'warning' },
  queued: { label: 'Queued', tone: 'warning' },
  processing: { label: 'Processing', tone: 'info' },
  failed: { label: 'Failed', tone: 'danger' },
  archived: { label: 'Archived', tone: 'neutral' },
  cancelled: { label: 'Cancelled', tone: 'neutral' },
  admin: { label: 'Admin', tone: 'primary' },
  employee: { label: 'Employee', tone: 'neutral' },
  read: { label: 'Read', tone: 'neutral' },
  write: { label: 'Write', tone: 'info' },
};

interface StatusBadgeProps {
  readonly value: BadgeValue;
}

export function StatusBadge({ value }: StatusBadgeProps) {
  const entry = BADGE_VARIANTS[value] ?? { label: value, tone: 'neutral' };
  return <span className={`status-badge badge-${entry.tone}`}>{entry.label}</span>;
}
