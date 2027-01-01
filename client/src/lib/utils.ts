import type { ConversationItem } from '../types';

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 KB';
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(kb < 10 ? 1 : 0)} KB`;
  return `${(kb / 1024).toFixed(1)} MB`;
}

export function formatTime(iso?: string): string {
  if (!iso) return '';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

export interface ConversationGroup {
  label: string;
  items: ConversationItem[];
}

export function groupConversationsByDate(
  conversations: ConversationItem[],
): ConversationGroup[] {
  const now = new Date();
  const startOfToday = new Date(
    now.getFullYear(),
    now.getMonth(),
    now.getDate(),
  ).getTime();
  const dayMs = 86_400_000;

  const buckets: Record<string, ConversationItem[]> = {
    Today: [],
    Yesterday: [],
    'Previous 7 days': [],
    Older: [],
  };

  for (const convo of conversations) {
    const ts = new Date(convo.updated_at || convo.created_at).getTime();
    if (ts >= startOfToday) {
      buckets.Today.push(convo);
    } else if (ts >= startOfToday - dayMs) {
      buckets.Yesterday.push(convo);
    } else if (ts >= startOfToday - 7 * dayMs) {
      buckets['Previous 7 days'].push(convo);
    } else {
      buckets.Older.push(convo);
    }
  }

  return Object.entries(buckets)
    .filter(([, items]) => items.length > 0)
    .map(([label, items]) => ({ label, items }));
}

export function getInitials(nameOrEmail: string): string {
  const cleaned = nameOrEmail.trim();
  if (!cleaned) return 'U';

  // If it looks like a full name (no '@'), take first letters of up to 2 words
  if (!cleaned.includes('@')) {
    const words = cleaned.split(/\s+/).filter(Boolean);
    if (words.length >= 2) {
      return (words[0][0] + words[words.length - 1][0]).toUpperCase();
    }
    return words[0].slice(0, 2).toUpperCase();
  }

  const prefix = cleaned.split('@')[0] || 'U';
  const parts = prefix.split(/[._-]/).filter(Boolean);
  if (parts.length >= 2) {
    return (parts[0][0] + parts[1][0]).toUpperCase();
  }
  return prefix.slice(0, 2).toUpperCase();
}
