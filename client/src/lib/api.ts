import type {
  ChatMessage,
  Citation,
  ConversationItem,
  DocumentItem,
  SearchMode,
} from '../types';

function resolveApiUrl(): string {
  const configured = (import.meta.env.VITE_API_URL as string | undefined)
    ?.trim()
    .replace(/\/$/, '');

  // In local dev, route localhost API calls through Vite's /api proxy so
  // mobile devices on the same Wi-Fi work without LAN IP or CORS issues.
  if (import.meta.env.DEV) {
    const isLocalhost =
      !configured ||
      configured.includes('://localhost') ||
      configured.includes('://127.0.0.1');
    if (isLocalhost) return '';
  }

  return configured || 'http://localhost:4000';
}

const API_URL = resolveApiUrl();

async function apiRequest<T>(
  path: string,
  token: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers);
  headers.set('Authorization', `Bearer ${token}`);

  if (options.body && !(options.body instanceof FormData)) {
    headers.set('Content-Type', 'application/json');
  }

  const response = await fetch(`${API_URL}${path}`, {
    ...options,
    headers,
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const errBody = (await response.json()) as { error?: string };
      if (errBody.error) message = errBody.error;
    } catch {
      // ignore json parse error
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export async function fetchDocuments(token: string): Promise<DocumentItem[]> {
  const data = await apiRequest<{ documents: DocumentItem[] }>(
    '/api/documents',
    token,
  );
  return data.documents;
}

export async function uploadDocument(
  token: string,
  file: File,
): Promise<DocumentItem> {
  const formData = new FormData();
  formData.append('file', file);

  const data = await apiRequest<{ document: DocumentItem }>(
    '/api/documents',
    token,
    {
      method: 'POST',
      body: formData,
    },
  );
  return data.document;
}

export async function fetchDocumentSignedUrl(
  token: string,
  id: string,
): Promise<{ id: string; title: string; fileName: string; url: string }> {
  return apiRequest<{ id: string; title: string; fileName: string; url: string }>(
    `/api/documents/${id}/url`,
    token,
  );
}

export async function deleteDocument(token: string, id: string): Promise<void> {
  await apiRequest<{ deleted: boolean }>(`/api/documents/${id}`, token, {
    method: 'DELETE',
  });
}

export async function fetchConversations(
  token: string,
): Promise<ConversationItem[]> {
  const data = await apiRequest<{ conversations: ConversationItem[] }>(
    '/api/conversations',
    token,
  );
  return data.conversations;
}

export async function fetchMessages(
  token: string,
  conversationId: string,
): Promise<ChatMessage[]> {
  const data = await apiRequest<{ messages: ChatMessage[] }>(
    `/api/conversations/${conversationId}/messages`,
    token,
  );
  return data.messages;
}

export async function deleteConversation(
  token: string,
  id: string,
): Promise<void> {
  await apiRequest<{ deleted: boolean }>(`/api/conversations/${id}`, token, {
    method: 'DELETE',
  });
}

export interface StreamChatCallbacks {
  onMeta: (payload: {
    conversationId: string;
    citations: Citation[];
    searchMode?: SearchMode;
  }) => void;
  onToken: (token: string) => void;
  onDone: (payload: {
    conversationId: string;
    messageId: string | null;
    citations: Citation[];
    searchMode?: SearchMode;
  }) => void;
  onError: (message: string) => void;
}

export async function streamChat(
  token: string,
  body: {
    question: string;
    conversationId?: string;
    documentId?: string | null;
    searchMode?: SearchMode;
  },
  callbacks: StreamChatCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_URL}/api/chat`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${token}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(body),
    signal,
  });

  if (!response.ok || !response.body) {
    let message = `Chat request failed (${response.status})`;
    try {
      const errBody = (await response.json()) as { error?: string };
      if (errBody.error) message = errBody.error;
    } catch {
      // ignore json parse error
    }
    throw new Error(message);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split('\n\n');
    buffer = events.pop() ?? '';

    for (const rawEvent of events) {
      const lines = rawEvent.split('\n');
      let eventName = 'message';
      let dataLine = '';

      for (const line of lines) {
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLine = line.slice(5).trim();
        }
      }

      if (!dataLine) continue;

      const parsed = JSON.parse(dataLine);
      if (eventName === 'meta') {
        callbacks.onMeta(parsed);
      } else if (eventName === 'token') {
        callbacks.onToken(parsed.token as string);
      } else if (eventName === 'done') {
        callbacks.onDone(parsed);
      } else if (eventName === 'error') {
        callbacks.onError(parsed.error as string);
      }
    }
  }
}
