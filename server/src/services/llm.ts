import Groq from 'groq-sdk';
import { env } from '../config/env.js';
import type { MatchedChunk } from '../types/index.js';

let cachedGroq: Groq | null = null;

function getGroqClient(): Groq {
  if (cachedGroq) return cachedGroq;

  if (!env.GROQ_API_KEY) {
    throw new Error('Missing GROQ_API_KEY environment variable.');
  }

  cachedGroq = new Groq({ apiKey: env.GROQ_API_KEY });
  return cachedGroq;
}

export interface ChatHistoryTurn {
  role: 'user' | 'assistant';
  content: string;
}

export function buildContextPrompt(chunks: MatchedChunk[]): string {
  if (chunks.length === 0) {
    return 'No relevant context was found in the selected documents.';
  }

  return chunks
    .map(
      (chunk, idx) =>
        `[Source ${idx + 1} | ${chunk.document_title} — Page ${chunk.page_number}]\n${chunk.content}`,
    )
    .join('\n\n---\n\n');
}

export function buildMessages(
  question: string,
  chunks: MatchedChunk[],
  history: ChatHistoryTurn[] = [],
): Groq.Chat.ChatCompletionMessageParam[] {
  const context = buildContextPrompt(chunks);

  const systemPrompt = [
    'You are DocuChat, a precise AI document assistant.',
    'Answer strictly using the supplied document context.',
    'Rules:',
    '1. If the answer is not in the context, clearly say: "I could not find that in your uploaded documents."',
    '2. Cite page numbers inline like (Page 3) when referencing specific facts.',
    '3. Be concise, clear, and well-structured.',
  ].join('\n');

  const recentHistory = history.slice(-6).map((turn) => ({
    role: turn.role,
    content: turn.content,
  }));

  return [
    { role: 'system', content: systemPrompt },
    ...recentHistory,
    {
      role: 'user',
      content: `Document Context:\n${context}\n\nQuestion: ${question}`,
    },
  ];
}

export async function* streamAnswer(
  question: string,
  chunks: MatchedChunk[],
  history: ChatHistoryTurn[] = [],
): AsyncGenerator<string> {
  const groq = getGroqClient();
  const messages = buildMessages(question, chunks, history);

  const completion = await groq.chat.completions.create({
    model: env.GROQ_MODEL,
    messages,
    temperature: 0.2,
    max_tokens: 1024,
    stream: true,
  });

  for await (const part of completion) {
    const token = part.choices[0]?.delta?.content;
    if (token) {
      yield token;
    }
  }
}
