import { useState, type ReactNode } from 'react';
import { Check, Copy } from 'lucide-react';

interface MarkdownRendererProps {
  content: string;
  onPageClick?: (pageNumber: number) => void;
}

function CodeBlock({ language, code }: { language: string; code: string }) {
  const [copied, setCopied] = useState(false);

  function handleCopy() {
    navigator.clipboard.writeText(code).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }

  return (
    <div
      className="my-3 overflow-hidden rounded-xl border"
      style={{
        borderColor: 'var(--border-default)',
        backgroundColor: 'var(--code-bg)',
      }}
    >
      <div
        className="flex items-center justify-between border-b px-3.5 py-1.5 text-[11px]"
        style={{
          borderColor: 'var(--border-subtle)',
          color: 'var(--text-muted)',
        }}
      >
        <span className="font-mono uppercase tracking-wider">
          {language || 'code'}
        </span>
        <button
          type="button"
          onClick={handleCopy}
          className="flex items-center gap-1 rounded px-1.5 py-0.5 transition hover:opacity-100 opacity-80"
          style={{ color: copied ? 'var(--success)' : 'var(--text-secondary)' }}
          aria-label="Copy code block"
        >
          {copied ? (
            <>
              <Check className="h-3 w-3" /> Copied
            </>
          ) : (
            <>
              <Copy className="h-3 w-3" /> Copy
            </>
          )}
        </button>
      </div>
      <pre
        className="overflow-x-auto p-3.5 text-[12.5px] leading-relaxed"
        style={{ color: 'var(--text-primary)' }}
      >
        <code>{code}</code>
      </pre>
    </div>
  );
}

/**
 * Renders inline formatting safely using React elements:
 * `code`, **bold**, *italic*, and clickable (Page N) citation pills.
 */
function renderInline(
  text: string,
  onPageClick?: (pageNumber: number) => void,
  keyPrefix = 'in',
): ReactNode[] {
  const pattern =
    /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*|[\[(]Page\s+(\d+)[\])])/gi;
  const parts: ReactNode[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let tokenIdx = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }

    const raw = match[0];
    const pageNum = match[2];
    const key = `${keyPrefix}-${tokenIdx++}`;

    if (pageNum) {
      const page = Number.parseInt(pageNum, 10);
      parts.push(
        <button
          key={key}
          type="button"
          onClick={() => onPageClick?.(page)}
          className="mx-0.5 inline-flex items-center rounded-md border px-1.5 py-0.5 text-[11px] font-medium leading-none align-baseline transition cursor-pointer hover:brightness-110"
          style={{
            backgroundColor: 'var(--accent-soft)',
            borderColor: 'var(--accent-border)',
            color: 'var(--accent)',
          }}
          title={`Inspect source from Page ${page}`}
        >
          p.{page}
        </button>,
      );
    } else if (raw.startsWith('`') && raw.endsWith('`')) {
      parts.push(
        <code
          key={key}
          className="rounded-md px-1.5 py-0.5 text-[12.5px]"
          style={{
            backgroundColor: 'var(--code-bg)',
            color: 'var(--text-primary)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          {raw.slice(1, -1)}
        </code>,
      );
    } else if (raw.startsWith('**') && raw.endsWith('**')) {
      parts.push(
        <strong
          key={key}
          className="font-semibold"
          style={{ color: 'var(--text-primary)' }}
        >
          {raw.slice(2, -2)}
        </strong>,
      );
    } else if (raw.startsWith('*') && raw.endsWith('*')) {
      parts.push(
        <em key={key} className="italic">
          {raw.slice(1, -1)}
        </em>,
      );
    } else {
      parts.push(raw);
    }

    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }

  return parts;
}

export function MarkdownRenderer({
  content,
  onPageClick,
}: MarkdownRendererProps) {
  const blocks: ReactNode[] = [];
  const lines = content.split('\n');
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Fenced code block
    if (line.trim().startsWith('```')) {
      const language = line.trim().slice(3).trim();
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i += 1;
      }
      blocks.push(
        <CodeBlock
          key={`code-${i}`}
          language={language}
          code={codeLines.join('\n')}
        />,
      );
      i += 1;
      continue;
    }

    // Blank line
    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Horizontal rule
    if (/^(-{3,}|\*{3,})$/.test(line.trim())) {
      blocks.push(
        <hr
          key={`hr-${i}`}
          className="my-4"
          style={{ borderColor: 'var(--border-subtle)' }}
        />,
      );
      i += 1;
      continue;
    }

    // Headings
    const headingMatch = /^(#{1,3})\s+(.+)$/.exec(line);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const text = headingMatch[2];
      const cls =
        level === 1
          ? 'text-lg font-semibold mt-4 mb-2'
          : level === 2
            ? 'text-[15px] font-semibold mt-3.5 mb-1.5'
            : 'text-sm font-semibold mt-3 mb-1';
      blocks.push(
        <div
          key={`h-${i}`}
          className={cls}
          style={{ color: 'var(--text-primary)' }}
        >
          {renderInline(text, onPageClick, `h-${i}`)}
        </div>,
      );
      i += 1;
      continue;
    }

    // Blockquote
    if (line.trim().startsWith('>')) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
        i += 1;
      }
      blocks.push(
        <blockquote
          key={`bq-${i}`}
          className="my-2.5 border-l-2 pl-3.5 py-0.5 italic"
          style={{
            borderColor: 'var(--accent)',
            color: 'var(--text-secondary)',
          }}
        >
          {renderInline(quoteLines.join(' '), onPageClick, `bq-${i}`)}
        </blockquote>,
      );
      continue;
    }

    // Unordered list
    if (/^\s*[-*•]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*•]\s+/, ''));
        i += 1;
      }
      blocks.push(
        <ul key={`ul-${i}`} className="my-2 space-y-1.5 pl-5 list-disc">
          {items.map((item, idx) => (
            <li key={idx} className="leading-relaxed pl-0.5">
              {renderInline(item, onPageClick, `ul-${i}-${idx}`)}
            </li>
          ))}
        </ul>,
      );
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
        i += 1;
      }
      blocks.push(
        <ol key={`ol-${i}`} className="my-2 space-y-1.5 pl-5 list-decimal">
          {items.map((item, idx) => (
            <li key={idx} className="leading-relaxed pl-0.5">
              {renderInline(item, onPageClick, `ol-${i}-${idx}`)}
            </li>
          ))}
        </ol>,
      );
      continue;
    }

    // Paragraph (collect consecutive plain lines)
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith('```') &&
      !lines[i].trim().startsWith('>') &&
      !/^(#{1,3})\s+/.test(lines[i]) &&
      !/^\s*[-*•]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i += 1;
    }

    blocks.push(
      <p key={`p-${i}`} className="my-2 first:mt-0 last:mb-0 leading-[1.68]">
        {renderInline(paraLines.join(' '), onPageClick, `p-${i}`)}
      </p>,
    );
  }

  return <div className="text-[14px] break-words">{blocks}</div>;
}
