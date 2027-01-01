import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react';
import type { ToastItem } from '../types';

interface ToastStackProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

export function ToastStack({ toasts, onDismiss }: ToastStackProps) {
  if (toasts.length === 0) return null;

  return (
    <div
      className="fixed top-16 sm:top-auto sm:bottom-4 left-3 right-3 sm:left-auto sm:right-4 z-50 flex flex-col gap-2 sm:max-w-sm sm:w-full pointer-events-none"
      aria-live="polite"
    >
      {toasts.map((toast) => {
        const icon =
          toast.type === 'success' ? (
            <CheckCircle2
              className="h-4 w-4 shrink-0"
              style={{ color: 'var(--success)' }}
            />
          ) : toast.type === 'error' ? (
            <AlertCircle
              className="h-4 w-4 shrink-0"
              style={{ color: 'var(--danger)' }}
            />
          ) : (
            <Info
              className="h-4 w-4 shrink-0"
              style={{ color: 'var(--accent)' }}
            />
          );

        return (
          <div
            key={toast.id}
            className="animate-toast-in pointer-events-auto flex items-start gap-2.5 rounded-xl border px-3.5 py-3 text-xs backdrop-blur-md"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor:
                toast.type === 'error'
                  ? 'color-mix(in srgb, var(--danger) 40%, var(--border-subtle))'
                  : toast.type === 'success'
                    ? 'color-mix(in srgb, var(--success) 40%, var(--border-subtle))'
                    : 'var(--border-default)',
              color: 'var(--text-primary)',
              boxShadow: 'var(--shadow-pop)',
            }}
          >
            <div className="mt-0.5">{icon}</div>
            <p className="flex-1 leading-relaxed">{toast.message}</p>
            <button
              type="button"
              onClick={() => onDismiss(toast.id)}
              className="rounded p-0.5 opacity-60 hover:opacity-100 transition cursor-pointer"
              aria-label="Dismiss notification"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
