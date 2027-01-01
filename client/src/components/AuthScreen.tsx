import { useState, type FormEvent } from 'react';
import {
  ArrowRight,
  BookOpen,
  Eye,
  EyeOff,
  FileText,
  Loader2,
  Lock,
  Mail,
  Moon,
  ShieldCheck,
  Sun,
  User,
  Zap,
} from 'lucide-react';
import { isSupabaseConfigured, supabase } from '../lib/supabase';
import type { ThemeMode } from '../types';

interface AuthScreenProps {
  theme: ThemeMode;
  onToggleTheme: () => void;
  onAuthSuccess?: (message: string) => void;
}

const DEMO_EMAIL = (import.meta.env.VITE_DEMO_EMAIL as string | undefined)?.trim();
const DEMO_PASSWORD = (import.meta.env.VITE_DEMO_PASSWORD as string | undefined)?.trim();
const hasDemoAccount = Boolean(DEMO_EMAIL && DEMO_PASSWORD);

export function AuthScreen({
  theme,
  onToggleTheme,
  onAuthSuccess,
}: AuthScreenProps) {
  const [mode, setMode] = useState<'login' | 'signup'>('login');
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [demoLoading, setDemoLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  async function handleDemoSignIn() {
    if (!DEMO_EMAIL || !DEMO_PASSWORD) return;
    setError(null);
    setNotice(null);
    setDemoLoading(true);
    try {
      const { data, error: signInError } =
        await supabase.auth.signInWithPassword({
          email: DEMO_EMAIL,
          password: DEMO_PASSWORD,
        });
      if (signInError) throw signInError;
      const metaName = (data.user?.user_metadata?.full_name as string | undefined)?.trim();
      onAuthSuccess?.(
        metaName
          ? `Login successful! Welcome, ${metaName}.`
          : 'Login successful! Exploring demo account.',
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Demo sign-in failed.');
    } finally {
      setDemoLoading(false);
    }
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setNotice(null);
    setLoading(true);

    try {
      if (mode === 'login') {
        const { data, error: signInError } =
          await supabase.auth.signInWithPassword({
            email,
            password,
          });
        if (signInError) throw signInError;
        const metaName = (data.user?.user_metadata?.full_name as string | undefined)?.trim();
        onAuthSuccess?.(
          metaName
            ? `Login successful! Welcome back, ${metaName}.`
            : 'Login successful! Welcome back.',
        );
      } else {
        const trimmedName = fullName.trim();
        if (!trimmedName) {
          throw new Error('Please enter your full name.');
        }

        const { data, error: signUpError } = await supabase.auth.signUp({
          email,
          password,
          options: {
            data: {
              full_name: trimmedName,
            },
          },
        });
        if (signUpError) throw signUpError;

        if (data.session) {
          onAuthSuccess?.(
            `Registration successful! Welcome, ${trimmedName}.`,
          );
        } else {
          setNotice(
            'Registration successful! Check your inbox to confirm your email, then sign in.',
          );
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <div
      className="relative flex min-h-dvh w-full overflow-x-hidden"
      style={{ backgroundColor: 'var(--bg-app)', color: 'var(--text-primary)' }}
    >
      {/* Theme toggle floating button */}
      <button
        type="button"
        onClick={onToggleTheme}
        aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
        className="fixed right-4 top-4 z-20 flex h-9 w-9 items-center justify-center rounded-lg border transition cursor-pointer hover:opacity-90"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderColor: 'var(--border-subtle)',
          color: 'var(--text-secondary)',
        }}
      >
        {theme === 'dark' ? (
          <Sun className="h-4 w-4" />
        ) : (
          <Moon className="h-4 w-4" />
        )}
      </button>

      {/* Left flat editorial panel (desktop) */}
      <div
        className="relative hidden lg:flex lg:w-[50%] flex-col justify-between border-r p-12"
        style={{
          backgroundColor: 'var(--bg-sidebar)',
          borderColor: 'var(--border-subtle)',
        }}
      >

        {/* Brand mark */}
        <div className="relative flex items-center gap-3">
          <div
            className="flex h-10 w-10 items-center justify-center rounded-xl border"
            style={{
              backgroundColor: 'var(--accent-soft)',
              borderColor: 'var(--accent-border)',
              color: 'var(--accent)',
            }}
          >
            <FileText className="h-5 w-5" />
          </div>
          <div>
            <div className="text-base font-semibold tracking-tight">DocuChat</div>
            <div className="text-xs" style={{ color: 'var(--text-muted)' }}>
              Intelligent Document Assistant
            </div>
          </div>
        </div>

        {/* Center hero + live RAG preview card */}
        <div className="relative max-w-lg my-auto py-8">
          <h2 className="text-3xl font-semibold tracking-tight leading-[1.2] mb-4">
            Ask questions across your PDFs and verify every source.
          </h2>
          <p
            className="text-sm leading-relaxed mb-8"
            style={{ color: 'var(--text-secondary)' }}
          >
            Upload contracts, reports, or research papers and ask questions in
            plain language. Every answer is grounded in your files with exact
            page citations.
          </p>

          {/* Product preview card */}
          <div
            className="rounded-2xl border p-5 space-y-4"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-default)',
              boxShadow: 'var(--shadow-card)',
            }}
          >
            <div className="flex items-center justify-between text-xs">
              <div className="flex items-center gap-2">
                <FileText className="h-3.5 w-3.5" style={{ color: 'var(--accent)' }} />
                <span className="font-medium">Q3-Policy-Brief.pdf</span>
              </div>
              <span
                className="inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10.5px] font-medium"
                style={{
                  backgroundColor: 'var(--success-soft)',
                  color: 'var(--success)',
                }}
              >
                <span
                  className="h-1.5 w-1.5 rounded-full"
                  style={{ backgroundColor: 'var(--success)' }}
                />
                Indexed · 24 pages
              </span>
            </div>

            <div
              className="rounded-xl px-3.5 py-2.5 text-xs ml-auto max-w-[82%]"
              style={{
                backgroundColor: 'var(--user-bubble)',
                color: 'var(--user-bubble-text)',
              }}
            >
              What is the submission deadline for Phase 2 deliverables?
            </div>

            <div
              className="rounded-xl border p-3.5 text-xs leading-relaxed space-y-2.5"
              style={{
                backgroundColor: 'var(--bg-elevated)',
                borderColor: 'var(--border-subtle)',
                color: 'var(--text-primary)',
              }}
            >
              <p>
                Phase 2 deliverables must be submitted by{' '}
                <strong>October 15</strong>, including the security review and
                API benchmark report{' '}
                <span
                  className="inline-flex items-center rounded px-1.5 py-0.5 text-[10px] font-medium"
                  style={{
                    backgroundColor: 'var(--accent-soft)',
                    color: 'var(--accent)',
                    border: '1px solid var(--accent-border)',
                  }}
                >
                  p.11
                </span>
                .
              </p>
              <div
                className="flex items-center justify-between border-t pt-2 text-[10.5px]"
                style={{
                  borderColor: 'var(--border-subtle)',
                  color: 'var(--text-muted)',
                }}
              >
                <span className="flex items-center gap-1.5">
                  <BookOpen className="h-3 w-3" style={{ color: 'var(--accent)' }} />
                  3 sources cited
                </span>
                <span className="font-mono" style={{ color: 'var(--success)' }}>
                  91% match
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Footer trust highlights */}
        <div
          className="relative grid grid-cols-3 gap-4 border-t pt-6 text-xs"
          style={{ borderColor: 'var(--border-subtle)' }}
        >
          <div className="flex items-start gap-2">
            <BookOpen
              className="h-4 w-4 shrink-0 mt-0.5"
              style={{ color: 'var(--accent)' }}
            />
            <div>
              <div className="font-medium">Page citations</div>
              <div style={{ color: 'var(--text-muted)' }}>Verify every fact</div>
            </div>
          </div>
          <div className="flex items-start gap-2">
            <Zap
              className="h-4 w-4 shrink-0 mt-0.5"
              style={{ color: 'var(--accent)' }}
            />
            <div>
              <div className="font-medium">Live streaming</div>
              <div style={{ color: 'var(--text-muted)' }}>Groq fast inference</div>
            </div>
          </div>
          <div className="flex items-start gap-2">
            <ShieldCheck
              className="h-4 w-4 shrink-0 mt-0.5"
              style={{ color: 'var(--accent)' }}
            />
            <div>
              <div className="font-medium">Isolated storage</div>
              <div style={{ color: 'var(--text-muted)' }}>Postgres RLS</div>
            </div>
          </div>
        </div>
      </div>

      {/* Right auth form */}
      <div className="flex flex-1 flex-col items-center justify-center p-6 sm:p-10">
        <div className="w-full max-w-[390px] animate-fade-up">
          {/* Mobile brand header */}
          <div className="mb-8 flex items-center gap-3 lg:hidden">
            <div
              className="flex h-10 w-10 items-center justify-center rounded-xl border"
              style={{
                backgroundColor: 'var(--accent-soft)',
                borderColor: 'var(--accent-border)',
                color: 'var(--accent)',
              }}
            >
              <FileText className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold">DocuChat</h1>
              <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
                AI Document Assistant
              </p>
            </div>
          </div>

          <div className="mb-6">
            <h1 className="text-2xl font-semibold tracking-tight">
              {mode === 'login' ? 'Welcome back' : 'Create your account'}
            </h1>
            <p
              className="mt-1.5 text-sm"
              style={{ color: 'var(--text-secondary)' }}
            >
              {mode === 'login'
                ? 'Sign in to access your private document workspace.'
                : 'Start uploading and chatting with your PDFs in seconds.'}
            </p>
          </div>

          {!isSupabaseConfigured && (
            <div
              className="mb-5 rounded-xl border p-3.5 text-xs leading-relaxed"
              style={{
                backgroundColor: 'var(--warning-soft)',
                borderColor: 'color-mix(in srgb, var(--warning) 35%, transparent)',
                color: 'var(--warning)',
              }}
            >
              Add <code>VITE_SUPABASE_URL</code> and{' '}
              <code>VITE_SUPABASE_ANON_KEY</code> to <code>client/.env</code> to
              enable authentication.
            </div>
          )}

          {/* Segmented control */}
          <div
            className="mb-6 grid grid-cols-2 rounded-xl border p-1"
            style={{
              backgroundColor: 'var(--bg-elevated)',
              borderColor: 'var(--border-subtle)',
            }}
          >
            {(['login', 'signup'] as const).map((tab) => {
              const active = mode === tab;
              return (
                <button
                  key={tab}
                  type="button"
                  onClick={() => {
                    setMode(tab);
                    setError(null);
                    setNotice(null);
                  }}
                  className="rounded-lg py-2 text-xs font-semibold transition cursor-pointer"
                  style={{
                    backgroundColor: active ? 'var(--bg-surface)' : 'transparent',
                    color: active ? 'var(--text-primary)' : 'var(--text-muted)',
                    boxShadow: active ? '0 1px 3px rgba(0,0,0,0.12)' : 'none',
                  }}
                >
                  {tab === 'login' ? 'Sign in' : 'Create account'}
                </button>
              );
            })}
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === 'signup' && (
              <div>
                <label
                  htmlFor="auth-name"
                  className="mb-1.5 block text-xs font-medium"
                  style={{ color: 'var(--text-secondary)' }}
                >
                  Full name
                </label>
                <div className="relative">
                  <User
                    className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2"
                    style={{ color: 'var(--text-muted)' }}
                  />
                  <input
                    id="auth-name"
                    type="text"
                    autoComplete="name"
                    required
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Your full name"
                    className="w-full rounded-xl border py-2.5 pl-10 pr-3.5 text-sm transition focus:outline-none focus:ring-2"
                    style={{
                      backgroundColor: 'var(--bg-input)',
                      borderColor: 'var(--border-default)',
                      color: 'var(--text-primary)',
                    }}
                  />
                </div>
              </div>
            )}

            <div>
              <label
                htmlFor="auth-email"
                className="mb-1.5 block text-xs font-medium"
                style={{ color: 'var(--text-secondary)' }}
              >
                Email address
              </label>
              <div className="relative">
                <Mail
                  className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2"
                  style={{ color: 'var(--text-muted)' }}
                />
                <input
                  id="auth-email"
                  type="email"
                  autoComplete="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="name@company.com"
                  className="w-full rounded-xl border py-2.5 pl-10 pr-3.5 text-sm transition focus:outline-none focus:ring-2"
                  style={{
                    backgroundColor: 'var(--bg-input)',
                    borderColor: 'var(--border-default)',
                    color: 'var(--text-primary)',
                  }}
                />
              </div>
            </div>

            <div>
              <label
                htmlFor="auth-password"
                className="mb-1.5 block text-xs font-medium"
                style={{ color: 'var(--text-secondary)' }}
              >
                Password
              </label>
              <div className="relative">
                <Lock
                  className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2"
                  style={{ color: 'var(--text-muted)' }}
                />
                <input
                  id="auth-password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete={
                    mode === 'login' ? 'current-password' : 'new-password'
                  }
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full rounded-xl border py-2.5 pl-10 pr-10 text-sm transition focus:outline-none focus:ring-2"
                  style={{
                    backgroundColor: 'var(--bg-input)',
                    borderColor: 'var(--border-default)',
                    color: 'var(--text-primary)',
                  }}
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((prev) => !prev)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 p-0.5 transition hover:opacity-100 opacity-70 cursor-pointer"
                  style={{ color: 'var(--text-muted)' }}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? (
                    <EyeOff className="h-4 w-4" />
                  ) : (
                    <Eye className="h-4 w-4" />
                  )}
                </button>
              </div>
              {mode === 'signup' && (
                <p
                  className="mt-1.5 text-[11px]"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Use at least 6 characters.
                </p>
              )}
            </div>

            {error && (
              <div
                className="rounded-xl border px-3.5 py-2.5 text-xs leading-relaxed"
                style={{
                  backgroundColor: 'var(--danger-soft)',
                  borderColor: 'color-mix(in srgb, var(--danger) 35%, transparent)',
                  color: 'var(--danger)',
                }}
              >
                {error}
              </div>
            )}

            {notice && (
              <div
                className="rounded-xl border px-3.5 py-2.5 text-xs leading-relaxed"
                style={{
                  backgroundColor: 'var(--success-soft)',
                  borderColor: 'color-mix(in srgb, var(--success) 35%, transparent)',
                  color: 'var(--success)',
                }}
              >
                {notice}
              </div>
            )}

            <button
              type="submit"
              disabled={loading || demoLoading || !isSupabaseConfigured}
              className="mt-2 flex w-full items-center justify-center gap-2 rounded-xl py-2.5 text-sm font-semibold transition cursor-pointer disabled:cursor-not-allowed disabled:opacity-50"
              style={{
                backgroundColor: 'var(--accent)',
                color: 'var(--accent-contrast)',
              }}
            >
              {loading && <Loader2 className="h-4 w-4 animate-spin" />}
              {mode === 'login' ? 'Sign in to workspace' : 'Create free account'}
            </button>
          </form>

          {hasDemoAccount && isSupabaseConfigured && (
            <div className="mt-5">
              <div className="relative mb-4 flex items-center">
                <div
                  className="flex-1 border-t"
                  style={{ borderColor: 'var(--border-subtle)' }}
                />
                <span
                  className="mx-3 text-[11px]"
                  style={{ color: 'var(--text-muted)' }}
                >
                  or explore instantly
                </span>
                <div
                  className="flex-1 border-t"
                  style={{ borderColor: 'var(--border-subtle)' }}
                />
              </div>

              <button
                type="button"
                disabled={loading || demoLoading}
                onClick={handleDemoSignIn}
                className="flex w-full items-center justify-center gap-2 rounded-xl border py-2.5 text-sm font-medium transition cursor-pointer disabled:cursor-not-allowed disabled:opacity-50 hover:opacity-90"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-default)',
                  color: 'var(--text-primary)',
                }}
              >
                {demoLoading ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <ArrowRight className="h-4 w-4" />
                )}
                Try demo account
              </button>
            </div>
          )}

          <p
            className="mt-6 text-center text-[11px]"
            style={{ color: 'var(--text-muted)' }}
          >
            Built with React · Express · TypeScript · PostgreSQL (pgvector) · Groq
          </p>
        </div>
      </div>
    </div>
  );
}
