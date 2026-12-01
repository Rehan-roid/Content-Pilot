/**
 * Loading, empty and error states. Every screen that talks to the backend
 * uses these, because the API is remote and can be slow or fail.
 */
import type { ReactNode } from "react";
import { USE_MOCKS } from "@/lib/config";
import { buttonClass } from "./ui";

export function Skeleton({ className = "" }: { className?: string }) {
  return <div aria-hidden="true" className={`animate-pulse rounded-xl bg-track ${className}`} />;
}

export function ErrorState({
  title = "This didn't load",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div role="alert" className="rounded-2xl border border-bad-soft bg-surface p-6">
      <h2 className="font-display text-xl font-extrabold">{title}</h2>
      <p className="mt-2 max-w-prose text-muted">{message}</p>
      {onRetry && (
        <button type="button" onClick={onRetry} className={`${buttonClass("secondary")} mt-4`}>
          Try again
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-2xl border border-dashed border-line p-8 text-center">
      <h2 className="font-display text-xl font-extrabold">{title}</h2>
      {children && <div className="mx-auto mt-2 max-w-prose text-muted">{children}</div>}
    </div>
  );
}

export function ProgressBar({ value, label }: { value: number; label: string }) {
  const pct = Math.round(value * 100);
  return (
    <div>
      <div className="mb-2 flex justify-between text-sm font-semibold">
        <span>{label}</span>
        <span>{pct}%</span>
      </div>
      <div
        className="h-2.5 rounded-full bg-track"
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
      >
        <div className="h-full rounded-full bg-ink transition-[width] duration-500" style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

/** Shown on every screen while sample data is in use. */
export function SampleDataBanner() {
  if (!USE_MOCKS) return null;
  return (
    <p className="mb-6 rounded-xl bg-marigold-soft px-4 py-2.5 text-sm text-marigold-ink">
      <strong>Sample data.</strong> These ideas and numbers are made up for building the UI. Set{" "}
      <code>NEXT_PUBLIC_API_URL</code> to use the real backend.
    </p>
  );
}
