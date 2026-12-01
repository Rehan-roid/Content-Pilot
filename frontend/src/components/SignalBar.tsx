import type { Signal } from "@/lib/types";

const fills = {
  demand: "bg-ink",
  competition: "bg-steel",
  earning: "bg-marigold",
};

/** A labelled bar for one 0–1 signal. The signature element of the UI. */
export function SignalBar({
  name,
  signal,
  kind,
  compact = false,
}: {
  name: string;
  signal: Signal;
  kind: keyof typeof fills;
  compact?: boolean;
}) {
  const pct = Math.round(Math.max(0, Math.min(1, signal.value)) * 100);
  return (
    <div>
      {compact ? (
        <div className="mb-1.5 text-xs leading-tight">
          <span className="block text-muted">{name}</span>
          <span className="block font-semibold">{signal.label}</span>
        </div>
      ) : (
        <div className="mb-1.5 flex justify-between text-[13px] font-semibold">
          <span>{name}</span>
          <span>{signal.label}</span>
        </div>
      )}
      <div
        className={`rounded-full bg-track ${compact ? "h-1.5" : "h-2.5"}`}
        role="meter"
        aria-label={name}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={pct}
        aria-valuetext={signal.label}
      >
        <div className={`h-full rounded-full ${fills[kind]}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}
