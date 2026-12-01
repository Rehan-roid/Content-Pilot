import type { ScorePart } from "@/lib/types";

function tone(score: number) {
  if (score >= 75) return "bg-ink";
  if (score >= 60) return "bg-steel";
  return "bg-marigold";
}

/** Shows how an overall score was built, part by part. */
export function ScoreBreakdown({ parts }: { parts: ScorePart[] }) {
  return (
    <ul className="flex flex-col gap-4">
      {parts.map((p) => (
        <li key={p.key}>
          <div className="mb-1.5 flex items-baseline justify-between gap-3">
            <span className="font-semibold">{p.label}</span>
            <span className="font-display text-lg font-extrabold">{p.score}</span>
          </div>
          <div
            className="h-2 rounded-full bg-track"
            role="meter"
            aria-label={p.label}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={p.score}
          >
            <div className={`h-full rounded-full ${tone(p.score)}`} style={{ width: `${p.score}%` }} />
          </div>
          <p className="mt-1.5 text-sm text-muted">{p.note}</p>
        </li>
      ))}
    </ul>
  );
}
