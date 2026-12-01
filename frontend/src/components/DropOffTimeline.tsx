"use client";

import { useState } from "react";
import { formatTime } from "@/lib/format";
import type { DropOffSegment } from "@/lib/types";

const riskStyle = {
  low: { bar: "bg-good-soft", label: "Low risk" },
  medium: { bar: "bg-marigold", label: "Medium risk" },
  high: { bar: "bg-bad", label: "High risk" },
};

/**
 * The video as a timeline, coloured by how likely viewers are to leave.
 * Click a segment to see why and what to change.
 */
export function DropOffTimeline({
  segments,
  duration,
}: {
  segments: DropOffSegment[];
  duration: number;
}) {
  const firstRisky = segments.findIndex((s) => s.risk === "high");
  const [selected, setSelected] = useState(firstRisky === -1 ? 0 : firstRisky);
  const current = segments[selected];

  if (segments.length === 0 || duration <= 0) return null;

  return (
    <div>
      <div className="flex h-14 gap-0.5 overflow-hidden rounded-xl" role="group" aria-label="Drop-off timeline">
        {segments.map((seg, i) => {
          const width = ((seg.end_s - seg.start_s) / duration) * 100;
          const isSelected = i === selected;
          return (
            <button
              key={`${seg.start_s}-${seg.end_s}`}
              type="button"
              onClick={() => setSelected(i)}
              aria-pressed={isSelected}
              aria-label={`${formatTime(seg.start_s)} to ${formatTime(seg.end_s)}, ${riskStyle[seg.risk].label}: ${seg.reason}`}
              className={`relative h-full min-w-2 ${riskStyle[seg.risk].bar} transition-opacity ${
                isSelected ? "opacity-100 ring-3 ring-inset ring-ink" : "opacity-80 hover:opacity-100"
              }`}
              style={{ width: `${width}%` }}
            />
          );
        })}
      </div>
      <div className="mt-1.5 flex justify-between text-xs text-muted">
        <span>0:00</span>
        <span>{formatTime(duration / 2)}</span>
        <span>{formatTime(duration)}</span>
      </div>

      <div className="mt-4 flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted">
        {(["low", "medium", "high"] as const).map((r) => (
          <span key={r} className="flex items-center gap-2">
            <span aria-hidden="true" className={`h-3 w-3 rounded-sm ${riskStyle[r].bar}`} />
            {riskStyle[r].label}
          </span>
        ))}
      </div>

      {current && (
        <div className="mt-5 rounded-xl bg-chip p-4" aria-live="polite">
          <p className="text-sm font-semibold text-muted">
            {formatTime(current.start_s)} to {formatTime(current.end_s)}, {riskStyle[current.risk].label.toLowerCase()}
          </p>
          <p className="mt-1 font-medium">{current.reason}</p>
          {current.fix && (
            <p className="mt-1">
              <span className="font-semibold">Fix: </span>
              {current.fix}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
