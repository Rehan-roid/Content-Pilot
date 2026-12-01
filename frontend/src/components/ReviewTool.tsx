"use client";

import { useState, type FormEvent } from "react";
import { getAnalysis, startAnalysis } from "@/lib/api";
import { formatTime } from "@/lib/format";
import type { AnalysisResult } from "@/lib/types";
import { useJob } from "@/lib/useJob";
import { DropOffTimeline } from "./DropOffTimeline";
import { GuidePanel } from "./GuidePanel";
import { ScoreBreakdown } from "./ScoreBreakdown";
import { ErrorState, ProgressBar } from "./states";
import { Card, SectionTitle, buttonClass } from "./ui";

const MAX_MB = 500;

export function ReviewTool() {
  const [mode, setMode] = useState<"video" | "script">("video");
  const [formError, setFormError] = useState<string | null>(null);
  const job = useJob<AnalysisResult>(startAnalysis, getAnalysis);

  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const file = form.get("file");
    if (mode === "video") {
      if (!(file instanceof File) || file.size === 0) return setFormError("Choose a video file first.");
      if (file.size > MAX_MB * 1024 * 1024) return setFormError(`Videos up to ${MAX_MB} MB for now.`);
      form.delete("script");
    } else {
      if (!String(form.get("script") ?? "").trim()) return setFormError("Paste your script first.");
      form.delete("file");
    }
    setFormError(null);
    job.run(form);
  }

  const result = job.result;

  if (result?.status === "done") {
    return <ReviewResult result={result} onReset={job.reset} />;
  }

  if (job.started && !job.error) {
    return (
      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_400px]">
        <Card>
          <ProgressBar
            value={result?.progress ?? 0}
            label={result?.status === "processing" ? "Watching your video…" : "Getting ready…"}
          />
          <p className="mt-3 text-sm text-muted">
            This takes about a minute for a 10-minute video. You can leave this page open.
          </p>
        </Card>
        {guide}
      </div>
    );
  }

  return (
    <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_400px]">
      <div className="flex min-w-0 flex-col gap-5">
        {job.error && <ErrorState title="The review didn't finish" message={job.error} onRetry={job.reset} />}

        <Card as="section">
          <form onSubmit={submit} className="flex flex-col gap-5" noValidate>
            <fieldset>
              <legend className="mb-2 font-semibold">What do you have?</legend>
              <div className="inline-flex rounded-xl bg-chip p-1">
                {(
                  [
                    ["video", "A video"],
                    ["script", "Just a script"],
                  ] as const
                ).map(([value, label]) => (
                  <label
                    key={value}
                    className={`cursor-pointer rounded-lg px-4 py-2 font-medium ${
                      mode === value ? "bg-surface text-ink shadow-sm" : "text-muted"
                    }`}
                  >
                    <input
                      type="radio"
                      name="mode"
                      value={value}
                      checked={mode === value}
                      onChange={() => setMode(value)}
                      className="sr-only"
                    />
                    {label}
                  </label>
                ))}
              </div>
            </fieldset>

            {mode === "video" ? (
              <div>
                <label htmlFor="file" className="mb-2 block font-semibold">
                  Video file
                </label>
                <input
                  id="file"
                  name="file"
                  type="file"
                  accept="video/*"
                  className="block w-full rounded-xl border border-dashed border-line bg-canvas px-4 py-8 file:mr-4 file:rounded-lg file:border-0 file:bg-ink file:px-4 file:py-2 file:font-semibold file:text-canvas"
                />
                <p className="mt-1.5 text-sm text-muted">Up to {MAX_MB} MB. MP4 or MOV works best.</p>
              </div>
            ) : (
              <div>
                <label htmlFor="script" className="mb-2 block font-semibold">
                  Script
                </label>
                <textarea
                  id="script"
                  name="script"
                  rows={8}
                  placeholder="Paste your script. A quick check before you film."
                  className="w-full rounded-xl border border-line bg-surface p-4"
                />
              </div>
            )}

            <div>
              <label htmlFor="title" className="mb-2 block font-semibold">
                Planned title <span className="font-normal text-muted">(optional)</span>
              </label>
              <input
                id="title"
                name="title"
                type="text"
                className="min-h-11 w-full rounded-xl border border-line bg-surface px-4"
              />
            </div>

            {formError && (
              <p role="alert" className="text-sm text-bad">
                {formError}
              </p>
            )}

            <button type="submit" disabled={job.working} className={`${buttonClass("primary", "lg")} self-start`}>
              Review my draft
            </button>
          </form>
        </Card>
      </div>
      {guide}
    </div>
  );
}

const guide = (
  <GuidePanel
    title="What you’ll get"
    items={[
      {
        title: "A potential score out of 100",
        text: "Built from five parts: hook, pacing, title and thumbnail fit, topic demand, and audio and visuals.",
      },
      {
        title: "Fixes with timestamps",
        text: "The changes that matter most first, each tied to a moment in the video.",
      },
      {
        title: "Where viewers might leave",
        text: "A timeline of risky stretches, with the reason and a fix for each one.",
      },
      { title: "What’s already working", text: "So you keep the parts that hold attention when you edit." },
    ]}
    footer="Only have a script? Paste it before you film to check the hook, pacing and title promise."
  />
);

function ReviewResult({ result, onReset }: { result: AnalysisResult; onReset: () => void }) {
  const fixes = [...result.fixes].sort((a, b) => a.priority - b.priority);

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap gap-5">
        <Card as="section" className="flex flex-[1_1_220px] flex-col justify-center">
          <h2 className="text-sm font-semibold text-muted">Potential score</h2>
          <p className="font-display text-7xl font-extrabold leading-none">{result.overall_score}</p>
          <p className="mt-3 text-sm text-muted">
            How closely this follows patterns that tend to perform. It isn’t a view prediction.
          </p>
        </Card>
        <Card as="section" className="min-w-0 flex-[999_1_420px]">
          <SectionTitle>Fix these first</SectionTitle>
          <ol className="mt-3 flex flex-col gap-3">
            {fixes.map((f) => (
              <li key={`${f.at_s}-${f.text}`} className="flex gap-3">
                <span className="w-12 shrink-0 font-semibold tabular-nums">{formatTime(f.at_s)}</span>
                <span>{f.text}</span>
              </li>
            ))}
          </ol>
        </Card>
      </div>

      <Card as="section">
        <SectionTitle>Where viewers might leave</SectionTitle>
        <p className="mb-5 mt-1 text-sm text-muted">
          Predicted from the content, not real retention. Connect YouTube Analytics after publishing to compare.
        </p>
        <DropOffTimeline segments={result.dropoff} duration={result.duration_s} />
      </Card>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card as="section">
          <SectionTitle>Score breakdown</SectionTitle>
          <div className="mt-4">
            <ScoreBreakdown parts={result.breakdown} />
          </div>
        </Card>
        <Card as="section">
          <SectionTitle>What’s working</SectionTitle>
          <ul className="mt-3 flex flex-col gap-3">
            {result.strengths.map((s) => (
              <li key={`${s.at_s}-${s.text}`} className="flex gap-3">
                <span className="w-12 shrink-0 font-semibold tabular-nums">{formatTime(s.at_s)}</span>
                <span>{s.text}</span>
              </li>
            ))}
          </ul>
        </Card>
      </div>

      <button type="button" onClick={onReset} className={`${buttonClass("secondary")} self-start`}>
        Review another draft
      </button>
    </div>
  );
}
