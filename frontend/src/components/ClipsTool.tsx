"use client";

import { useState, type FormEvent } from "react";
import { getClips, startClips } from "@/lib/api";
import { formatTime } from "@/lib/format";
import type { ClipsResult } from "@/lib/types";
import { useJob } from "@/lib/useJob";
import { CopyButton } from "./CopyButton";
import { GuidePanel } from "./GuidePanel";
import { EmptyState, ErrorState, ProgressBar } from "./states";
import { Card, Pill, buttonClass } from "./ui";

export function ClipsTool() {
  const [formError, setFormError] = useState<string | null>(null);
  const job = useJob<ClipsResult>(startClips, getClips);

  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const file = form.get("file");
    if (!(file instanceof File) || file.size === 0) return setFormError("Choose a video file first.");
    setFormError(null);
    job.run(form);
  }

  const result = job.result;

  if (result?.status === "done") {
    return (
      <div className="flex flex-col gap-5">
        {result.clips.length === 0 ? (
          <EmptyState title="No strong clips found">
            None of the moments stood on their own. Videos with clear stories or reveals give better clips.
          </EmptyState>
        ) : (
          <ol className="flex flex-col gap-4">
            {result.clips.map((clip) => (
              <li key={clip.id}>
                <Card as="article" className="flex flex-wrap gap-5">
                  <div className="flex w-28 shrink-0 flex-col gap-1">
                    <span className="font-display text-3xl font-extrabold">{clip.score}</span>
                    <span className="text-sm text-muted tabular-nums">
                      {formatTime(clip.start_s)} to {formatTime(clip.end_s)}
                    </span>
                    <span className="text-sm text-muted">{Math.round(clip.end_s - clip.start_s)} s</span>
                  </div>
                  {clip.preview_url && (
                    <div className="w-full max-w-xs shrink-0 overflow-hidden rounded-xl bg-black sm:w-48">
                      <video
                        className="aspect-[9/16] w-full object-contain"
                        controls
                        playsInline
                        preload="metadata"
                        src={clip.preview_url}
                        aria-label={`Preview: ${clip.title}`}
                      />
                    </div>
                  )}
                  <div className="min-w-0 flex-1">
                    <h2 className="font-display text-xl font-extrabold">{clip.title}</h2>
                    <p className="mt-1">
                      <span className="font-semibold">Hook: </span>
                      {clip.hook}
                    </p>
                    <div className="mt-3 flex flex-wrap gap-2">
                      {clip.hashtags.map((h) => (
                        <Pill key={h}>{h}</Pill>
                      ))}
                    </div>
                  </div>
                  <div className="self-start">
                    <div className="flex flex-wrap gap-2">
                      {clip.download_url && (
                        <a href={clip.download_url} download className={buttonClass("secondary")}>
                          Download MP4
                        </a>
                      )}
                      <CopyButton
                        text={`${clip.title}\n\n${clip.hook}\n\n${clip.hashtags.join(" ")}`}
                        variant="secondary"
                      />
                    </div>
                  </div>
                </Card>
              </li>
            ))}
          </ol>
        )}
        <button type="button" onClick={job.reset} className={`${buttonClass("secondary")} self-start`}>
          Use another video
        </button>
      </div>
    );
  }

  if (job.started && !job.error) {
    return (
      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_400px]">
        <Card>
          <ProgressBar value={result?.progress ?? 0} label="Finding moments and rendering MP4 clips…" />
          <p className="mt-3 text-sm text-muted">Long videos take a few minutes. Your clips will be playable here when they finish.</p>
        </Card>
        {guide}
      </div>
    );
  }

  return (
    <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_400px]">
      <div className="flex min-w-0 flex-col gap-5">
        {job.error && <ErrorState title="Clip finding didn't finish" message={job.error} onRetry={job.reset} />}
        <Card as="section">
          <form onSubmit={submit} className="flex flex-col gap-5" noValidate>
            <div>
              <label htmlFor="clip-file" className="mb-2 block font-semibold">
                Long video
              </label>
              <input
                id="clip-file"
                name="file"
                type="file"
                accept="video/*"
                className="block w-full rounded-xl border border-dashed border-line bg-canvas px-4 py-8 file:mr-4 file:rounded-lg file:border-0 file:bg-ink file:px-4 file:py-2 file:font-semibold file:text-canvas"
              />
            </div>
            {formError && (
              <p role="alert" className="text-sm text-bad">
                {formError}
              </p>
            )}
            <button type="submit" disabled={job.working} className={`${buttonClass("primary", "lg")} self-start`}>
              Find clips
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
    title="How clips are picked"
    items={[
      {
        title: "Moments that stand alone",
        text: "A story, reveal or answer that makes sense without the rest of the video.",
      },
      { title: "A hook in the first second", text: "Each clip gets a new opening line written for Shorts viewers." },
      { title: "The right length", text: "Usually 25–60 seconds, cut at natural pauses." },
      { title: "Ready to post", text: "A title, hashtags and a score for each clip, best first." },
    ]}
    footer="Videos with a clear story or several reveals give the most clips."
  />
);
