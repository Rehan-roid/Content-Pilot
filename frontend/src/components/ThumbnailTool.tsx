"use client";

import { useEffect, useState, type ChangeEvent } from "react";
import { ApiError, checkThumbnail } from "@/lib/api";
import type { ThumbnailCheck } from "@/lib/types";
import { GuidePanel } from "./GuidePanel";
import { ErrorState, Skeleton } from "./states";
import { Card, Pill, SectionTitle, buttonClass } from "./ui";

const sizes = [
  { name: "Home feed", w: 320 },
  { name: "Search on a phone", w: 168 },
  { name: "Up next", w: 120 },
];

const statusTone = { pass: "good", warn: "warn", fail: "bad" } as const;
const statusLabel = { pass: "Good", warn: "Could improve", fail: "Fix this" };

export function ThumbnailTool() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [title, setTitle] = useState("");
  const [result, setResult] = useState<ThumbnailCheck | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);

  // Free the preview URL when the image changes or the page closes.
  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  function choose(e: ChangeEvent<HTMLInputElement>) {
    const next = e.target.files?.[0] ?? null;
    setFile(next);
    setResult(null);
    setError(null);
    setPreview(next ? URL.createObjectURL(next) : null);
  }

  async function check() {
    if (!file) return;
    setChecking(true);
    setError(null);
    try {
      const form = new FormData();
      form.set("image", file);
      if (title) form.set("title", title);
      setResult(await checkThumbnail(form));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The check didn't finish. Try again.");
    } finally {
      setChecking(false);
    }
  }

  return (
    <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_400px]">
      <div className="flex min-w-0 flex-col gap-5">
        <Card as="section" className="flex flex-wrap items-end gap-5">
          <div className="min-w-0 flex-[1_1_260px]">
            <label htmlFor="thumb" className="mb-2 block font-semibold">
              Thumbnail image
            </label>
            <input
              id="thumb"
              type="file"
              accept="image/png,image/jpeg,image/webp"
              onChange={choose}
              className="block w-full rounded-xl border border-dashed border-line bg-canvas px-4 py-8 file:mr-4 file:rounded-lg file:border-0 file:bg-ink file:px-4 file:py-2 file:font-semibold file:text-canvas"
            />
          </div>
          <div className="min-w-0 flex-[1_1_260px]">
            <label htmlFor="thumb-title" className="mb-2 block font-semibold">
              Title <span className="font-normal text-muted">(optional)</span>
            </label>
            <input
              id="thumb-title"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className="min-h-11 w-full rounded-xl border border-line bg-surface px-4"
            />
          </div>
          <button type="button" onClick={check} disabled={!file || checking} className={buttonClass("primary", "lg")}>
            {checking ? "Checking…" : "Check thumbnail"}
          </button>
        </Card>

        {preview && (
          <Card as="section">
            <SectionTitle>How it looks on YouTube</SectionTitle>
            <p className="mt-1 text-sm text-muted">Most views come from phones, where thumbnails are tiny.</p>
            <div className="mt-5 grid gap-4 sm:grid-cols-2">
              {(["light", "dark"] as const).map((theme) => (
                <div
                  key={theme}
                  className={`flex flex-wrap items-end gap-4 rounded-xl p-4 ${
                    theme === "light" ? "bg-white ring-1 ring-line" : "bg-[#0f0f0f]"
                  }`}
                >
                  {sizes.map((s) => (
                    <figure key={s.name} className="m-0">
                      <div
                        className="relative overflow-hidden rounded-lg"
                        style={{ width: s.w, aspectRatio: "16 / 9" }}
                      >
                        {/* eslint-disable-next-line @next/next/no-img-element -- a local blob preview, not a remote image */}
                        <img src={preview} alt="" className="h-full w-full object-cover" />
                        <span className="absolute bottom-1 right-1 rounded bg-black/80 px-1 text-[10px] font-semibold text-white">
                          12:34
                        </span>
                      </div>
                      <figcaption className={`mt-1 text-xs ${theme === "light" ? "text-muted" : "text-[#aaaaaa]"}`}>
                        {s.name}
                      </figcaption>
                    </figure>
                  ))}
                </div>
              ))}
            </div>
          </Card>
        )}

        {error && <ErrorState title="The check didn't finish" message={error} onRetry={check} />}

        {checking && <Skeleton className="h-72" />}

        {result && !checking && (
          <Card as="section">
            <div className="flex flex-wrap items-baseline justify-between gap-3">
              <SectionTitle>Checklist</SectionTitle>
              <p className="text-muted">
                Overall <strong className="font-display text-2xl text-ink">{result.overall}</strong> of 100
              </p>
            </div>
            <ul className="mt-4 flex flex-col divide-y divide-track">
              {result.checks.map((c) => (
                <li key={c.key} className="flex flex-wrap items-start gap-x-4 gap-y-1 py-3">
                  <span className="w-32 shrink-0">
                    <Pill tone={statusTone[c.status]}>{statusLabel[c.status]}</Pill>
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="block font-semibold">{c.label}</span>
                    <span className="text-sm text-muted">{c.detail}</span>
                  </span>
                </li>
              ))}
            </ul>
          </Card>
        )}
      </div>
      <GuidePanel
        title="What we check"
        items={[
          { title: "Readable on a phone", text: "Text and faces still read at the tiny size of search results." },
          { title: "One clear subject", text: "The eye lands on one thing, not five." },
          { title: "Short text", text: "Three words or fewer, and not a repeat of the title." },
          { title: "Expressive face", text: "Whether a face is there, and how clearly it shows emotion." },
          { title: "Stands out on light and dark", text: "Enough contrast on both YouTube themes." },
          { title: "Clear of the timestamp", text: "Nothing important under the duration badge in the corner." },
        ]}
        footer="Add your planned title to check that the thumbnail and title work together instead of repeating each other."
      />
    </div>
  );
}
