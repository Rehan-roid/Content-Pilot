"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "./api";
import type { JobStatus } from "./types";

type JobResult = { status: JobStatus; progress: number; error: string | null };

/**
 * Starts a long backend job (video analysis, clip finding) and polls it
 * until it finishes. Returns the latest result plus helpers for the UI.
 */
export function useJob<T extends JobResult>(
  start: (form: FormData) => Promise<{ id: string }>,
  get: (id: string) => Promise<T>,
  intervalMs = 1500,
) {
  const [jobId, setJobId] = useState<string | null>(null);
  const [result, setResult] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const run = useCallback(
    async (form: FormData) => {
      setError(null);
      setResult(null);
      setStarting(true);
      try {
        const { id } = await start(form);
        setJobId(id);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Couldn't start. Try again.");
      } finally {
        setStarting(false);
      }
    },
    [start],
  );

  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;

    async function poll() {
      try {
        const next = await get(jobId!);
        if (cancelled) return;
        setResult(next);
        if (next.status === "failed") setError(next.error ?? "Processing failed.");
        if (next.status === "queued" || next.status === "processing") {
          timer.current = setTimeout(poll, intervalMs);
        }
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof ApiError ? err.message : "Lost contact with the server.");
      }
    }

    poll();
    return () => {
      cancelled = true;
      if (timer.current) clearTimeout(timer.current);
    };
  }, [jobId, get, intervalMs]);

  const reset = useCallback(() => {
    setJobId(null);
    setResult(null);
    setError(null);
  }, []);

  const working = starting || (jobId !== null && !error && result?.status !== "done");

  return { run, reset, result, error, working, started: jobId !== null || starting };
}
