"use client";

import { useEffect } from "react";
import { ErrorState } from "./states";

/**
 * Shared body for every error.tsx. In production, Next.js hides the real
 * message of server errors from the browser, so we show a plain one and
 * log the details to the console for the team.
 */
export function RouteError({
  error,
  retry,
  title,
}: {
  error: unknown;
  retry: () => void;
  title: string;
}) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <ErrorState
      title={title}
      message="The server didn't answer. If you're running locally, check that the backend is up, then try again."
      onRetry={retry}
    />
  );
}
