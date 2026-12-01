"use client";

import { RouteError } from "@/components/RouteError";

export default function TodayError({ error, retry }: { error: unknown; retry: () => void }) {
  return <RouteError error={error} retry={retry} title="Today's ideas didn't load" />;
}
