"use client";

import { RouteError } from "@/components/RouteError";

export default function KitError({ error, retry }: { error: unknown; retry: () => void }) {
  return <RouteError error={error} retry={retry} title="The content kit didn't load" />;
}
