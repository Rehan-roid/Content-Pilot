"use client";

import { RouteError } from "@/components/RouteError";

export default function AccountError({ error, retry }: { error: unknown; retry: () => void }) {
  return <RouteError error={error} retry={retry} title="Your account didn’t load" />;
}
