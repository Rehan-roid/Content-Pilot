"use client";

import { useSearchParams } from "next/navigation";

/** Shown when Google sign-in sends the creator back with ?error=google. */
export function GoogleErrorNotice() {
  const params = useSearchParams();
  if (params.get("error") !== "google") return null;
  return (
    <p role="alert" className="mb-5 rounded-xl bg-bad-soft px-4 py-3 text-sm text-bad">
      Google sign-in didn’t finish. Try again, or sign in with email.
    </p>
  );
}
