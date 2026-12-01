"use client";

import { useActionState } from "react";
import { useFormStatus } from "react-dom";
import { googleSignInAction, signInAction, type SignInState } from "@/app/actions";
import { buttonClass } from "./ui";

const initial: SignInState = { error: null, email: "" };

function GoogleButton() {
  // useFormStatus reads the pending state of the <form> this button sits in.
  const { pending } = useFormStatus();
  return (
    <button type="submit" disabled={pending} className={`${buttonClass("secondary", "lg")} w-full`}>
      {pending ? "Opening Google…" : "Continue with Google"}
    </button>
  );
}

export function SignInForm({ sampleMode }: { sampleMode: boolean }) {
  const [state, action, pending] = useActionState(signInAction, initial);

  return (
    <div className="flex flex-col gap-5">
      <form action={googleSignInAction}>
        <GoogleButton />
      </form>
      <p className="text-center text-sm text-muted">
        Google sign-in also lets you connect YouTube Analytics later.
      </p>

      <div className="flex items-center gap-3 text-sm text-muted" aria-hidden="true">
        <span className="h-px flex-1 bg-line" />
        or
        <span className="h-px flex-1 bg-line" />
      </div>

      <form action={action} className="flex flex-col gap-4" noValidate>
        <div>
          <label htmlFor="email" className="mb-2 block font-semibold">
            Email
          </label>
          <input
            id="email"
            name="email"
            type="email"
            autoComplete="email"
            required
            defaultValue={state.email}
            className="min-h-12 w-full rounded-xl border border-line bg-surface px-4 text-base"
          />
        </div>
        <div>
          <label htmlFor="password" className="mb-2 block font-semibold">
            Password
          </label>
          <input
            id="password"
            name="password"
            type="password"
            autoComplete="current-password"
            required
            minLength={8}
            className="min-h-12 w-full rounded-xl border border-line bg-surface px-4 text-base"
          />
        </div>
        {state.error && (
          <p role="alert" className="text-sm text-bad">
            {state.error}
          </p>
        )}
        <button type="submit" disabled={pending} className={buttonClass("primary", "lg")}>
          {pending ? "Signing in…" : "Sign in"}
        </button>
        {sampleMode && (
          <p className="text-sm text-muted">Sample mode: any email and a password of 8+ characters work.</p>
        )}
      </form>
    </div>
  );
}
