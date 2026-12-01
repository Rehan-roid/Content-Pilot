"use client";

import { useActionState } from "react";
import { connectChannelAction, type ConnectState } from "@/app/actions";
import { buttonClass } from "./ui";

const initial: ConnectState = { error: null, url: "" };

export function ConnectForm() {
  const [state, action, pending] = useActionState(connectChannelAction, initial);

  return (
    <form action={action} className="flex flex-col gap-5">
      <div>
        <label htmlFor="url" className="mb-2 block font-semibold">
          Your YouTube channel
        </label>
        <input
          id="url"
          name="url"
          type="text"
          inputMode="url"
          autoComplete="url"
          required
          defaultValue={state.url}
          placeholder="youtube.com/@yourname"
          aria-invalid={state.error ? true : undefined}
          aria-describedby={state.error ? "url-error" : undefined}
          className="min-h-12 w-full rounded-xl border border-line bg-surface px-4 text-base placeholder:text-steel"
        />
        {state.error && (
          <p id="url-error" className="mt-2 text-sm text-bad">
            {state.error}
          </p>
        )}
      </div>

      <fieldset>
        <legend className="mb-2 font-semibold">Language you create in</legend>
        <div className="flex flex-wrap gap-2">
          {["English", "Hindi", "Hinglish"].map((lang) => (
            <label
              key={lang}
              className="flex min-h-11 cursor-pointer items-center gap-2 rounded-xl border border-line bg-surface px-4 has-checked:border-ink has-checked:bg-chip"
            >
              <input
                type="radio"
                name="language"
                value={lang}
                defaultChecked={lang === "Hinglish"}
                className="accent-ink"
              />
              {lang}
            </label>
          ))}
        </div>
      </fieldset>

      <button type="submit" disabled={pending} className={buttonClass("primary", "lg")}>
        {pending ? "Reading your channel…" : "Show today's ideas"}
      </button>
    </form>
  );
}
