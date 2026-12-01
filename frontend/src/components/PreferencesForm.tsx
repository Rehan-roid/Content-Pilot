"use client";

import { useActionState } from "react";
import { savePreferencesAction, type PreferencesState } from "@/app/actions";
import type { Goal, Preferences } from "@/lib/types";
import { ThemeToggle } from "./ThemeToggle";
import { buttonClass } from "./ui";

const goals: { value: Goal; label: string; hint: string }[] = [
  { value: "grow", label: "Grow subscribers", hint: "Favour ideas with high demand" },
  { value: "earn", label: "Earn more", hint: "Favour higher-paying topics" },
  { value: "consistency", label: "Post consistently", hint: "Favour ideas that are quick to make" },
];

const times = ["06:00", "07:00", "08:00", "09:00", "12:00", "18:00", "21:00"];

const initial: PreferencesState = { status: "idle", message: null };

const fieldClass = "min-h-11 w-full rounded-xl border border-line bg-surface px-4";
const optionClass =
  "flex min-h-11 cursor-pointer items-center gap-2 rounded-xl border border-line bg-surface px-4 has-checked:border-ink has-checked:bg-chip";

export function PreferencesForm({ prefs }: { prefs: Preferences }) {
  const [state, action, pending] = useActionState(savePreferencesAction, initial);

  return (
    <form action={action} className="flex flex-col gap-6">
      <div>
        <label htmlFor="niche" className="mb-2 block font-semibold">
          Your niche
        </label>
        <input id="niche" name="niche" defaultValue={prefs.niche} required className={fieldClass} />
        <p className="mt-1.5 text-sm text-muted">A few words, like “Indian history” or “budget travel in Kerala”.</p>
      </div>

      <fieldset>
        <legend className="mb-2 font-semibold">Language you create in</legend>
        <div className="flex flex-wrap gap-2">
          {(["English", "Hindi", "Hinglish"] as const).map((lang) => (
            <label key={lang} className={optionClass}>
              <input
                type="radio"
                name="language"
                value={lang}
                defaultChecked={prefs.language === lang}
                className="accent-ink"
              />
              {lang}
            </label>
          ))}
        </div>
      </fieldset>

      <fieldset>
        <legend className="mb-2 font-semibold">Main goal</legend>
        <div className="grid gap-2 sm:grid-cols-3">
          {goals.map((g) => (
            <label key={g.value} className={`${optionClass} items-start py-3`}>
              <input
                type="radio"
                name="goal"
                value={g.value}
                defaultChecked={prefs.goal === g.value}
                className="mt-1 accent-ink"
              />
              <span>
                <span className="block font-medium">{g.label}</span>
                <span className="block text-sm text-muted">{g.hint}</span>
              </span>
            </label>
          ))}
        </div>
      </fieldset>

      <div className="flex flex-wrap gap-6">
        <div className="min-w-0 flex-[1_1_200px]">
          <label htmlFor="brief_time" className="mb-2 block font-semibold">
            Daily ideas ready by
          </label>
          <select id="brief_time" name="brief_time" defaultValue={prefs.brief_time} className={fieldClass}>
            {times.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </div>
        <div className="flex min-w-0 flex-[1_1_240px] items-end">
          <label className="flex min-h-11 cursor-pointer items-center gap-3">
            <input
              type="checkbox"
              name="email_brief"
              defaultChecked={prefs.email_brief}
              className="h-5 w-5 accent-ink"
            />
            Email me the ideas each morning
          </label>
        </div>
      </div>

      <div>
        <p className="mb-2 font-semibold">
          Appearance
        </p>
        <ThemeToggle />
        <p className="mt-1.5 text-sm text-muted">Saved on this device straight away.</p>
      </div>

      <div className="flex flex-wrap items-center gap-4">
        <button type="submit" disabled={pending} className={buttonClass("primary", "lg")}>
          {pending ? "Saving…" : "Save preferences"}
        </button>
        {state.message && (
          <p role="status" className={`text-sm ${state.status === "error" ? "text-bad" : "text-good"}`}>
            {state.message}
          </p>
        )}
      </div>
    </form>
  );
}
