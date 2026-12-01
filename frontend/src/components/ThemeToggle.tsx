"use client";

import { useSyncExternalStore } from "react";
import { getThemePref, setThemePref, subscribeTheme, type ThemePref } from "@/lib/theme";

const options: { value: ThemePref; label: string; icon: React.ReactNode }[] = [
  {
    value: "light",
    label: "Light",
    icon: (
      <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <circle cx="12" cy="12" r="4" />
        <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
      </svg>
    ),
  },
  {
    value: "dark",
    label: "Dark",
    icon: (
      <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
      </svg>
    ),
  },
  {
    value: "system",
    label: "System",
    icon: (
      <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
        <rect x="3" y="4" width="18" height="12" rx="2" />
        <path d="M8 20h8M12 16v4" />
      </svg>
    ),
  },
];

/**
 * Light / Dark / System switch. `compact` shows icons only (for the sidebar);
 * otherwise each option has its label too.
 */
export function ThemeToggle({ compact = false, vertical = false }: { compact?: boolean; vertical?: boolean }) {
  // On the server there's no localStorage, so it renders "system" and corrects itself on load.
  const pref = useSyncExternalStore(subscribeTheme, getThemePref, () => "system" as ThemePref);

  return (
    <div
      role="radiogroup"
      aria-label="Appearance"
      aria-orientation={vertical ? "vertical" : "horizontal"}
      className={`inline-flex rounded-xl bg-chip p-1 ${vertical ? "flex-col" : ""}`}
    >
      {options.map((o) => {
        const active = pref === o.value;
        return (
          <button
            key={o.value}
            type="button"
            role="radio"
            aria-checked={active}
            aria-label={compact ? o.label : undefined}
            title={compact ? o.label : undefined}
            onClick={() => setThemePref(o.value)}
            className={`flex min-h-9 items-center gap-2 rounded-lg font-medium transition-colors ${
              compact ? "min-w-9 justify-center px-2" : "px-3"
            } ${active ? "bg-surface text-ink shadow-sm" : "text-muted hover:text-ink"}`}
          >
            {o.icon}
            {!compact && o.label}
          </button>
        );
      })}
    </div>
  );
}
