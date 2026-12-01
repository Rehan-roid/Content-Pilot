/**
 * Light / Dark / System theme.
 *
 * The choice lives in localStorage. A tiny script in <head> (THEME_SCRIPT)
 * applies it before the first paint, so dark-mode users never see a white
 * flash. CSS reads <html data-theme="dark|light"> (see globals.css).
 */
import { THEME_KEY } from "./config";

export type ThemePref = "light" | "dark" | "system";

/** Runs in <head> before React loads. Keep it tiny and dependency-free. */
export const THEME_SCRIPT = `(function(){try{var p=localStorage.getItem("${THEME_KEY}");if(p!=="light"&&p!=="dark")p="system";var d=p==="dark"||(p==="system"&&matchMedia("(prefers-color-scheme: dark)").matches);var r=document.documentElement;r.dataset.theme=d?"dark":"light";r.dataset.themePref=p;}catch(e){}})();`;

const listeners = new Set<() => void>();
const media = () => window.matchMedia("(prefers-color-scheme: dark)");

function apply(pref: ThemePref) {
  const dark = pref === "dark" || (pref === "system" && media().matches);
  const root = document.documentElement;
  root.dataset.theme = dark ? "dark" : "light";
  root.dataset.themePref = pref;
  listeners.forEach((l) => l());
}

export function getThemePref(): ThemePref {
  const p = document.documentElement.dataset.themePref;
  return p === "light" || p === "dark" ? p : "system";
}

export function setThemePref(pref: ThemePref) {
  try {
    localStorage.setItem(THEME_KEY, pref);
  } catch {
    // Private mode or blocked storage: the choice still applies to this visit.
  }
  apply(pref);
}

/** For useSyncExternalStore: re-render when the choice or the OS setting changes. */
export function subscribeTheme(onChange: () => void) {
  listeners.add(onChange);
  const onSystem = () => {
    if (getThemePref() === "system") apply("system");
  };
  const mq = media();
  mq.addEventListener("change", onSystem);
  return () => {
    listeners.delete(onChange);
    mq.removeEventListener("change", onSystem);
  };
}
