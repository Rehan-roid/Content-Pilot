/**
 * Where the backend lives, and whether to use sample data instead.
 *
 * Sample data is on when NEXT_PUBLIC_USE_MOCKS=true, or when no API URL is
 * set. A banner on every screen says so, so sample numbers are never
 * mistaken for real ones.
 */
export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/$/, "");

export const USE_MOCKS =
  process.env.NEXT_PUBLIC_USE_MOCKS === "true" || API_URL === "";

/**
 * Sign-in is switched off for now: anyone can open the app and connect a
 * channel. Set NEXT_PUBLIC_AUTH_ENABLED=true to bring back /login, the
 * profile card and sign out. All of that code stays in place.
 */
export const AUTH_ENABLED = process.env.NEXT_PUBLIC_AUTH_ENABLED === "true";

/** Cookie that remembers which channel the creator connected. */
export const CHANNEL_COOKIE = "cp_channel";

/** Cookie holding the signed-in creator's session token. */
export const SESSION_COOKIE = "cp_session";

/** localStorage key for the Light / Dark / System choice. */
export const THEME_KEY = "cp-theme";
