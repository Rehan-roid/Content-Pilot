/**
 * Where the backend lives, and whether to use sample data instead.
 *
 * Sample data is on only when `NEXT_PUBLIC_USE_MOCKS=true`. A missing
 * `NEXT_PUBLIC_API_URL` also falls back to sample data in development, so a
 * fresh checkout still renders; a production build never does that silently,
 * it calls the configured API and shows the real error instead.
 * A banner on every screen says when sample data is in use.
 */
export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/$/, "");

const explicitMocks = process.env.NEXT_PUBLIC_USE_MOCKS;

export const USE_MOCKS =
  explicitMocks === "true" ||
  (explicitMocks !== "false" && API_URL === "" && process.env.NODE_ENV !== "production");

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
