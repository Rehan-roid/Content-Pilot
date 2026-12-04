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

/**
 * Where a call made on the server reaches the backend.
 *
 * In Docker Compose the web container reaches the API over the compose
 * network (`http://api:8000`), which no browser can use. `NEXT_PUBLIC_API_URL`
 * stays the origin the browser calls, so links the browser follows keep
 * working. This one is read at run time, not inlined by the build.
 */
const API_INTERNAL_URL = (process.env.API_INTERNAL_URL ?? "").replace(/\/$/, "");

/** The API origin the request being made right now has to use. */
export function apiUrl(): string {
  return typeof window === "undefined" && API_INTERNAL_URL ? API_INTERNAL_URL : API_URL;
}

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
