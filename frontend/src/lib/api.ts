/**
 * Every call the frontend makes to the backend goes through this file.
 *
 * Each function either hits the real FastAPI endpoint or, in sample-data
 * mode, returns data from src/mocks. Screens never call fetch directly,
 * so switching from mocks to the real API is one environment variable.
 *
 * Calls made on the server (Server Components, Server Actions) pass the
 * session token, which is sent as "Authorization: Bearer <token>".
 */
import { API_URL, apiUrl, USE_MOCKS } from "./config";
import * as mock from "@/mocks/api";
import type {
  Account,
  AnalysisResult,
  Channel,
  ClipsResult,
  ContentKit,
  Idea,
  Preferences,
  Session,
  ThumbnailCheck,
  TodayBrief,
} from "./types";

/** Error with a message that is safe to show to the creator. */
export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public code: string = "unknown",
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init: RequestInit = {}, token?: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${apiUrl()}${path}`, {
      ...init,
      headers: {
        Accept: "application/json",
        ...(init.body && !(init.body instanceof FormData) ? { "Content-Type": "application/json" } : {}),
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
        ...init.headers,
      },
    });
  } catch {
    throw new ApiError("Can't reach the CreatorPilot server. Check that the backend is running.", 0, "network");
  }

  if (!res.ok) {
    // The backend sends RFC 9457 problem+json: { title, detail, code }
    let detail = `Request failed (${res.status}).`;
    let code = "http_error";
    try {
      const body = await res.json();
      detail = body.detail ?? body.title ?? detail;
      code = body.code ?? code;
    } catch {
      // body wasn't JSON; keep the generic message
    }
    throw new ApiError(detail, res.status, code);
  }

  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

async function requestAppRoute<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(path, { ...init, credentials: "same-origin", cache: "no-store" });
  if (!res.ok) {
    let detail = `Request failed (${res.status}).`;
    let code = "http_error";
    try {
      const body = await res.json();
      detail = body.detail ?? body.title ?? detail;
      code = body.code ?? code;
    } catch {
      // Keep the generic message for a non-JSON error response.
    }
    throw new ApiError(detail, res.status, code);
  }
  return res.json() as Promise<T>;
}

// --- Auth and account (server-side only) -----------------------------------

export function signIn(email: string, password: string): Promise<Session> {
  if (USE_MOCKS) return mock.signIn(email);
  return request<Session>("/api/v1/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

/** Where the browser goes to start "Continue with Google" on the real backend. */
export const GOOGLE_SIGN_IN_URL = `${API_URL}/api/v1/auth/google/start`;

/**
 * After Google sign-in, the backend sends the browser to /auth/callback?code=…
 * with a short-lived one-time code. The frontend swaps it for a session here,
 * server to server, so the session token never appears in a URL.
 */
export function exchangeGoogleCode(code: string): Promise<Session> {
  if (USE_MOCKS) return mock.signIn("sample.creator@example.com");
  return request<Session>("/api/v1/auth/google/exchange", {
    method: "POST",
    body: JSON.stringify({ code }),
  });
}

export function signOut(token?: string): Promise<void> {
  if (USE_MOCKS) return mock.signOut();
  return request<void>("/api/v1/auth/logout", { method: "POST" }, token);
}

export function getAccount(token?: string): Promise<Account> {
  if (USE_MOCKS) return mock.getAccount();
  return request<Account>("/api/v1/me", {}, token);
}

export function updatePreferences(token: string | undefined, prefs: Preferences): Promise<Preferences> {
  if (USE_MOCKS) return mock.updatePreferences(prefs);
  return request<Preferences>("/api/v1/me/preferences", { method: "PUT", body: JSON.stringify(prefs) }, token);
}

// --- Channel and ideas (server-side) ----------------------------------------

export function connectChannel(url: string, language: string, token?: string): Promise<Channel> {
  if (USE_MOCKS) return mock.connectChannel(url, language);
  return request<Channel>("/api/v1/channels", { method: "POST", body: JSON.stringify({ url, language }) }, token);
}

export function getToday(channelId: string, token?: string): Promise<TodayBrief> {
  if (USE_MOCKS) return mock.getToday();
  return request<TodayBrief>(`/api/v1/today?channel_id=${encodeURIComponent(channelId)}`, {}, token);
}

export function getIdea(id: string, token?: string): Promise<Idea> {
  if (USE_MOCKS) return mock.getIdea(id);
  return request<Idea>(`/api/v1/ideas/${encodeURIComponent(id)}`, {}, token);
}

export function getContentKit(id: string, token?: string): Promise<ContentKit> {
  if (USE_MOCKS) return mock.getContentKit(id);
  return request<ContentKit>(`/api/v1/ideas/${encodeURIComponent(id)}/kit`, { method: "POST" }, token);
}

// --- Uploads and jobs (called from the browser) -----------------------------
// These go straight from the browser to the backend, so they carry no token.
// See API_CONTRACT.md, "Auth", for how to protect them later.

/** form: `file` (video) or `script` (text), plus `title` and optional `niche`. */
export function startAnalysis(form: FormData): Promise<{ id: string }> {
  if (USE_MOCKS) return mock.startAnalysis(form);
  return request<{ id: string }>("/api/v1/analysis", { method: "POST", body: form });
}

export function getAnalysis(id: string): Promise<AnalysisResult> {
  if (USE_MOCKS) return mock.getAnalysis(id);
  return request<AnalysisResult>(`/api/v1/analysis/${encodeURIComponent(id)}`);
}

/** form: `image` plus optional `title`. */
export function checkThumbnail(form: FormData): Promise<ThumbnailCheck> {
  if (USE_MOCKS) return mock.checkThumbnail();
  return request<ThumbnailCheck>("/api/v1/thumbnails/check", { method: "POST", body: form });
}

/** form: `file` (long video). */
export function startClips(form: FormData): Promise<{ id: string }> {
  if (USE_MOCKS) return mock.startClips();
  return requestAppRoute<{ id: string }>("/api/clips", { method: "POST", body: form });
}

export function getClips(id: string): Promise<ClipsResult> {
  if (USE_MOCKS) return mock.getClips(id);
  return requestAppRoute<ClipsResult>(`/api/clips/${encodeURIComponent(id)}`);
}
