import "server-only";
import { cookies } from "next/headers";
import { redirect } from "next/navigation";
import { AUTH_ENABLED, CHANNEL_COOKIE, SESSION_COOKIE } from "./config";

/** Cookie settings shared by every cookie the app sets. */
export const cookieOptions = {
  httpOnly: true,
  sameSite: "lax" as const,
  path: "/",
  secure: process.env.NODE_ENV === "production",
  maxAge: 60 * 60 * 24 * 30,
};

/**
 * The session token to send to the backend.
 * - Sign-in on: sends the creator to /login if there isn't one.
 * - Sign-in off: returns the token if there happens to be one, else
 *   undefined, and the backend treats the request as the demo user.
 */
export async function requireSession(): Promise<string | undefined> {
  const token = (await cookies()).get(SESSION_COOKIE)?.value;
  if (!token && AUTH_ENABLED) redirect("/login");
  return token;
}

/** The connected channel's id. Sends the creator to onboarding if there isn't one. */
export async function requireChannelId() {
  const id = (await cookies()).get(CHANNEL_COOKIE)?.value;
  if (!id) redirect("/");
  return id;
}

/** Name shown at the bottom of the sidebar: the creator when signed in, else the channel. */
export async function getDisplayName() {
  const jar = await cookies();
  if (AUTH_ENABLED) return jar.get(`${SESSION_COOKIE}_name`)?.value;
  return jar.get(`${CHANNEL_COOKIE}_name`)?.value;
}

/** Removes every cookie the app set. Used by sign out. */
export async function clearSession() {
  const jar = await cookies();
  for (const name of [SESSION_COOKIE, `${SESSION_COOKIE}_name`, CHANNEL_COOKIE, `${CHANNEL_COOKIE}_name`]) {
    jar.delete(name);
  }
}
