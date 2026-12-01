"use server";

/**
 * Server Actions: functions that run on the server but can be called
 * straight from a <form>. No API route needed.
 */
import { refresh } from "next/cache";
import { cookies } from "next/headers";
import { redirect } from "next/navigation";
import {
  ApiError,
  GOOGLE_SIGN_IN_URL,
  connectChannel,
  signIn,
  signOut,
  updatePreferences,
} from "@/lib/api";
import { CHANNEL_COOKIE, SESSION_COOKIE, USE_MOCKS } from "@/lib/config";
import { clearSession, cookieOptions, requireSession } from "@/lib/session";
import type { Goal, Preferences } from "@/lib/types";

function messageFor(err: unknown, fallback: string) {
  return err instanceof ApiError ? err.message : fallback;
}

// --- Sign in / out -----------------------------------------------------------

export type SignInState = { error: string | null; email: string };

const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export async function signInAction(_prev: SignInState, formData: FormData): Promise<SignInState> {
  const email = String(formData.get("email") ?? "").trim();
  const password = String(formData.get("password") ?? "");

  if (!EMAIL.test(email)) return { email, error: "Enter your email address, like you@example.com." };
  if (password.length < 8) return { email, error: "Passwords are at least 8 characters." };

  try {
    const session = await signIn(email, password);
    const jar = await cookies();
    jar.set(SESSION_COOKIE, session.token, cookieOptions);
    jar.set(`${SESSION_COOKIE}_name`, session.user.name, cookieOptions);
  } catch (err) {
    return { email, error: messageFor(err, "That email and password don't match. Try again.") };
  }

  // redirect() throws, so it must sit outside the try/catch.
  redirect("/");
}

export async function googleSignInAction() {
  if (!USE_MOCKS) redirect(GOOGLE_SIGN_IN_URL);

  // Sample mode: skip Google and sign in as the sample creator.
  const session = await signIn("sample.creator@example.com", "sample-password");
  const jar = await cookies();
  jar.set(SESSION_COOKIE, session.token, cookieOptions);
  jar.set(`${SESSION_COOKIE}_name`, session.user.name, cookieOptions);
  redirect("/");
}

export async function signOutAction() {
  const token = (await cookies()).get(SESSION_COOKIE)?.value;
  if (token) {
    try {
      await signOut(token);
    } catch {
      // Sign out locally even if the server can't be reached.
    }
  }
  await clearSession();
  redirect("/login");
}

// --- Channel -----------------------------------------------------------------

export type ConnectState = { error: string | null; url: string };

const CHANNEL_URL =
  /^(https?:\/\/)?(www\.|m\.)?youtube\.com\/(@[\w.-]+|channel\/[\w-]+|c\/[\w.-]+)\/?$|^@[\w.-]+$/i;

export async function connectChannelAction(_prev: ConnectState, formData: FormData): Promise<ConnectState> {
  const token = await requireSession();
  const url = String(formData.get("url") ?? "").trim();
  const language = String(formData.get("language") ?? "English");

  if (!CHANNEL_URL.test(url)) {
    return { url, error: "Paste your channel link, like youtube.com/@yourname, or just @yourname." };
  }

  try {
    const channel = await connectChannel(url, language, token);
    const jar = await cookies();
    jar.set(CHANNEL_COOKIE, channel.id, cookieOptions);
    jar.set(`${CHANNEL_COOKIE}_name`, channel.name, cookieOptions);
  } catch (err) {
    return { url, error: messageFor(err, "We couldn't connect that channel. Try again.") };
  }

  redirect("/today");
}

// --- Personalization ---------------------------------------------------------

export type PreferencesState = { status: "idle" | "saved" | "error"; message: string | null };

const LANGUAGES = ["English", "Hindi", "Hinglish"] as const;
const GOALS: Goal[] = ["grow", "earn", "consistency"];

export async function savePreferencesAction(
  _prev: PreferencesState,
  formData: FormData,
): Promise<PreferencesState> {
  const token = await requireSession();

  const niche = String(formData.get("niche") ?? "").trim();
  const language = String(formData.get("language") ?? "");
  const goal = String(formData.get("goal") ?? "");
  const briefTime = String(formData.get("brief_time") ?? "");

  if (niche.length < 2) return { status: "error", message: "Describe your niche in a few words." };
  if (!LANGUAGES.includes(language as Preferences["language"]))
    return { status: "error", message: "Pick a language." };
  if (!GOALS.includes(goal as Goal)) return { status: "error", message: "Pick your main goal." };
  if (!/^\d{2}:\d{2}$/.test(briefTime)) return { status: "error", message: "Pick a time for your brief." };

  try {
    await updatePreferences(token, {
      niche,
      language: language as Preferences["language"],
      goal: goal as Goal,
      brief_time: briefTime,
      email_brief: formData.get("email_brief") === "on",
    });
    // Re-render the current page with the saved values (React resets the form after an action).
    refresh();
    return { status: "saved", message: "Saved. Tomorrow's ideas will use these settings." };
  } catch (err) {
    return { status: "error", message: messageFor(err, "Your changes weren't saved. Try again.") };
  }
}
