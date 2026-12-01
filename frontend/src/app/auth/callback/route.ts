/**
 * A Route Handler: a plain HTTP endpoint inside the Next.js app.
 * The backend's Google sign-in finishes by sending the browser here with a
 * one-time code. We swap it for a session and store that in a cookie.
 */
import { NextResponse, type NextRequest } from "next/server";
import { exchangeGoogleCode } from "@/lib/api";
import { SESSION_COOKIE } from "@/lib/config";
import { cookieOptions } from "@/lib/session";

export async function GET(request: NextRequest) {
  const code = request.nextUrl.searchParams.get("code");
  const failed = new URL("/login?error=google", request.url);
  if (!code) return NextResponse.redirect(failed);

  try {
    const session = await exchangeGoogleCode(code);
    const res = NextResponse.redirect(new URL("/", request.url));
    res.cookies.set(SESSION_COOKIE, session.token, cookieOptions);
    res.cookies.set(`${SESSION_COOKIE}_name`, session.user.name, cookieOptions);
    return res;
  } catch {
    return NextResponse.redirect(failed);
  }
}
