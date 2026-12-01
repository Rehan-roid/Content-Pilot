/**
 * Proxy (called Middleware before Next.js 16) runs before every matched
 * request. Here it's a quick gate: no session cookie, go to /login.
 * It only checks that the cookie exists; the backend still checks the
 * token on every API call.
 *
 * While sign-in is switched off (AUTH_ENABLED in lib/config.ts), everyone
 * gets through, and /login just forwards to the start.
 */
import { NextResponse, type NextRequest } from "next/server";
import { AUTH_ENABLED, SESSION_COOKIE } from "@/lib/config";

const PUBLIC_PATHS = ["/login", "/auth/callback"];

export function proxy(request: NextRequest) {
  const { pathname } = request.nextUrl;

  if (!AUTH_ENABLED) {
    if (pathname === "/login") return NextResponse.redirect(new URL("/", request.url));
    return NextResponse.next();
  }

  const signedIn = request.cookies.has(SESSION_COOKIE);
  const isPublic = PUBLIC_PATHS.some((p) => pathname === p || pathname.startsWith(`${p}/`));

  if (!signedIn && !isPublic) {
    return NextResponse.redirect(new URL("/login", request.url));
  }
  if (signedIn && pathname === "/login") {
    return NextResponse.redirect(new URL("/today", request.url));
  }
  return NextResponse.next();
}

export const config = {
  // Everything except Next.js internals and static files.
  matcher: ["/((?!_next/static|_next/image|favicon.ico|.*\\.(?:png|jpg|jpeg|svg|webp|ico)$).*)"],
};
