import type { Metadata } from "next";
import { Suspense } from "react";
import { GoogleErrorNotice } from "@/components/GoogleErrorNotice";
import { SignInForm } from "@/components/SignInForm";
import { ThemeToggle } from "@/components/ThemeToggle";
import { USE_MOCKS } from "@/lib/config";

export const metadata: Metadata = { title: "Sign in" };

export default function LoginPage() {
  return (
    <main className="mx-auto flex min-h-screen max-w-5xl flex-wrap content-center items-center gap-12 px-6 py-16">
      <div className="min-w-0 flex-[999_1_380px]">
        <p className="font-display text-xl font-extrabold">CreatorPilot</p>
        <h1 className="mt-10 font-display text-5xl font-extrabold leading-[1.02] tracking-tight sm:text-6xl">
          Your ideas for today are waiting.
        </h1>
        <p className="mt-5 max-w-md text-lg text-muted">
          Sign in to see three ideas ranked for your channel, with the evidence behind each one.
        </p>
      </div>

      <div className="flex-[1_1_340px]">
        <div className="rounded-2xl bg-surface p-7">
          <h2 className="mb-6 font-display text-2xl font-extrabold">Sign in</h2>
          {/* Reads the URL, so it waits for the request; the rest of the page is static. */}
          <Suspense fallback={null}>
            <GoogleErrorNotice />
          </Suspense>
          <SignInForm sampleMode={USE_MOCKS} />
        </div>
        <div className="mt-4 flex justify-end">
          <ThemeToggle />
        </div>
      </div>
    </main>
  );
}
