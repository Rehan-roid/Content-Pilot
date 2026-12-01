import Link from "next/link";
import { buttonClass } from "@/components/ui";

export default function NotFound() {
  return (
    <main className="mx-auto flex min-h-screen max-w-xl flex-col justify-center gap-4 px-6">
      <h1 className="font-display text-4xl font-extrabold">This page doesn’t exist</h1>
      <p className="text-muted">The link may be old, or the idea may have expired.</p>
      <Link href="/today" className={`${buttonClass("primary", "lg")} self-start`}>
        Go to today’s ideas
      </Link>
    </main>
  );
}
