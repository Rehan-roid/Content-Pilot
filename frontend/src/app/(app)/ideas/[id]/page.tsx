import Link from "next/link";
import { Suspense } from "react";
import { CopyButton } from "@/components/CopyButton";
import { SignalBar } from "@/components/SignalBar";
import { Skeleton } from "@/components/states";
import { Card, Pill, SectionTitle } from "@/components/ui";
import { getContentKit, getIdea } from "@/lib/api";
import { requireSession } from "@/lib/session";
import type { ContentKit } from "@/lib/types";

const angleNames: Record<ContentKit["titles"][number]["angle"], string> = {
  curiosity: "Curiosity",
  benefit: "Benefit",
  number: "Number",
  question: "Question",
  contrarian: "Contrarian",
};

/**
 * `params` is a Promise in this version of Next.js, so it's awaited.
 * The idea shows first; the kit (slower, made by the AI) streams in after
 * it inside <Suspense>.
 */
export default async function IdeaPage({ params }: PageProps<"/ideas/[id]">) {
  const { id } = await params;
  const token = await requireSession();
  const idea = await getIdea(id, token);

  return (
    <div className="flex flex-col gap-6">
      <Link href="/today" className="self-start text-sm font-semibold text-muted hover:text-ink">
        ← Back to today
      </Link>
      <h1 className="font-display text-4xl font-extrabold leading-tight tracking-tight">{idea.title}</h1>

      <Card as="section" className="flex flex-wrap gap-8">
        <div id="evidence" className="min-w-0 flex-[999_1_340px] scroll-mt-8">
          <SectionTitle>Why this idea</SectionTitle>
          <ul className="mt-3 flex list-disc flex-col gap-1.5 pl-5 text-muted">
            {idea.reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
          {idea.sources.length > 0 && (
            <p className="mt-4 text-sm text-muted">
              Sources:{" "}
              {idea.sources.map((s, i) => (
                <span key={s.url}>
                  {i > 0 && ", "}
                  <a href={s.url} target="_blank" rel="noreferrer" className="underline hover:text-ink">
                    {s.label}
                  </a>
                </span>
              ))}
            </p>
          )}
        </div>
        <div className="flex flex-[1_1_220px] flex-col gap-4">
          <SignalBar name="Demand" signal={idea.signals.demand} kind="demand" />
          <SignalBar name="Competition" signal={idea.signals.competition} kind="competition" />
          <SignalBar name="Earning potential" signal={idea.signals.earning} kind="earning" />
        </div>
      </Card>

      <Suspense fallback={<KitSkeleton />}>
        <Kit id={id} token={token} />
      </Suspense>
    </div>
  );
}

function KitSkeleton() {
  return (
    <div className="flex flex-col gap-4" aria-busy="true">
      <p className="font-semibold text-muted">Writing your content kit…</p>
      <Skeleton className="h-64" />
      <Skeleton className="h-48" />
    </div>
  );
}

async function Kit({ id, token }: { id: string; token?: string }) {
  const kit = await getContentKit(id, token);
  const everything = [
    `TITLE: ${kit.titles[0]?.text ?? ""}`,
    `HOOK: ${kit.hook}`,
    `OUTLINE:\n${kit.outline.map((s, i) => `${i + 1}. ${s}`).join("\n")}`,
    `DESCRIPTION:\n${kit.description}\n\n${kit.hashtags.join(" ")}`,
    `TAGS: ${kit.tags.join(", ")}`,
  ].join("\n\n");

  return (
    <section aria-labelledby="kit-heading" className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="kit-heading" className="font-display text-3xl font-extrabold">
          Your content kit
        </h2>
        <CopyButton text={everything} label="Copy whole kit" variant="primary" />
      </div>

      <Card as="section">
        <SectionTitle>Title options</SectionTitle>
        <p className="mt-1 text-sm text-muted">
          Scores show how well each title follows patterns that tend to perform. They aren’t a click-through
          prediction.
        </p>
        <ol className="mt-4 flex flex-col divide-y divide-track">
          {kit.titles.map((t) => (
            <li key={t.text} className="flex flex-wrap items-center gap-3 py-3">
              <span className="w-10 font-display text-xl font-extrabold">{t.score}</span>
              <span className="min-w-0 flex-1 font-medium">{t.text}</span>
              <Pill>{angleNames[t.angle]}</Pill>
              <CopyButton text={t.text} />
            </li>
          ))}
        </ol>
      </Card>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card as="section">
          <div className="flex items-center justify-between gap-3">
            <SectionTitle>Hook</SectionTitle>
            <CopyButton text={kit.hook} />
          </div>
          <p className="mt-3 text-lg">{kit.hook}</p>
          <h3 className="mt-6 font-semibold">Outline</h3>
          <ol className="mt-2 flex list-decimal flex-col gap-1.5 pl-5 text-muted">
            {kit.outline.map((step) => (
              <li key={step}>{step}</li>
            ))}
          </ol>
        </Card>

        <Card as="section">
          <div className="flex items-center justify-between gap-3">
            <SectionTitle>Description</SectionTitle>
            <CopyButton text={`${kit.description}\n\n${kit.hashtags.join(" ")}`} />
          </div>
          <p className="mt-3 text-muted">{kit.description}</p>
          <p className="mt-3 font-medium">{kit.hashtags.join(" ")}</p>
          <div className="mt-6 flex items-center justify-between gap-3">
            <h3 className="font-semibold">Tags</h3>
            <CopyButton text={kit.tags.join(", ")} />
          </div>
          <div className="mt-2 flex flex-wrap gap-2">
            {kit.tags.map((tag) => (
              <Pill key={tag}>{tag}</Pill>
            ))}
          </div>
        </Card>

        <Card as="section">
          <SectionTitle>Thumbnail ideas</SectionTitle>
          <ul className="mt-3 flex list-disc flex-col gap-1.5 pl-5 text-muted">
            {kit.thumbnail_concepts.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
          <Link href="/thumbnails" className="mt-4 inline-block text-sm font-semibold underline">
            Check a thumbnail you made
          </Link>
        </Card>

        <Card as="section">
          <SectionTitle>Best time to post</SectionTitle>
          <p className="mt-3 font-display text-3xl font-extrabold">{kit.best_time}</p>
          <p className="mt-2 text-sm text-muted">When your past videos picked up views fastest.</p>
        </Card>
      </div>
    </section>
  );
}
