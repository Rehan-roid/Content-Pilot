import Link from "next/link";
import type { Idea } from "@/lib/types";
import { SignalBar } from "./SignalBar";
import { Pill, buttonClass } from "./ui";

/** The day's best idea, large, with its three signals spelled out. */
export function TopPickCard({ idea }: { idea: Idea }) {
  return (
    <article className="flex flex-wrap gap-8 rounded-2xl bg-surface p-6 sm:p-8">
      <div className="min-w-0 flex-[999_1_360px]">
        <Pill tone="highlight">Top pick</Pill>
        <h2 className="mt-3 font-display text-[30px] font-extrabold leading-tight">{idea.title}</h2>
        <p className="mt-3 max-w-xl text-muted">{idea.why}</p>
        <div className="mt-6 flex flex-wrap gap-3">
          <Link href={`/ideas/${idea.id}`} className={buttonClass("primary", "lg")}>
            Build content kit
          </Link>
          <Link href={`/ideas/${idea.id}#evidence`} className={buttonClass("secondary", "lg")}>
            See the evidence
          </Link>
        </div>
      </div>
      <div className="flex flex-[1_1_220px] flex-col justify-center gap-4">
        <SignalBar name="Demand" signal={idea.signals.demand} kind="demand" />
        <SignalBar name="Competition" signal={idea.signals.competition} kind="competition" />
        <SignalBar name="Earning potential" signal={idea.signals.earning} kind="earning" />
        <p className="text-sm text-muted">
          Score <strong className="font-display text-lg text-ink">{idea.score}</strong> of 100
        </p>
      </div>
    </article>
  );
}

export function IdeaCard({ idea }: { idea: Idea }) {
  return (
    <article className="flex flex-col gap-4 rounded-2xl bg-surface p-6">
      <div className="flex items-start justify-between gap-4">
        <h2 className="font-display text-xl font-extrabold leading-snug">{idea.title}</h2>
        <span className="font-display text-2xl font-extrabold text-muted" aria-label={`Score ${idea.score}`}>
          {idea.score}
        </span>
      </div>
      <p className="text-sm text-muted">{idea.why}</p>
      <div className="grid grid-cols-3 gap-3">
        <SignalBar compact name="Demand" signal={idea.signals.demand} kind="demand" />
        <SignalBar compact name="Competition" signal={idea.signals.competition} kind="competition" />
        <SignalBar compact name="Earning" signal={idea.signals.earning} kind="earning" />
      </div>
      <Link href={`/ideas/${idea.id}`} className={`${buttonClass("secondary")} mt-auto self-start`}>
        Build kit
      </Link>
    </article>
  );
}
