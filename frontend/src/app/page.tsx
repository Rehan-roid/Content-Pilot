import { ConnectForm } from "@/components/ConnectForm";

export default function OnboardingPage() {
  return (
    <main className="mx-auto flex min-h-screen max-w-5xl flex-wrap items-center gap-12 px-6 py-16">
      <div className="min-w-0 flex-[999_1_380px]">
        <p className="font-display text-xl font-extrabold">CreatorPilot</p>
        <h1 className="mt-10 font-display text-5xl font-extrabold leading-[1.02] tracking-tight sm:text-6xl">
          Know what to make today, and why.
        </h1>
        <p className="mt-5 max-w-md text-lg text-muted">
          Connect your channel. Every morning you get three video ideas ranked by demand, competition and
          what they could earn, with the evidence behind each one.
        </p>
      </div>

      <div className="flex-[1_1_340px] rounded-2xl bg-surface p-7">
        <ConnectForm />
        <p className="mt-4 text-sm text-muted">
          We only read public channel data. Connecting YouTube Analytics later sharpens your numbers.
        </p>
      </div>
    </main>
  );
}
