import { Skeleton } from "@/components/states";

export default function AccountLoading() {
  return (
    <div className="flex flex-col gap-7" aria-busy="true">
      <p className="sr-only">Loading your account…</p>
      <Skeleton className="h-12 w-48" />
      <div className="grid gap-5 lg:grid-cols-2">
        <Skeleton className="h-56" />
        <Skeleton className="h-56" />
      </div>
      <Skeleton className="h-96" />
    </div>
  );
}
