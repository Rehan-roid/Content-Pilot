import { Skeleton } from "@/components/states";

export default function KitLoading() {
  return (
    <div className="flex flex-col gap-6" aria-busy="true">
      <p className="font-semibold text-muted">Writing your content kit…</p>
      <Skeleton className="h-12 w-3/4" />
      <Skeleton className="h-40" />
      <Skeleton className="h-72" />
    </div>
  );
}
