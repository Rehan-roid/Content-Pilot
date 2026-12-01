import { Skeleton } from "@/components/states";

export default function TodayLoading() {
  return (
    <div className="flex flex-col gap-6" aria-busy="true">
      <p className="sr-only">Finding today’s ideas…</p>
      <Skeleton className="h-12 w-72" />
      <Skeleton className="h-32" />
      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_380px]">
        <div className="flex flex-col gap-5">
          <Skeleton className="h-64" />
          <div className="grid gap-5 md:grid-cols-2">
            <Skeleton className="h-56" />
            <Skeleton className="h-56" />
          </div>
        </div>
        <div className="flex flex-col gap-5">
          <Skeleton className="h-64" />
          <Skeleton className="h-56" />
        </div>
      </div>
    </div>
  );
}
