import type { Metadata } from "next";
import { ThumbnailTool } from "@/components/ThumbnailTool";
import { PageHeader } from "@/components/ui";

export const metadata: Metadata = { title: "Thumbnails" };

export default function ThumbnailsPage() {
  return (
    <div className="flex flex-col gap-7">
      <PageHeader
        title="Check a thumbnail"
        subtitle="See it at phone size on light and dark YouTube, then get a checklist of what to fix."
      />
      <ThumbnailTool />
    </div>
  );
}
