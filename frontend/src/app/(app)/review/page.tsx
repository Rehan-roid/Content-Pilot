import type { Metadata } from "next";
import { ReviewTool } from "@/components/ReviewTool";
import { PageHeader } from "@/components/ui";

export const metadata: Metadata = { title: "Review a draft" };

export default function ReviewPage() {
  return (
    <div className="flex flex-col gap-7">
      <PageHeader
        title="Review a draft"
        subtitle="Upload a video or paste a script. You'll get a score, timestamped fixes and a map of where viewers might leave."
      />
      <ReviewTool />
    </div>
  );
}
