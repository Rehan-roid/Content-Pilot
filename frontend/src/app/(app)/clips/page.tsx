import type { Metadata } from "next";
import { ClipsTool } from "@/components/ClipsTool";
import { PageHeader } from "@/components/ui";

export const metadata: Metadata = { title: "Clips" };

export default function ClipsPage() {
  return (
    <div className="flex flex-col gap-7">
      <PageHeader
        title="Turn a video into Shorts"
        subtitle="Upload a long video. You'll get the moments most likely to work as Shorts, each with a title, hook and hashtags."
      />
      <ClipsTool />
    </div>
  );
}
