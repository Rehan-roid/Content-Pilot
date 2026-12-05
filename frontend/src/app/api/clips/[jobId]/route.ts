import { cookies } from "next/headers";
import { apiUrl, SESSION_COOKIE } from "@/lib/config";

export async function GET(_request: Request, { params }: { params: Promise<{ jobId: string }> }) {
  const { jobId } = await params;
  const token = (await cookies()).get(SESSION_COOKIE)?.value;
  const upstream = await fetch(`${apiUrl()}/api/v1/repurposing/${encodeURIComponent(jobId)}`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
    cache: "no-store",
  });
  if (!upstream.ok) {
    return new Response(upstream.body, { status: upstream.status, headers: { "Content-Type": upstream.headers.get("content-type") ?? "application/json" } });
  }
  const result = await upstream.json();
  for (const clip of result.clips ?? []) {
    clip.preview_url = `/api/clips/${encodeURIComponent(jobId)}/${encodeURIComponent(clip.id)}/preview`;
    clip.download_url = `/api/clips/${encodeURIComponent(jobId)}/${encodeURIComponent(clip.id)}/download`;
  }
  return Response.json(result, { headers: { "Cache-Control": "no-store" } });
}
