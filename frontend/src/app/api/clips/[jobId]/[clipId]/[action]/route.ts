import { cookies } from "next/headers";
import { apiUrl, SESSION_COOKIE } from "@/lib/config";

export async function GET(
  request: Request,
  context: { params: Promise<{ jobId: string; clipId: string; action: string }> },
) {
  const { jobId, clipId, action } = await context.params;
  if (action !== "preview" && action !== "download") return new Response(null, { status: 404 });
  const token = (await cookies()).get(SESSION_COOKIE)?.value;
  const headers = new Headers();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const range = request.headers.get("range");
  if (range) headers.set("Range", range);
  const upstream = await fetch(
    `${apiUrl()}/api/v1/repurposing/${encodeURIComponent(jobId)}/clips/${encodeURIComponent(clipId)}/${action}`,
    { headers, cache: "no-store" },
  );
  const responseHeaders = new Headers({ "Cache-Control": "private, no-store" });
  for (const name of ["content-type", "content-length", "content-range", "accept-ranges", "content-disposition"]) {
    const value = upstream.headers.get(name);
    if (value) responseHeaders.set(name, value);
  }
  return new Response(upstream.body, { status: upstream.status, headers: responseHeaders });
}
