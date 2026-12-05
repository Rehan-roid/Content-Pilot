import { cookies } from "next/headers";
import { apiUrl, SESSION_COOKIE } from "@/lib/config";

export async function POST(request: Request) {
  const token = (await cookies()).get(SESSION_COOKIE)?.value;
  const form = await request.formData();
  const upstream = await fetch(`${apiUrl()}/api/v1/repurposing`, {
    method: "POST",
    body: form,
    headers: token ? { Authorization: `Bearer ${token}` } : {},
    cache: "no-store",
  });
  return new Response(upstream.body, {
    status: upstream.status,
    headers: { "Content-Type": upstream.headers.get("content-type") ?? "application/json" },
  });
}
