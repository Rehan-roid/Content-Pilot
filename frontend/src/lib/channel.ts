import "server-only";
import { cookies } from "next/headers";
import { redirect } from "next/navigation";
import { CHANNEL_COOKIE } from "./config";

/** The connected channel's id. Sends the creator to onboarding if there isn't one. */
export async function requireChannelId() {
  const id = (await cookies()).get(CHANNEL_COOKIE)?.value;
  if (!id) redirect("/");
  return id;
}

export async function getChannelName() {
  return (await cookies()).get(`${CHANNEL_COOKIE}_name`)?.value;
}
