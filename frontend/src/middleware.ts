import { clerkMiddleware, createRouteMatcher } from "@clerk/nextjs/server";
import { NextResponse } from "next/server";

const isProtected = createRouteMatcher(["/translate(.*)"]);

// clerkMiddleware() throws at construction time if no publishable key is
// configured — checking the env var *inside* the handler is too late, since
// the handler never runs. Skip wrapping in clerkMiddleware entirely when
// Clerk isn't configured (a fully supported, signed-out-only deployment
// mode — see /demo and the non-Clerk branch of /translate).
export default process.env.NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY
  ? clerkMiddleware(async (auth, req) => {
      if (isProtected(req)) await auth.protect();
    })
  : () => NextResponse.next();

export const config = {
  matcher: [
    "/((?!_next|[^?]*\\.(?:html?|css|js(?!on)|jpe?g|webp|png|gif|svg|ttf|woff2?|ico|csv|docx?|xlsx?|zip|webmanifest)).*)",
    "/(api|trpc)(.*)",
  ],
};
