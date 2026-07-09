"use client";

import { UserButton, useUser } from "@clerk/nextjs";

import TranslateExperience from "@/src/components/TranslateExperience";

export default function AuthenticatedTranslatePage() {
  const { user } = useUser();

  return (
    <TranslateExperience
      historyUserId={user?.id}
      headerActions={
        <div className="grid h-11 w-11 place-items-center rounded-full bg-[#141414]">
          <UserButton afterSignOutUrl="/" />
        </div>
      }
    />
  );
}
