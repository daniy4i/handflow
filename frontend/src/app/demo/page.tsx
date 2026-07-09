import Link from "next/link";

import TranslateExperience from "@/src/components/TranslateExperience";

export default function DemoPage() {
  return (
    <TranslateExperience
      initialAppMode="demo"
      banner={
        <div className="mx-auto w-full max-w-5xl rounded-full border border-[#262626] bg-[#141414] px-4 py-3 text-center text-sm font-medium text-[#999999]">
          Demo mode —{" "}
          <Link href="/translate" className="text-white underline decoration-[#0099ff]/70 underline-offset-4">
            sign in to save your sessions
          </Link>
        </div>
      }
    />
  );
}
