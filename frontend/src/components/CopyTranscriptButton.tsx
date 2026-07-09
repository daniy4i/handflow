"use client";

import { Copy } from "lucide-react";
import { toast } from "sonner";

type CopyTranscriptButtonProps = {
  text: string;
};

export default function CopyTranscriptButton({ text }: CopyTranscriptButtonProps) {
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      toast("Copied!");
    } catch {
      toast("Couldn't copy — try selecting and copying the text manually");
    }
  };

  return (
    <button
      type="button"
      onClick={copy}
      className="inline-flex h-11 items-center gap-2 rounded-full border border-white/10 bg-[#141414] px-5 text-sm font-medium text-white transition hover:bg-[#1c1c1c]"
    >
      <Copy className="h-4 w-4" aria-hidden="true" />
      Copy transcript
    </button>
  );
}
