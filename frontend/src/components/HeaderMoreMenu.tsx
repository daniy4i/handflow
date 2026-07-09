"use client";

import { useRef, useState, type ReactNode } from "react";
import { MoreHorizontal } from "lucide-react";

import { useCloseOnEscape } from "@/src/hooks/useCloseOnEscape";
import { useFocusTrap } from "@/src/hooks/useFocusTrap";

// Shared style applied to every item passed in via `children`, so tools
// that normally render as standalone header pill-buttons (Tutorial,
// Dictionary, ASL Reference, How It Works, Metrics) look like a coherent
// menu list here instead — full-width rows instead of pills, left-aligned
// icon+label instead of center-aligned, no independent rounded pill shape.
export const HEADER_MORE_MENU_ITEM_CLASS =
  "flex h-11 w-full items-center gap-2.5 rounded-[12px] bg-transparent px-3 text-left text-sm font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c] [&_span]:inline";

type HeaderMoreMenuProps = {
  children: ReactNode;
};

export default function HeaderMoreMenu({ children }: HeaderMoreMenuProps) {
  const [isOpen, setIsOpen] = useState(false);
  const panelRef = useRef<HTMLDivElement | null>(null);
  useCloseOnEscape(isOpen, () => setIsOpen(false));
  useFocusTrap(isOpen, panelRef);

  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => setIsOpen((current) => !current)}
        className="inline-flex h-11 items-center gap-2 rounded border border-[#262626] bg-[#141414] px-3 text-sm font-medium text-[#F9FAFB] transition hover:border-white/35"
        aria-label="More tools: tutorial, dictionary, reference, help, metrics"
        aria-expanded={isOpen}
      >
        <MoreHorizontal className="h-4 w-4" aria-hidden="true" />
        <span className="hidden lg:inline">More</span>
      </button>

      {isOpen && (
        <>
          <div className="fixed inset-0 z-40" onClick={() => setIsOpen(false)} />
          <div
            ref={panelRef}
            tabIndex={-1}
            className="absolute right-0 top-full z-50 mt-2 flex w-60 flex-col gap-1 rounded-[18px] border border-[#262626] bg-[#141414] p-2 shadow-2xl shadow-black/50"
            role="menu"
            onClick={() => setIsOpen(false)}
          >
            {children}
          </div>
        </>
      )}
    </div>
  );
}
