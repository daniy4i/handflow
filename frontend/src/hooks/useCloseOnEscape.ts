"use client";

import { useEffect } from "react";

/** Closes an open modal/drawer on Escape — standard keyboard behavior that
 * every dismissible overlay in the app should support, not just the ones
 * with a visible close button. */
export function useCloseOnEscape(isOpen: boolean, onClose: () => void) {
  useEffect(() => {
    if (!isOpen) {
      return;
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, onClose]);
}
