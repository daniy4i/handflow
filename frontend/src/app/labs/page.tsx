import type { Metadata } from "next";

import HandFlowLabs from "@/src/components/labs/HandFlowLabs";

export const metadata: Metadata = {
  title: "HANDFLOW LABS — Classified Dossier",
  description:
    "A terminal-styled tour of how HANDFLOW works: the recognition pipeline, the ASL grammar engine, the gesture set, and the stack. Real-time ASL fingerspelling and gestures, reconstructed into natural English.",
  openGraph: {
    title: "HANDFLOW LABS — Classified Dossier",
    description:
      "How HANDFLOW works: recognition pipeline, ASL grammar engine, gestures, and the stack.",
  },
};

export default function LabsPage() {
  return <HandFlowLabs />;
}
