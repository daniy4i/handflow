"use client";

import { useEffect, useState } from "react";

// Interactive analog of the spec's "interactive floor-plan map", rebuilt for
// HANDFLOW: the 21 MediaPipe hand landmarks HANDFLOW actually consumes, drawn as
// a hand skeleton in the act accent color. Hovering a point inspects its index
// and anatomical name; an idle "scan" sweeps the fingertips. Pure SVG, no real
// MediaPipe — this is a diagram, not a live feed.

type Landmark = { id: number; name: string; x: number; y: number };

// Normalized to a 0..100 viewBox, palm facing camera, fingers up.
const LANDMARKS: Landmark[] = [
  { id: 0, name: "WRIST", x: 50, y: 93 },
  { id: 1, name: "THUMB CMC", x: 37, y: 80 },
  { id: 2, name: "THUMB MCP", x: 27, y: 70 },
  { id: 3, name: "THUMB IP", x: 19, y: 62 },
  { id: 4, name: "THUMB TIP", x: 12, y: 54 },
  { id: 5, name: "INDEX MCP", x: 42, y: 57 },
  { id: 6, name: "INDEX PIP", x: 40, y: 43 },
  { id: 7, name: "INDEX DIP", x: 39, y: 33 },
  { id: 8, name: "INDEX TIP", x: 38, y: 24 },
  { id: 9, name: "MIDDLE MCP", x: 51, y: 55 },
  { id: 10, name: "MIDDLE PIP", x: 51, y: 39 },
  { id: 11, name: "MIDDLE DIP", x: 51, y: 28 },
  { id: 12, name: "MIDDLE TIP", x: 51, y: 18 },
  { id: 13, name: "RING MCP", x: 59, y: 57 },
  { id: 14, name: "RING PIP", x: 61, y: 43 },
  { id: 15, name: "RING DIP", x: 62, y: 33 },
  { id: 16, name: "RING TIP", x: 63, y: 24 },
  { id: 17, name: "PINKY MCP", x: 67, y: 62 },
  { id: 18, name: "PINKY PIP", x: 70, y: 51 },
  { id: 19, name: "PINKY DIP", x: 72, y: 43 },
  { id: 20, name: "PINKY TIP", x: 74, y: 36 },
];

// Standard MediaPipe HAND_CONNECTIONS.
const CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], // thumb
  [0, 5], [5, 6], [6, 7], [7, 8], // index
  [5, 9], [9, 10], [10, 11], [11, 12], // middle
  [9, 13], [13, 14], [14, 15], [15, 16], // ring
  [13, 17], [17, 18], [18, 19], [19, 20], // pinky
  [0, 17], // palm base
];

const FINGERTIPS = [4, 8, 12, 16, 20];

export default function HandLandmarkMap({ accent }: { accent: string }) {
  const [hovered, setHovered] = useState<number | null>(null);
  const [scanIndex, setScanIndex] = useState(0);

  // Idle "scanning" beam that steps through the fingertips when nothing is
  // being hovered — gives the diagram life without being distracting.
  useEffect(() => {
    if (hovered !== null) {
      return;
    }
    const interval = window.setInterval(() => {
      setScanIndex((current) => (current + 1) % FINGERTIPS.length);
    }, 900);
    return () => window.clearInterval(interval);
  }, [hovered]);

  const scannedId = hovered === null ? FINGERTIPS[scanIndex] : null;
  const active = hovered !== null ? LANDMARKS[hovered] : null;

  return (
    <div className="relative aspect-square w-full overflow-hidden rounded-[16px] border border-[var(--labs-line)] bg-[#08090c]">
      {/* faint blueprint grid */}
      <div
        className="pointer-events-none absolute inset-0 opacity-40"
        style={{
          backgroundImage:
            "repeating-linear-gradient(0deg, rgba(255,255,255,0.05) 0 1px, transparent 1px 24px), repeating-linear-gradient(90deg, rgba(255,255,255,0.05) 0 1px, transparent 1px 24px)",
        }}
        aria-hidden="true"
      />

      <svg viewBox="0 0 100 100" className="absolute inset-0 h-full w-full">
        {CONNECTIONS.map(([a, b]) => (
          <line
            key={`${a}-${b}`}
            x1={LANDMARKS[a].x}
            y1={LANDMARKS[a].y}
            x2={LANDMARKS[b].x}
            y2={LANDMARKS[b].y}
            stroke={accent}
            strokeOpacity={0.42}
            strokeWidth={0.9}
            strokeLinecap="round"
          />
        ))}

        {LANDMARKS.map((point) => {
          const isActive = hovered === point.id;
          const isScanned = scannedId === point.id;
          return (
            <g key={point.id}>
              {(isActive || isScanned) && (
                <circle
                  cx={point.x}
                  cy={point.y}
                  r={4}
                  fill="none"
                  stroke={accent}
                  strokeWidth={0.7}
                  strokeOpacity={0.6}
                  className={isScanned && !isActive ? "labs-pin-pulse" : undefined}
                />
              )}
              <circle
                cx={point.x}
                cy={point.y}
                r={isActive ? 2.6 : 1.7}
                fill={isActive || isScanned ? accent : "#0b0d12"}
                stroke={accent}
                strokeWidth={0.8}
                className="pointer-events-none transition-[r] duration-150"
              />
              {/* invisible larger hit target — the visible node is too small to reliably hover */}
              <circle
                cx={point.x}
                cy={point.y}
                r={4}
                fill="transparent"
                className="cursor-pointer"
                onMouseEnter={() => setHovered(point.id)}
                onMouseLeave={() => setHovered((c) => (c === point.id ? null : c))}
              />
            </g>
          );
        })}
      </svg>

      {/* readout: index + name of the active/scanned point */}
      <div className="pointer-events-none absolute left-3 top-3 flex flex-col gap-0.5">
        <span className="labs-mono text-[9px] text-[var(--labs-label)]">Landmark Map</span>
        <span className="labs-mono text-[10px]" style={{ color: accent }}>
          {active
            ? `#${active.id.toString().padStart(2, "0")} · ${active.name}`
            : "HOVER A NODE // 21 POINTS"}
        </span>
      </div>

      <div className="pointer-events-none absolute bottom-3 right-3 labs-mono text-[9px] text-[var(--labs-muted)]">
        MEDIAPIPE HANDS
      </div>
    </div>
  );
}
