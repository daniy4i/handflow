"use client";

import { useRef, useState, type PointerEvent as ReactPointerEvent } from "react";

import {
  FistIcon,
  ILYIcon,
  OKIcon,
  OpenPalmIcon,
  ThumbsDownIcon,
  ThumbsUpIcon,
} from "@/src/components/GestureIcons";
import { GESTURE_STICKERS } from "./labsData";

// Interactive analog of the spec's draggable "sticker collage", rebuilt for
// HANDFLOW: the static gesture set HANDFLOW's Gesture Mode actually recognizes,
// as freeform draggable stickers over the act's tinted backdrop.
// Freeform pointer-drag, no snapping (per spec), clamped to the drop zone.

const ICONS: Record<string, (props: { className?: string }) => JSX.Element> = {
  good: ThumbsUpIcon,
  bad: ThumbsDownIcon,
  stop: OpenPalmIcon,
  ily: ILYIcon,
  yes: FistIcon,
  okay: OKIcon,
};

type Pos = { x: number; y: number };

type DragState = {
  id: string;
  pointerId: number;
  originX: number;
  originY: number;
  startX: number;
  startY: number;
};

export default function GestureStickers({ accent }: { accent: string }) {
  const zoneRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<DragState | null>(null);
  const [positions, setPositions] = useState<Record<string, Pos>>(() =>
    Object.fromEntries(GESTURE_STICKERS.map((s) => [s.id, { x: s.x, y: s.y }])),
  );
  // Most-recently-grabbed sticker floats above the rest.
  const [topId, setTopId] = useState<string | null>(null);

  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>, id: string) => {
    const zone = zoneRef.current;
    if (!zone) {
      return;
    }
    event.currentTarget.setPointerCapture(event.pointerId);
    dragRef.current = {
      id,
      pointerId: event.pointerId,
      originX: event.clientX,
      originY: event.clientY,
      startX: positions[id].x,
      startY: positions[id].y,
    };
    setTopId(id);
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    const zone = zoneRef.current;
    if (!drag || !zone || drag.pointerId !== event.pointerId) {
      return;
    }
    const rect = zone.getBoundingClientRect();
    const dxPct = ((event.clientX - drag.originX) / rect.width) * 100;
    const dyPct = ((event.clientY - drag.originY) / rect.height) * 100;
    // Clamp so a sticker can't be dragged fully out of the zone.
    const x = Math.min(86, Math.max(0, drag.startX + dxPct));
    const y = Math.min(82, Math.max(0, drag.startY + dyPct));
    setPositions((current) => ({ ...current, [drag.id]: { x, y } }));
  };

  const endDrag = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (dragRef.current?.pointerId === event.pointerId) {
      dragRef.current = null;
    }
  };

  return (
    <div
      ref={zoneRef}
      className="relative aspect-[4/5] w-full touch-none overflow-hidden rounded-[16px] border border-[var(--labs-line)] bg-[#0a1610] sm:aspect-square"
    >
      {/* drag hint marquee */}
      <div className="pointer-events-none absolute inset-x-0 top-0 z-20 overflow-hidden border-b border-white/5 bg-black/30 py-1">
        <div className="labs-marquee-track">
          {Array.from({ length: 2 }).map((_, copy) => (
            <span key={copy} className="flex shrink-0">
              {Array.from({ length: 6 }).map((__, i) => (
                <span key={i} className="labs-mono px-4 text-[9px]" style={{ color: accent }}>
                  DRAG + DROP GESTURES •
                </span>
              ))}
            </span>
          ))}
        </div>
      </div>

      {/* center badge with a hazard banner (decorative -- "S" for Sign, not a brand mark) */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute left-1/2 top-1/2 z-0 -translate-x-1/2 -translate-y-1/2 text-center"
      >
        <div className="grid h-14 w-14 place-items-center rounded-2xl border-2 border-white/70 bg-black/40 text-lg font-black text-white">
          S
        </div>{" "}
        <div
          className="mt-2 -rotate-3 rounded px-3 py-1 text-[11px] font-black tracking-wide text-black"
          style={{ backgroundColor: accent }}
        >
          SIGN LANGUAGE
        </div>
      </div>

      {GESTURE_STICKERS.map((sticker) => {
        const Icon = ICONS[sticker.id];
        const pos = positions[sticker.id];
        return (
          <div
            key={sticker.id}
            role="button"
            tabIndex={0}
            aria-label={`${sticker.name} gesture sticker — drag to move`}
            onPointerDown={(event) => handlePointerDown(event, sticker.id)}
            onPointerMove={handlePointerMove}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
            className="absolute z-10 flex w-[26%] cursor-grab select-none flex-col items-center gap-1 rounded-2xl border border-white/15 bg-[#111]/85 p-2 shadow-lg shadow-black/40 backdrop-blur-sm transition-shadow active:cursor-grabbing active:shadow-2xl"
            style={{
              left: `${pos.x}%`,
              top: `${pos.y}%`,
              transform: `rotate(${sticker.rot}deg)`,
              zIndex: topId === sticker.id ? 30 : 10,
            }}
          >
            {Icon ? (
              <Icon className="h-9 w-9" />
            ) : (
              <span className="grid h-9 min-w-9 place-items-center rounded-xl border border-white/15 bg-white/10 px-2 text-xs font-black text-white">
                {sticker.name}
              </span>
            )}
            <span className="labs-mono text-[8px] text-white">{sticker.name}</span>
          </div>
        );
      })}
    </div>
  );
}
