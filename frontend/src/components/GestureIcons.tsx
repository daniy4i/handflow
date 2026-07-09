"use client";

type GestureIconProps = {
  className?: string;
};

export const ThumbsUpIcon = ({ className = "h-12 w-12" }: GestureIconProps) => (
  <svg viewBox="0 0 48 48" className={className} aria-label="Thumbs up handshape" role="img">
    <rect x="13" y="22" width="22" height="18" rx="4" fill="#F5A623" />
    <rect x="10" y="8" width="8" height="18" rx="4" fill="#F5A623" />
    <rect x="21" y="18" width="5" height="8" rx="2" fill="#F5A623" />
    <rect x="27" y="18" width="5" height="8" rx="2" fill="#F5A623" />
    <rect x="33" y="18" width="5" height="8" rx="2" fill="#F5A623" />
  </svg>
);

export const ThumbsDownIcon = ({ className = "h-12 w-12" }: GestureIconProps) => (
  <svg viewBox="0 0 48 48" className={className} aria-label="Thumbs down handshape" role="img">
    <rect x="13" y="8" width="22" height="18" rx="4" fill="#EF4444" />
    <rect x="10" y="22" width="8" height="18" rx="4" fill="#EF4444" />
    <rect x="21" y="22" width="5" height="8" rx="2" fill="#EF4444" />
    <rect x="27" y="22" width="5" height="8" rx="2" fill="#EF4444" />
    <rect x="33" y="22" width="5" height="8" rx="2" fill="#EF4444" />
  </svg>
);

export const ILYIcon = ({ className = "h-12 w-12" }: GestureIconProps) => (
  <svg viewBox="0 0 48 48" className={className} aria-label="I love you handshape" role="img">
    <rect x="12" y="20" width="24" height="20" rx="5" fill="#8B5CF6" />
    <rect x="12" y="4" width="6" height="22" rx="3" fill="#8B5CF6" />
    <rect x="30" y="4" width="6" height="22" rx="3" fill="#8B5CF6" />
    <rect x="4" y="22" width="12" height="8" rx="4" fill="#8B5CF6" />
    <rect x="20" y="16" width="6" height="8" rx="3" fill="#8B5CF6" />
    <rect x="26" y="16" width="6" height="8" rx="3" fill="#8B5CF6" />
  </svg>
);

export const OpenPalmIcon = ({ className = "h-12 w-12" }: GestureIconProps) => (
  <svg viewBox="0 0 48 48" className={className} aria-label="Open palm handshape" role="img">
    <rect x="12" y="24" width="24" height="18" rx="5" fill="#F59E0B" />
    <rect x="12" y="4" width="6" height="24" rx="3" fill="#F59E0B" />
    <rect x="19" y="4" width="5" height="24" rx="2.5" fill="#F59E0B" />
    <rect x="25" y="4" width="5" height="24" rx="2.5" fill="#F59E0B" />
    <rect x="31" y="4" width="5" height="24" rx="2.5" fill="#F59E0B" />
    <rect x="4" y="24" width="12" height="8" rx="4" fill="#F59E0B" />
  </svg>
);

export const FistIcon = ({ className = "h-12 w-12" }: GestureIconProps) => (
  <svg viewBox="0 0 48 48" className={className} aria-label="Closed fist handshape" role="img">
    <rect x="10" y="10" width="28" height="30" rx="6" fill="#10B981" />
    <rect x="12" y="8" width="5" height="8" rx="2.5" fill="#10B981" />
    <rect x="18" y="7" width="5" height="8" rx="2.5" fill="#10B981" />
    <rect x="24" y="7" width="5" height="8" rx="2.5" fill="#10B981" />
    <rect x="30" y="8" width="5" height="8" rx="2.5" fill="#10B981" />
  </svg>
);

export const OKIcon = ({ className = "h-12 w-12" }: GestureIconProps) => (
  <svg viewBox="0 0 48 48" className={className} aria-label="OK handshape" role="img">
    <circle cx="18" cy="18" r="8" fill="none" stroke="#3B82F6" strokeWidth="6" />
    <rect x="24" y="4" width="5" height="24" rx="2.5" fill="#3B82F6" />
    <rect x="30" y="4" width="5" height="24" rx="2.5" fill="#3B82F6" />
    <rect x="36" y="6" width="5" height="22" rx="2.5" fill="#3B82F6" />
    <rect x="18" y="24" width="20" height="16" rx="5" fill="#3B82F6" />
  </svg>
);
