export type VideoCaptureMethod = "requestVideoFrameCallback" | "requestAnimationFrame";

type VideoLike = {
  requestVideoFrameCallback?: unknown;
  cancelVideoFrameCallback?: unknown;
};

export function selectVideoCaptureMethod(
  video: VideoLike,
  forceAnimationFrame = false,
): VideoCaptureMethod {
  if (
    !forceAnimationFrame &&
    typeof video.requestVideoFrameCallback === "function" &&
    typeof video.cancelVideoFrameCallback === "function"
  ) {
    return "requestVideoFrameCallback";
  }

  return "requestAnimationFrame";
}
