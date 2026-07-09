import { describe, expect, it } from "vitest";

import { selectVideoCaptureMethod } from "./videoCaptureMethod";

describe("selectVideoCaptureMethod", () => {
  it("uses requestVideoFrameCallback when the browser exposes the full API", () => {
    const method = selectVideoCaptureMethod({
      requestVideoFrameCallback: () => 1,
      cancelVideoFrameCallback: () => undefined,
    });

    expect(method).toBe("requestVideoFrameCallback");
  });

  it("falls back to requestAnimationFrame when requestVideoFrameCallback is missing", () => {
    const method = selectVideoCaptureMethod({});

    expect(method).toBe("requestAnimationFrame");
  });

  it("falls back to requestAnimationFrame when forced for a live smoke test", () => {
    const method = selectVideoCaptureMethod(
      {
        requestVideoFrameCallback: () => 1,
        cancelVideoFrameCallback: () => undefined,
      },
      true,
    );

    expect(method).toBe("requestAnimationFrame");
  });
});
