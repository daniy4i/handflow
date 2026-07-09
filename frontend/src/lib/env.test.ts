import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// Each test needs a fresh module instance because `hasWarned` is
// module-level state that should only ever fire once per page load —
// vi.resetModules() re-imports env.ts fresh so tests don't leak into
// each other.
async function importEnv() {
  const mod = await import("./env");
  return mod;
}

describe("warnIfMisconfigured", () => {
  const originalApiUrl = process.env.NEXT_PUBLIC_API_URL;
  const originalWsUrl = process.env.NEXT_PUBLIC_WS_URL;

  beforeEach(() => {
    vi.resetModules();
    vi.spyOn(console, "warn").mockImplementation(() => {});
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    if (originalApiUrl === undefined) {
      delete process.env.NEXT_PUBLIC_API_URL;
    } else {
      process.env.NEXT_PUBLIC_API_URL = originalApiUrl;
    }
    if (originalWsUrl === undefined) {
      delete process.env.NEXT_PUBLIC_WS_URL;
    } else {
      process.env.NEXT_PUBLIC_WS_URL = originalWsUrl;
    }
  });

  it("does nothing on localhost — a missing env var there is a valid local setup, not a bug", async () => {
    delete process.env.NEXT_PUBLIC_API_URL;
    vi.stubGlobal("window", { location: { hostname: "localhost" } });

    const { warnIfMisconfigured } = await importEnv();
    warnIfMisconfigured();

    expect(console.warn).not.toHaveBeenCalled();
  });

  it("warns when deployed to a real domain with no NEXT_PUBLIC_API_URL set", async () => {
    delete process.env.NEXT_PUBLIC_API_URL;
    process.env.NEXT_PUBLIC_WS_URL = "wss://api.example.com/ws/translate";
    vi.stubGlobal("window", { location: { hostname: "handflow.app" } });

    const { warnIfMisconfigured } = await importEnv();
    warnIfMisconfigured();

    expect(console.warn).toHaveBeenCalledTimes(1);
    expect(console.warn).toHaveBeenCalledWith(expect.stringContaining("NEXT_PUBLIC_API_URL"));
  });

  it("does not warn when both URLs are configured on a real domain", async () => {
    process.env.NEXT_PUBLIC_API_URL = "https://api.example.com";
    process.env.NEXT_PUBLIC_WS_URL = "wss://api.example.com/ws/translate";
    vi.stubGlobal("window", { location: { hostname: "handflow.app" } });

    const { warnIfMisconfigured } = await importEnv();
    warnIfMisconfigured();

    expect(console.warn).not.toHaveBeenCalled();
  });

  it("only warns once even if called multiple times", async () => {
    delete process.env.NEXT_PUBLIC_API_URL;
    delete process.env.NEXT_PUBLIC_WS_URL;
    vi.stubGlobal("window", { location: { hostname: "handflow.app" } });

    const { warnIfMisconfigured } = await importEnv();
    warnIfMisconfigured();
    warnIfMisconfigured();
    warnIfMisconfigured();

    expect(console.warn).toHaveBeenCalledTimes(1);
  });
});

describe("API_URL / WS_URL", () => {
  it("fall back to localhost defaults when unset", async () => {
    delete process.env.NEXT_PUBLIC_API_URL;
    delete process.env.NEXT_PUBLIC_WS_URL;
    vi.resetModules();

    const { API_URL, WS_URL } = await importEnv();

    expect(API_URL).toBe("http://localhost:8000");
    expect(WS_URL).toBe("ws://localhost:8000/ws/translate");
  });
});
