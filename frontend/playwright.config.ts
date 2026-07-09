import { defineConfig } from "@playwright/test";

// Auto-starts both halves of the stack the e2e/ specs need (the backend WS
// endpoint and the Next.js app that owns handFlowPipeline.worker.ts) and
// tears them down after the run -- see e2e/translate-websocket.spec.ts for
// what's actually tested and why the headless/headed distinction there
// matters.
export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  fullyParallel: false,
  // "list" for readable console output (local + CI logs); "html" so CI has
  // something to actually upload when a run fails (see ci.yml's "Upload
  // Playwright report on failure" step) -- `open: "never"` stops it from
  // popping a browser tab after a local run.
  reporter: [["list"], ["html", { open: "never" }]],
  use: {
    baseURL: "http://localhost:3000",
    permissions: ["camera"],
    // Fake camera device so the suite runs without real hardware --
    // launchOptions can only be set here or at the top of a spec file, not
    // inside a describe.use() block (that forces a new worker process).
    launchOptions: {
      args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"],
    },
  },
  webServer: [
    {
      // Invokes the venv's own uvicorn binary directly rather than "source
      // venv/bin/activate && ..." -- webServer commands run under /bin/sh,
      // which (unlike bash/zsh) doesn't support the `source` builtin.
      command: "venv/bin/uvicorn main:app --port 8000",
      cwd: "../backend",
      url: "http://localhost:8000/docs",
      reuseExistingServer: true,
      timeout: 30_000,
    },
    {
      command: "npm run dev",
      url: "http://localhost:3000",
      reuseExistingServer: true,
      timeout: 30_000,
    },
  ],
});
