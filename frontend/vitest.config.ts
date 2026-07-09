import { configDefaults, defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // e2e/ holds Playwright specs (a different test runner, driven via
    // `npm run test:e2e`) -- without this, vitest's default *.spec.ts
    // pattern also picks them up and fails, since they call
    // @playwright/test's test.describe() outside of a Playwright run.
    exclude: [...configDefaults.exclude, "e2e/**"],
  },
});
