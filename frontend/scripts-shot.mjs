// A screenshot of a running UI, and any errors its page logged -- for seeing a change as a
// browser draws it, from a box with no display.
//
//   node scripts-shot.mjs URL OUT.png [light|dark] [click-text...]
//
// Needs Playwright's headless Chromium (`npx playwright install chromium-headless-shell`).
import { chromium } from "@playwright/test";

const [url, out, scheme = "light", ...clicks] = process.argv.slice(2);
if (!url || !out) {
  console.error("usage: node scripts-shot.mjs URL OUT.png [light|dark] [click-text...]");
  process.exit(2);
}
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1100, height: 760 }, colorScheme: scheme });
const errors = [];
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
page.on("pageerror", (e) => errors.push(String(e)));
await page.goto(url, { waitUntil: "networkidle" });
for (const text of clicks) {
  await page.getByText(text, { exact: true }).first().click();
  await page.waitForLoadState("networkidle");
}
await page.screenshot({ path: out, fullPage: true });
await browser.close();
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
