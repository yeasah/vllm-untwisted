import { describe, expect, it } from "vitest";
import { needed, priorities } from "./names";

describe("what a fit is fitting to, in words", () => {
  it("says the KV a reserve makes, and only when there is one", () => {
    expect(needed(262144, 1)).toBe("at least 256K context");
    expect(needed(262144, 1.5)).toBe("at least 256K context ×1.5, 384K of KV");
  });
  it("names the priorities as the guide does", () => {
    expect(priorities(["quality", "context", "performance"])).toBe("quality › more context › speed");
    expect(priorities([])).toBe("none");
  });
});

describe("a model's handle", () => {
  it("is its name after the publisher's, made a handle", async () => {
    const { suggestedHandle } = await import("./views/Guide");
    expect(suggestedHandle("google/gemma-4-26B-A4B-it")).toBe("gemma-4-26B-A4B-it");
    expect(suggestedHandle("Org/M (beta)")).toBe("M-beta");
  });
});
