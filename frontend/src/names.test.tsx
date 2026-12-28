import { describe, expect, it } from "vitest";
import { listSaid, ofBase, performanceOf } from "./names";

describe("what a fit is fitting to, in words", () => {
  it("says performance as a share of base, as the priorities do", () => {
    expect(ofBase(0.28)).toBe("72%");
    expect(ofBase(0)).toBe("100%");
    expect(performanceOf({ slowdown: 0.22, speedup: 1.5 })).toBe("117%");
    expect(performanceOf({ slowdown: 0.28 })).toBe("72%");
  });
  it("says the list as the guide does", () => {
    expect(listSaid([{ attribute: "context", target: 32768 }, { attribute: "performance", target: 0.7 },
                     { attribute: "quality", best: true, measure: "bpw" }]))
      .toBe("context 32K › performance 70% › best quality");
    expect(listSaid(undefined)).toBe("none");
  });
});

describe("a model's handle", () => {
  it("is its name after the publisher's, made a handle", async () => {
    const { suggestedHandle } = await import("./views/Guide");
    expect(suggestedHandle("google/gemma-4-26B-A4B-it")).toBe("gemma-4-26B-A4B-it");
    expect(suggestedHandle("Org/M (beta)")).toBe("M-beta");
  });
});
