import { describe, expect, it } from "vitest";
import { diffLines } from "./TemplateDiff";

describe("a template's lines beside the base model's", () => {
  it("keeps what both share and says what was added and taken away", () => {
    const got = diffLines("a\nb\nc\nd", "a\nx\nc\nd\ne");
    expect(got).toEqual([
      { kind: "same", text: "a" }, { kind: "del", text: "b" }, { kind: "add", text: "x" },
      { kind: "same", text: "c" }, { kind: "same", text: "d" }, { kind: "add", text: "e" },
    ]);
  });

  it("finds nothing in two copies of one template", () => {
    expect(diffLines("a\nb", "a\nb").every((l) => l.kind === "same")).toBe(true);
  });
});
