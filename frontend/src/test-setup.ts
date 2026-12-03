// What the views reach for in a browser: fetch, answered from a table of paths, and an
// EventSource the test drives.
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

// Unmount what each test rendered: Testing Library does this by itself only with globals on.
afterEach(cleanup);

export const responses: Record<string, unknown> = {};

export function serve(path: string, body: unknown) {
  responses[path] = body;
}

vi.stubGlobal("fetch", async (path: string) => {
  if (!(path in responses)) return new Response(JSON.stringify({ detail: "no" }), { status: 404 });
  return new Response(JSON.stringify(responses[path]), { status: 200 });
});

export class FakeSource {
  static last: FakeSource | null = null;
  listeners = new Map<string, (e: MessageEvent) => void>();
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  constructor() {
    FakeSource.last = this;
    queueMicrotask(() => this.onopen?.());
  }
  addEventListener(type: string, fn: (e: MessageEvent) => void) {
    this.listeners.set(type, fn);
  }
  close() {}
  emit(type: string, data: unknown) {
    this.listeners.get(type)?.({ data: JSON.stringify(data) } as MessageEvent);
  }
}

vi.stubGlobal("EventSource", FakeSource);
