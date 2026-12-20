// The manager's one event stream (`api/events.py`): typed events, multiplexed. Views never
// poll for state -- they fetch once and keep up from here, which is the stream's contract.
import { useEffect, useRef, useState } from "react";

export interface ManagerEvent {
  type: string;
  data: Record<string, unknown>;
}

type Listener = (event: ManagerEvent) => void;

/** One connection for the page, shared by every view, reconnecting with backoff. */
class Stream {
  private source: EventSource | null = null;
  private listeners = new Set<Listener>();
  private retry = 1000;
  connected = false;
  private onStatus = new Set<(up: boolean) => void>();

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener);
    this.open();
    return () => this.listeners.delete(listener);
  }

  status(fn: (up: boolean) => void): () => void {
    this.onStatus.add(fn);
    fn(this.connected);
    return () => this.onStatus.delete(fn);
  }

  private setConnected(up: boolean) {
    this.connected = up;
    this.onStatus.forEach((fn) => fn(up));
  }

  private open() {
    if (this.source) return;
    const source = new EventSource("/api/events");
    this.source = source;
    source.onopen = () => {
      this.retry = 1000;
      this.setConnected(true);
    };
    source.onerror = () => {
      // The browser retries on its own for a dropped connection, but not after the
      // manager closed the stream on shutdown; start over either way, more slowly each time.
      source.close();
      this.source = null;
      this.setConnected(false);
      setTimeout(() => this.listeners.size && this.open(), this.retry);
      this.retry = Math.min(this.retry * 2, 15000);
    };
    // Typed SSE events arrive by name, not on `onmessage`; dispatch every name the same way.
    const forward = (type: string) => (e: MessageEvent) => {
      const event = { type, data: JSON.parse(e.data) };
      this.listeners.forEach((fn) => fn(event));
    };
    for (const type of EVENT_TYPES) source.addEventListener(type, forward(type));
  }
}

/** Every event the manager publishes, by name. */
export const EVENT_TYPES = [
  "config.added", "config.deleted", "config.renamed", "config.changed",
  "engine.state", "engine.log", "engine.released", "engine.reclaimed",
  "fit.started", "fit.planning", "fit.planned", "fit.attempt", "fit.points", "fit.slot", "fit.done", "fit.queue",
  "survey.started", "survey.planning", "survey.done",
  "download.progress", "download.done", "intent.changed", "devices.sample", "slots.changed", "engine.paging", "storage.changed", "regress.started", "regress.done", "box.measured", "updates.changed",
] as const;

const stream = new Stream();

/** Call `handler` for each event whose type starts with `prefix`. */
export function useEvents(prefix: string, handler: Listener) {
  const ref = useRef(handler);
  ref.current = handler;
  useEffect(
    () => stream.subscribe((e) => e.type.startsWith(prefix) && ref.current(e)),
    [prefix],
  );
}

export function useConnected(): boolean {
  const [up, setUp] = useState(stream.connected);
  useEffect(() => stream.status(setUp), []);
  return up;
}
