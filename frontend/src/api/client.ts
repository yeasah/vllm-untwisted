// The manager's API, typed from its own OpenAPI schema (`npm run api` regenerates
// schema.ts). Endpoints that answer with plain dicts are typed here by hand, as narrowly as
// the views need -- each is a place the schema could say more.
import type { components } from "./schema";

export type Engine = components["schemas"]["EngineOut"];
export type Intent = components["schemas"]["IntentOut"];
export type Slot = components["schemas"]["SlotOut"];

export interface Point {
  kv_cache_dtype: string;
  context: number;
  feasible: boolean;
  why: string | null;
  token_ms: number | null;
  slowdown: number | null;
  vram_share: number | null;
  kv_tokens: number | null;
  measured: boolean;
}

export interface Compromise {
  bound: string;
  from: unknown;
  to: unknown;
  with: string;
  detail: string;
}

export interface Fit {
  slot: string;
  slot_id: string | null;
  tier: number;
  config: string | null;
  config_id: string | null;
  fitted_at: string;
  stale: string[];
  improvable: string[];
  need_tokens: number | null;
  measured: Record<string, unknown> | null;
  attempts: Record<string, unknown>[];
  points: Point[];
  compromises: Compromise[];
}

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const r = await fetch(path, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!r.ok) {
    let detail = r.statusText;
    try {
      const j = await r.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch {
      /* not JSON: the status text will do */
    }
    throw new ApiError(r.status, detail);
  }
  return (await r.json()) as T;
}

export const api = {
  engines: () => call<Engine[]>("GET", "/api/engines"),
  intents: () => call<Intent[]>("GET", "/api/intents"),
  slots: () => call<Slot[]>("GET", "/api/slots"),
  fits: (intent: string) =>
    call<Fit[]>("GET", `/api/intents/${encodeURIComponent(intent)}/fits`),
  stopEngine: (id: string) =>
    call<Engine>("POST", `/api/engines/${encodeURIComponent(id)}/stop`),
};
