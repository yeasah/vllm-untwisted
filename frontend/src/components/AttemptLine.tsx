import { useState } from "react";
import { k, kvLabel } from "../names";
import { RunsAs } from "./RunsAs";

interface SpecPoint { fill: number; tokens_per_s: number | null; mean_accepted: number | null;
                     sample?: string }
interface Speculation { shallow: SpecPoint; deep: SpecPoint | null; collapses?: boolean;
                        /** Scheduled off at every batch: plain decode, its drafter loaded. */
                        off?: boolean }

/** What a start's speculator did: its rate and the tokens a step it kept, at no context and
 * at depth (`speculation.probe`). */
function SpeculationLine({ s }: { s: Speculation }) {
  const at = (p: SpecPoint, where: string) => `${p.tokens_per_s ?? "?"} tok/s`
    + (p.mean_accepted != null ? `, ${p.mean_accepted} a step` : "") + ` ${where}`;
  return (
    <span className={s.collapses ? "warn" : "quiet"}
          title={"decoding with its speculator, as the fit probed it once started"
            + [s.shallow, s.deep].filter((p): p is SpecPoint => !!p?.sample)
              .map((p) => `\n\nat ${k(p.fill)}: ${p.sample}…`).join("")}>
      {" "}· {s.off ? "plain decode, its speculator scheduled off" : "speculating"}: {at(s.shallow, "at no context")}
      {s.deep ? `; ${at(s.deep, `at ${k(s.deep.fill)}`)}` : ""}
    </span>
  );
}

/** One start of a fit: what it was and how it went -- and, once stopped, its engine's last
 * lines, the only place why it came up short is often said. */
export function AttemptLine({ a }: { a: Record<string, unknown> }) {
  const [open, setOpen] = useState<"log" | "config" | null>(null);
  const log = (a.log as string[] | undefined) ?? [];
  const config = a.config_yaml as string | undefined;
  const flip = (what: "log" | "config") => setOpen(open === what ? null : what);
  return (
    <li className={String(a.outcome)}>
      {a.quant ? `${String(a.quant)}${a.kv_cache_dtype ? " · " : ""}` : ""}
      {a.kv_cache_dtype ? `${kvLabel(String(a.kv_cache_dtype))} KV` : ""}
      {a.backend ? <span className="quiet" title="the attention backend its log says it got"> ({String(a.backend)})</span> : null}
      {a.context ? ` at ${k(Number(a.context))}` : ""}: <b>{String(a.outcome)}</b>
      {a.detail ? ` -- ${String(a.detail)}` : ""}
      {a.speculation ? <SpeculationLine s={a.speculation as Speculation} /> : null}
      {/* Under way: its engine's own page, with the log as it is written. */}
      {a.outcome === "starting" && a.run_id ? (
        <a className="quietlink" href={`#/engine/${encodeURIComponent(String(a.run_id))}`}> its engine →</a>
      ) : null}
      {log.length > 0 && (
        <button className="add" onClick={() => flip("log")}>{open === "log" ? "hide log" : "log"}</button>
      )}
      {config && (
        <button className="add" onClick={() => flip("config")}>{open === "config" ? "hide config" : "config"}</button>
      )}
      {open === "log" && <pre className="enginelog">{log.join("\n")}</pre>}
      {open === "config" && <RunsAs config={config!} command={String(a.command ?? "")} />}
    </li>
  );
}
