// What is fitting or surveying, on every page: one at a time on the manager, holding a card
// for minutes -- and a survey whose guide is gone is easy to lose. Said in the header, with
// where it is followed and a way to stop it.
import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import { useEvents } from "../api/events";
import { Act } from "./Act";

interface Running { kind: "fit" | "survey"; name: string; intent?: string; slot?: string }

export function Activity() {
  const [running, setRunning] = useState<Running | null>(null);
  const load = useCallback(() => {
    api.activity().then((a) => setRunning(a.running as Running | null)).catch(() => {});
  }, []);
  useEffect(load, [load]);
  useEvents("fit.started", load);
  useEvents("fit.done", load);
  useEvents("survey.started", load);
  useEvents("survey.done", load);
  if (!running) return null;
  const where = running.kind === "fit" && running.intent ? `#/fit/${encodeURIComponent(running.intent)}` : "#/guide";
  return (
    <span className="activity">
      <span className="spinner" aria-hidden />
      <a className="quietlink" href={where}>
        {running.kind === "fit" ? `Fitting ${running.name}` : `Surveying ${running.name}${running.slot ? ` in ${running.slot}` : ""}`}
      </a>
      <Act className="add" run={() => api.cancelFit().then(load)}>cancel</Act>
    </span>
  );
}
