// Cancelling a fit, with a queue behind it: just this one, or the queued ones too. With
// nothing queued, it cancels at once, as it always did.
import { useEffect, useState } from "react";
import { api } from "../api/client";
import { useEvents } from "../api/events";
import { Act } from "./Act";

export function CancelFit({ label = "cancel", className, onCancel }: {
  label?: string;
  className?: string;
  /** Told when it is asked, before the stream says it ended. */
  onCancel?: () => void;
}) {
  const [queued, setQueued] = useState(0);
  const [asking, setAsking] = useState(false);
  useEffect(() => { api.fitQueue().then((q) => setQueued(q.length)).catch(() => {}); }, []);
  useEvents("fit.queue", ({ data }) => setQueued((data.queue as unknown[]).length));
  const cancel = (all: boolean) => {
    setAsking(false);
    onCancel?.();
    return api.cancelFit(all);
  };
  if (!asking) {
    return <Act className={className} run={() => (queued ? setAsking(true) : cancel(false))}>{label}</Act>;
  }
  return (
    <span className="confirm">
      cancel <Act run={() => cancel(false)}>just this one</Act>
      <Act run={() => cancel(true)}>this and the {queued} queued</Act>
      <button className="add" onClick={() => setAsking(false)}>never mind</button>
    </span>
  );
}
