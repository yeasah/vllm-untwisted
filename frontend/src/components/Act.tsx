// A button that starts something: from the click it says so -- a spinner, and disabled --
// until what it asked for answers, or, with `busy`, until the first word of it arrives on
// the stream (a fit's start, a survey's first line). Nothing launched looks like nothing.
import { type ReactNode, useState } from "react";

export function Act({ run, children, busy = false, disabled = false, className, title }: {
  run: () => Promise<unknown> | unknown;
  children: ReactNode;
  /** Still under way after `run` has answered: its first status not yet arrived. */
  busy?: boolean;
  disabled?: boolean;
  className?: string;
  title?: string;
}) {
  const [pending, setPending] = useState(false);
  const on = pending || busy;
  return (
    <button className={[className, on ? "acting" : ""].filter(Boolean).join(" ")} title={title}
            disabled={disabled || on} aria-busy={on}
            onClick={async () => {
              setPending(true);
              try { await run(); } finally { setPending(false); }
            }}>
      {on && <span className="spinner" aria-hidden />}{children}
    </button>
  );
}
