import { type ReactNode, useEffect } from "react";

/** A dialog over the page: closed by its button, Escape, or a click outside it. What it
 * edits is changed as it is edited -- closing it is not a choice between keeping and not. */
export function Modal({ title, onClose, children }: {
  title: string;
  onClose: () => void;
  children: ReactNode;
}) {
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [onClose]);
  return (
    <div className="modalback" onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={title}>
        <div className="modalhead">
          <h3>{title}</h3>
          <button onClick={onClose}>Done</button>
        </div>
        {children}
      </div>
    </div>
  );
}
