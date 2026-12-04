// A model's card -- its README, rendered here, since the hub's pages refuse to be framed --
// with a link out. The README is someone else's markdown, so what it renders to is sanitized
// before it is shown, and its relative links and images are pointed at the hub.
import DOMPurify from "dompurify";
import { marked } from "marked";
import { useEffect, useState } from "react";
import { api } from "../api/client";

export function ModelCard({ repo }: { repo: string }) {
  const [html, setHtml] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setHtml(null);
    setError(null);
    api.readme(repo).then((r) => setHtml(render(r.text, repo))).catch((e) => setError(e.message));
  }, [repo]);
  const hub = `https://huggingface.co/${repo}`;
  return (
    <div className="modelcard">
      <p className="quiet">
        Its model card, from the hub · <a href={hub} target="_blank" rel="noopener noreferrer">open on Hugging Face</a>
      </p>
      {error && <p className="warn">The card could not be read: {error}</p>}
      {!error && html === null && <p className="quiet">Reading the card…</p>}
      {html !== null && <div className="readme" dangerouslySetInnerHTML={{ __html: html }} />}
    </div>
  );
}

/** Markdown to sanitized HTML, relative URLs resolved against the repo on the hub. */
export function render(markdown: string, repo: string): string {
  const raw = marked.parse(markdown, { async: false }) as string;
  const clean = DOMPurify.sanitize(raw, { USE_PROFILES: { html: true } });
  const doc = new DOMParser().parseFromString(`<div>${clean}</div>`, "text/html");
  const root = doc.body.firstElementChild!;
  const absolute = (url: string) => /^([a-z][a-z0-9+.-]*:|#|\/\/)/i.test(url);
  for (const img of root.querySelectorAll("img[src]")) {
    const src = img.getAttribute("src")!;
    if (!absolute(src)) img.setAttribute("src", `https://huggingface.co/${repo}/resolve/main/${src.replace(/^\.?\//, "")}`);
    img.setAttribute("loading", "lazy");
  }
  for (const a of root.querySelectorAll("a[href]")) {
    const href = a.getAttribute("href")!;
    if (href.startsWith("#")) continue;
    if (!absolute(href)) a.setAttribute("href", `https://huggingface.co/${repo}/blob/main/${href.replace(/^\.?\//, "")}`);
    a.setAttribute("target", "_blank");
    a.setAttribute("rel", "noopener noreferrer");
  }
  return root.innerHTML;
}
