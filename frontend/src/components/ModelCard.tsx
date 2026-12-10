// A model's card -- its README, rendered here, since the hub's pages refuse to be framed --
// with a link out. The README is someone else's markdown, so what it renders to is sanitized
// before it is shown, and its relative links and images are pointed at the hub.
import DOMPurify from "dompurify";
import { marked } from "marked";
import { useEffect, useState } from "react";
import { api, type CardMeta } from "../api/client";

/** The card's tags as the hub shows them: what it does and what loads it, its own tags,
 * then what it was trained on, its languages and license, each said for what it is. */
export function cardTags(meta: CardMeta): string[] {
  return [
    ...(meta.pipeline_tag ?? []), ...(meta.library_name ?? []), ...(meta.tags ?? []),
    ...(meta.datasets ?? []).map((d) => `dataset: ${d}`),
    ...(meta.language ?? []).map((l) => `language: ${l}`),
    ...(meta.license ?? []).map((l) => `license: ${l}`),
  ].filter((t, i, all) => all.indexOf(t) === i);
}

export function ModelCard({ repo }: { repo: string }) {
  const [html, setHtml] = useState<string | null>(null);
  const [tags, setTags] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setHtml(null);
    setTags([]);
    setError(null);
    api.readme(repo).then((r) => {
      setHtml(render(r.text, repo));
      setTags(cardTags(r.meta ?? {}));
    }).catch((e) => setError(e.message));
  }, [repo]);
  const hub = `https://huggingface.co/${repo}`;
  return (
    <div className="modelcard">
      <p className="quiet">
        Its model card, from the hub · <a href={hub} target="_blank" rel="noopener noreferrer">open on Hugging Face</a>
      </p>
      {error && <p className="warn">The card could not be read: {error}</p>}
      {!error && html === null && <p className="quiet">Reading the card…</p>}
      {tags.length > 0 && <p className="badges cardtags">{tags.map((t) => <i key={t}>{t}</i>)}</p>}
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
  // GitHub's alerts, which cards use: a quote whose first line is `[!NOTE]` and the like.
  for (const quote of root.querySelectorAll("blockquote")) {
    const first = quote.querySelector("p");
    const text = first?.firstChild;
    const m = text?.nodeType === 3 ? /^\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*/i.exec(text.textContent ?? "") : null;
    if (!m || !first || !text) continue;
    text.textContent = (text.textContent ?? "").slice(m[0].length);
    if (!first.textContent?.trim()) first.remove();
    const kind = m[1].toLowerCase();
    quote.classList.add("alert", `alert-${kind}`);
    const title = doc.createElement("p");
    title.className = "alert-title";
    title.textContent = kind[0].toUpperCase() + kind.slice(1);
    quote.prepend(title);
  }
  return root.innerHTML;
}
