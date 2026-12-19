// A small, safe renderer for the Analyst's markdown (agents/verify.py render_markdown):
// paragraphs, "**Section**" lines, "- " bullet lists, **bold**, `code`, and trailing citation brackets
// "[kpi:…, tool:…]". It builds React elements, never raw HTML.
import { Fragment } from "react";

const CITATION = /\[((?:kpi|tool):[0-9a-f]{6,}(?:\s*,\s*(?:kpi|tool):[0-9a-f]{6,})*)\]/g;

function inline(text, keyBase, classes) {
  const out = [];
  let rest = text;
  let i = 0;
  // Split citations first, then bold/code inside each plain part.
  const parts = [];
  let last = 0;
  for (const m of text.matchAll(CITATION)) {
    if (m.index > last) parts.push({ t: "text", v: text.slice(last, m.index) });
    parts.push({ t: "cite", v: m[1] });
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push({ t: "text", v: text.slice(last) });
  rest = parts;
  for (const part of rest) {
    if (part.t === "cite") {
      const ids = part.v.split(/\s*,\s*/);
      out.push(
        <span key={`${keyBase}-c${i++}`} className={classes.cite} title={ids.join("\n")}>
          {ids.length} source{ids.length === 1 ? "" : "s"}
        </span>,
      );
      continue;
    }
    const tokens = part.v.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
    for (const tok of tokens) {
      if (!tok) continue;
      if (tok.startsWith("**") && tok.endsWith("**")) out.push(<strong key={`${keyBase}-b${i++}`}>{tok.slice(2, -2)}</strong>);
      else if (tok.startsWith("`") && tok.endsWith("`")) out.push(<code key={`${keyBase}-k${i++}`} className={classes.code}>{tok.slice(1, -1)}</code>);
      else out.push(<Fragment key={`${keyBase}-t${i++}`}>{tok}</Fragment>);
    }
  }
  return out;
}

export default function Markdown({ text, classes = {} }) {
  const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
  const blocks = [];
  let list = null;
  let para = [];
  const flushPara = () => {
    if (para.length) blocks.push({ type: "p", text: para.join(" ") });
    para = [];
  };
  const flushList = () => {
    if (list) blocks.push(list);
    list = null;
  };
  for (const raw of lines) {
    const line = raw.trimEnd();
    if (!line.trim()) {
      flushPara();
      flushList();
      continue;
    }
    const bullet = line.match(/^\s*[-*]\s+(.*)$/);
    const ordered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    const heading = line.match(/^\s*#{1,6}\s+(.*)$/) || line.match(/^\s*\*\*([^*]+)\*\*\s*:?\s*$/);
    if (bullet || ordered) {
      flushPara();
      const type = bullet ? "ul" : "ol";
      if (!list || list.type !== type) {
        flushList();
        list = { type, items: [] };
      }
      list.items.push((bullet || ordered)[1]);
    } else if (heading) {
      flushPara();
      flushList();
      blocks.push({ type: "h", text: heading[1] });
    } else {
      flushList();
      para.push(line.trim());
    }
  }
  flushPara();
  flushList();

  return (
    <div className={classes.root}>
      {blocks.map((b, i) => {
        if (b.type === "h") return <h4 key={i} className={classes.heading}>{inline(b.text, i, classes)}</h4>;
        if (b.type === "p") return <p key={i} className={classes.paragraph}>{inline(b.text, i, classes)}</p>;
        const Tag = b.type;
        return (
          <Tag key={i} className={classes.list}>
            {b.items.map((item, j) => (
              <li key={j}>{inline(item, `${i}-${j}`, classes)}</li>
            ))}
          </Tag>
        );
      })}
    </div>
  );
}
