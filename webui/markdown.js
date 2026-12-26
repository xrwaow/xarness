/** Small sanitising markdown renderer: every node is built with textContent, so
 * model output can never become markup. Links only for http(s). */
import { el } from './dom.js';
import { patchEnd, patchView, startsPatch } from './diff.js';
import { appendHighlighted } from './highlight.js';

const SAFE_URL_RE = /^https?:\/\//i;
// ASCII punctuation (what `\` escapes and what flanking calls punctuation),
// plus the Unicode punctuation marks model prose actually uses.
const ASCII_PUNCT_RE = /[!-/:-@[-`{-~]/;
const UNICODE_PUNCT_RE = /[\u2010-\u2027\u2030-\u205e]/;
const isSpace = (ch) => ch === undefined || /\s/.test(ch);
const isPunct = (ch) => ch !== undefined && (ASCII_PUNCT_RE.test(ch) || UNICODE_PUNCT_RE.test(ch));

/** A code span closes only on a run of exactly the same length, so `` ` `` can
 * hold a single backtick. */
function backtickClose(source, from, run) {
  const runs = /`+/g;
  runs.lastIndex = from;
  for (let match; (match = runs.exec(source)); )
    if (match[0].length === run) return match.index;
  return -1;
}

/** `[label](url)` at `start` (the `[`), or null: labels may nest brackets and
 * code spans, URLs may hold balanced parens. */
function matchLink(source, start) {
  let i = start + 1, depth = 0;
  for (; i < source.length; i += 1) {
    const ch = source[i];
    if (ch === '\\') i += 1;
    else if (ch === '`') {
      let run = 1;
      while (source[i + run] === '`') run += 1;
      const close = backtickClose(source, i + run, run);
      i = (close === -1 ? i + run : close + run) - 1;
    } else if (ch === '[') depth += 1;
    else if (ch === ']') { if (!depth) break; depth -= 1; }
  }
  if (source[i] !== ']' || source[i + 1] !== '(') return null;
  const label = source.slice(start + 1, i);
  let j = i + 2, url = '', parens = 0;
  for (; j < source.length; j += 1) {
    const ch = source[j];
    if (/\s/.test(ch)) return null;
    if (ch === '\\' && j + 1 < source.length) { url += source[j + 1]; j += 1; continue; }
    if (ch === '(') parens += 1;
    else if (ch === ')') { if (!parens) break; parens -= 1; }
    url += ch;
  }
  return source[j] === ')' && url ? { label, href: url, end: j + 1 } : null;
}

/** One inline run → text, code spans, links, soft breaks and `*`/`_` runs.
 * Escapes and code spans are consumed first, so their contents never become
 * emphasis or links. With `stars: false` an asterisk stays literal: a thought's
 * reasoning is full of `*this*` that is a marker, not emphasis. */
function tokenize(source, allowLinks, stars = true) {
  const tokens = [];
  let text = '', link = null;
  const flush = () => { if (text) tokens.push({ kind: 'text', text }); text = ''; };
  for (let i = 0; i < source.length; ) {
    const ch = source[i];
    if (ch === '\\') {
      const next = source[i + 1], escape = next !== undefined && ASCII_PUNCT_RE.test(next);
      text += escape ? next : '\\';
      i += escape ? 2 : 1;
    } else if (ch === '`') {
      let run = 1;
      while (source[i + run] === '`') run += 1;
      const close = backtickClose(source, i + run, run);
      if (close === -1) { text += source.slice(i, i + run); i += run; continue; }
      flush();
      let body = source.slice(i + run, close).replace(/\n/g, ' ');
      // CommonMark strips one space from each end when both are there.
      if (body.length > 2 && body[0] === ' ' && body.at(-1) === ' ' && body.trim()) body = body.slice(1, -1);
      tokens.push({ kind: 'code', text: body });
      i = close + run;
    } else if (ch === '\n') {
      flush();
      tokens.push({ kind: 'br' });
      i += 1;
    } else if (ch === '[' && allowLinks && (link = matchLink(source, i))) {
      flush();
      tokens.push({ kind: 'link', label: link.label, href: link.href });
      i = link.end;
    } else if (ch === '_' || (ch === '*' && stars)) {
      let run = 1;
      while (source[i + run] === ch) run += 1;
      const prev = source[i - 1], next = source[i + run];
      const left = !isSpace(next) && (!isPunct(next) || isSpace(prev) || isPunct(prev));
      const right = !isSpace(prev) && (!isPunct(prev) || isSpace(next) || isPunct(next));
      // CommonMark flanking: `_` cannot open or close inside a word, so
      // `inkcomb_mt.cu` and `lm_head` stay literal.
      const canOpen = ch === '*' ? left : left && (!right || isPunct(prev));
      const canClose = ch === '*' ? right : right && (!left || isPunct(next));
      if (canOpen || canClose) {
        flush();
        tokens.push({ kind: 'delim', ch, count: run, canOpen, canClose });
      } else text += ch.repeat(run);
      i += run;
    } else {
      text += ch;
      i += 1;
    }
  }
  flush();
  return tokens;
}

/** Pair `*`/`_` runs nearest-opener-first into em/strong, allowing nesting
 * (`**bold *and italic***`); unmatched markers stay literal text. */
function emphasis(tokens) {
  let list = tokens;
  for (;;) {
    let matched = false;
    for (let ci = 0; ci < list.length; ci += 1) {
      const closer = list[ci];
      if (closer.kind !== 'delim' || !closer.canClose) continue;
      let oi = ci - 1;
      while (oi >= 0 && !(list[oi].kind === 'delim' && list[oi].ch === closer.ch && list[oi].canOpen)) oi -= 1;
      if (oi < 0) continue;
      const opener = list[oi], use = opener.count > 1 && closer.count > 1 ? 2 : 1;
      const next = list.slice(0, oi);
      if (opener.count > use) next.push({ ...opener, count: opener.count - use });
      next.push({ kind: 'element', tag: use === 2 ? 'strong' : 'em', children: emphasis(list.slice(oi + 1, ci)) });
      if (closer.count > use) next.push({ ...closer, count: closer.count - use });
      next.push(...list.slice(ci + 1));
      list = next;
      matched = true;
      break;
    }
    if (!matched) return list;
  }
}

function paint(parent, tokens, stars = true) {
  for (const token of tokens) {
    if (token.kind === 'text') parent.appendChild(document.createTextNode(token.text));
    else if (token.kind === 'code') parent.appendChild(el('code', { text: token.text }));
    else if (token.kind === 'br') parent.appendChild(el('br'));
    else if (token.kind === 'delim') parent.appendChild(document.createTextNode(token.ch.repeat(token.count)));
    else if (token.kind === 'element') paint(parent.appendChild(el(token.tag)), token.children, stars);
    else if (token.kind === 'link') {
      const label = emphasis(tokenize(token.label, false, stars));
      // Never paint a javascript:/data: target: show the label as plain text.
      if (SAFE_URL_RE.test(token.href))
        paint(parent.appendChild(el('a', { href: token.href, target: '_blank', rel: 'noopener noreferrer' })), label, stars);
      else paint(parent, label, stars);
    }
  }
  return parent;
}

export function appendInline(parent, text, stars = true) {
  return paint(parent, emphasis(tokenize(String(text ?? ''), true, stars)), stars);
}

function codeBlock(language, code) {
  if (/^(diff|patch)$/i.test(language || '')) return patchView(code, { className: 'md-code' });
  // Syntax colors come from the palette (highlight.js); a bare fence stays
  // plain, the way the TUI renders it.
  return appendHighlighted(el('pre', { class: 'md-code' }), code, language);
}
const TABLE_DELIM_CELL_RE = /^:?-+:?$/;
const HEADING_RE = /^(#{1,6})[ \t]+(.*)$/;
const HR_RE = /^[ \t]*([-*_])[ \t]*(?:\1[ \t]*){2,}$/;
const LIST_RE = /^([ \t]*)([-*+]|\d+[.)])[ \t]+(.*)$/;
const QUOTE_RE = /^[ \t]*>[ \t]?(.*)$/;
const FENCE_OPEN_RE = /^[ \t]*(`{3,}|~{3,})/;
const LEAD_RE = /^[ \t]*/;

/** A fence opener: its indent, marker char/length and info string. The info
 * string of a backtick fence may not contain a backtick (CommonMark), which
 * is what tells ```` ```js ```` inside a longer fence from a closer. */
function fenceOpen(line) {
  const match = String(line).match(/^([ \t]*)(`{3,}|~{3,})(.*)$/);
  if (!match || (match[2][0] === '`' && match[3].includes('`'))) return null;
  return { indent: indentWidth(match[1]), char: match[2][0], len: match[2].length, info: match[3] };
}

/** Whether `line` closes the fence `open`: same char, at least as long. */
function fenceClose(line, open) {
  const match = String(line).match(/^[ \t]*(`{3,}|~{3,})[ \t]*$/);
  return !!match && match[1][0] === open.char && match[1].length >= open.len;
}
// The block openers a paragraph cannot run through.
const BLOCK_STARTS = [FENCE_OPEN_RE, HEADING_RE, LIST_RE, QUOTE_RE, HR_RE];

function indentWidth(text) {
  let width = 0;
  for (const ch of text) width = ch === '\t' ? width + 4 - (width % 4) : width + 1;
  return width;
}

function splitTableRow(line) {
  const source = String(line), cells = [];
  let cell = '', ticks = 0;
  for (let i = 0; i < source.length; i += 1) {
    const char = source[i];
    if (char === '\\' && source[i + 1] === '|') { cell += '|'; i += 1; }
    else if (char === '`') {
      // A code span is a run of n backticks closed by a run of exactly n.
      let n = 1;
      while (source[i + n] === '`') n += 1;
      if (ticks === 0) ticks = n;
      else if (ticks === n) ticks = 0;
      cell += source.slice(i, i + n);
      i += n - 1;
    }
    else if (char === '|' && !ticks) { cells.push(cell); cell = ''; }
    else cell += char;
  }
  cells.push(cell);
  if (cells.length > 1 && !cells[0].trim()) cells.shift();
  if (cells.length > 1 && !cells[cells.length - 1].trim()) cells.pop();
  return cells.map((text) => text.trim());
}

function tableAt(lines, i) {
  const head = lines[i], delim = lines[i + 1];
  if (!head || delim === undefined || !head.includes('|') || !delim.includes('|')) return null;
  const heads = splitTableRow(head), delims = splitTableRow(delim);
  if (!heads.length || delims.length !== heads.length || !delims.every((c) => TABLE_DELIM_CELL_RE.test(c))) return null;
  const align = delims.map((cell) =>
    cell.startsWith(':') && cell.endsWith(':') ? 'center' : cell.endsWith(':') ? 'right' : 'left');
  const rows = [];
  let end = i + 2;
  while (end < lines.length) {
    const line = lines[end];
    if (!line.trim() || !line.includes('|') || FENCE_OPEN_RE.test(line) || HEADING_RE.test(line)) break;
    const cells = splitTableRow(line).slice(0, heads.length);
    while (cells.length < heads.length) cells.push('');
    rows.push(cells);
    end += 1;
  }
  return { heads, align, rows, end };
}

function tableBlock({ heads, align, rows }, stars) {
  const alignClass = (i) => (align[i] && align[i] !== 'left' ? `align-${align[i]}` : null);
  const cell = (tag, text, i) => appendInline(el(tag, { class: alignClass(i) }), text, stars);
  return el(
    'div',
    { class: 'table-wrap' },
    el(
      'table',
      { class: 'md-table' },
      el('thead', {}, el('tr', {}, ...heads.map((text, i) => cell('th', text, i)))),
      el('tbody', {}, ...rows.map((row) => el('tr', {}, ...row.map((text, i) => cell('td', text, i))))),
    ),
  );
}

/** A list starting at `lines[i]`: items keep their continuation lines and any
 * nested list, so a hard-wrapped bullet stays one bullet. Fences, headings,
 * rules, quotes and tables end the list and reach their own renderer. */
function listAt(lines, i) {
  const first = lines[i]?.match(LIST_RE);
  if (!first) return null;
  const base = indentWidth(first[1]), ordered = /^\d/.test(first[2]), items = [];
  let end = i, current = null;
  while (end < lines.length) {
    const line = lines[end], marker = line.match(LIST_RE);
    if (marker) {
      const indent = indentWidth(marker[1]);
      if (indent > base && current) {
        const nested = listAt(lines, end);
        if (!nested) break;
        current.children.push(nested);
        end = nested.end;
      } else if (indent < base || /^\d/.test(marker[2]) !== ordered) break;
      else {
        current = { lines: [marker[3]], children: [] };
        items.push(current);
        end += 1;
      }
      continue;
    }
    if (!line.trim()) {
      // A blank line keeps the list alive only when another item (or an
      // indented continuation) follows; otherwise the list ends here.
      let next = end + 1;
      while (next < lines.length && !lines[next].trim()) next += 1;
      if (next >= lines.length) break;
      const nextMarker = lines[next].match(LIST_RE);
      if (nextMarker) {
        if (indentWidth(nextMarker[1]) < base) break;
        end = next;
        continue;
      }
      if (!current || indentWidth(lines[next].match(LEAD_RE)[0]) <= base) break;
      end = next;
      continue;
    }
    if (FENCE_OPEN_RE.test(line) || HEADING_RE.test(line) || HR_RE.test(line)) break;
    if (indentWidth(line.match(LEAD_RE)[0]) <= base && (QUOTE_RE.test(line) || tableAt(lines, end))) break;
    if (!current) break;
    current.lines.push(line.replace(LEAD_RE, ''));
    end += 1;
  }
  return items.length ? { type: 'list', ordered, items, end } : null;
}

function listBlock(block, stars) {
  const list = el(block.ordered ? 'ol' : 'ul');
  for (const item of block.items) {
    const node = appendInline(list.appendChild(el('li')), item.lines.join('\n'), stars);
    for (const child of item.children) node.appendChild(listBlock(child, stars));
  }
  return list;
}

/** The top-level block that starts at line `i`: its kind, the line after its
 * end, and whatever the renderer needs to paint it. One scanner for both the
 * renderer and the streaming split, so a block that settles is always one the
 * renderer can draw whole. */
function blockAt(lines, i) {
  const line = lines[i];
  if (!line.trim()) return { type: 'blank', end: i + 1 };
  const fence = fenceOpen(line);
  if (fence) {
    let end = i + 1;
    while (end < lines.length && !fenceClose(lines[end], fence)) end += 1;
    const closed = end < lines.length;
    // Up to the opener's own indent is stripped from the body, so an
    // indented fence does not keep its worktree indentation in the code.
    const trim = new RegExp(`^[ \\t]{0,${fence.indent}}`);
    const body = lines.slice(i + 1, end).map((bodyLine) => bodyLine.replace(trim, ''));
    return { type: 'fence', language: fence.info.trim(), closed, body, end: closed ? end + 1 : lines.length };
  }
  if (startsPatch(lines, i)) {
    const end = patchEnd(lines, i);
    if (end > i) return { type: 'patch', end };
  }
  const table = tableAt(lines, i);
  if (table) return { type: 'table', table, end: table.end };
  const heading = line.match(HEADING_RE);
  if (heading) return { type: 'heading', level: heading[1].length, text: heading[2], end: i + 1 };
  if (HR_RE.test(line)) return { type: 'hr', end: i + 1 };
  if (QUOTE_RE.test(line)) {
    const body = [];
    let end = i;
    while (end < lines.length && QUOTE_RE.test(lines[end])) body.push(lines[end++].match(QUOTE_RE)[1]);
    return { type: 'quote', body, end };
  }
  const list = listAt(lines, i);
  if (list) return list;
  const body = [];
  let end = i;
  while (
    end < lines.length &&
    lines[end].trim() &&
    !BLOCK_STARTS.some((re) => re.test(lines[end])) &&
    !tableAt(lines, end)
  ) {
    body.push(lines[end]);
    end += 1;
  }
  return { type: 'paragraph', body, end };
}

/** Split completed top-level markdown blocks from the streaming tail, the way
 * the TUI's transcript does: a paragraph settles once the blank line after it
 * arrives, a heading or rule as soon as its own line ends, a fence when it
 * closes. Only whole lines are inspected, so a half-written line — and an open
 * fence, which would swallow the rest of the answer — stays in the tail. */
export function splitSettled(text) {
  const source = String(text ?? '');
  if (!source.includes('\n')) return ['', source];
  const lines = source.split('\n');
  // The last piece is the line still being written: never part of a block.
  const trailing = lines.pop();
  if (!lines.length) return ['', source];
  let last = null;
  for (let i = 0; i < lines.length; ) {
    last = { start: i, ...blockAt(lines, i) };
    i = Math.max(last.end, i + 1);
  }
  let settle;
  if (last.type === 'fence') settle = last.closed ? last.end : last.start;
  else if (last.type === 'heading' || last.type === 'hr') settle = last.end;
  else if (!lines[lines.length - 1].trim()) settle = lines.length;
  else settle = last.start;
  if (settle <= 0) return ['', source];
  const settled = lines.slice(0, settle).join('\n'), rest = lines.slice(settle).join('\n');
  return [`${settled}\n`, rest ? `${rest}\n${trailing}` : trailing];
}

// One node builder per block kind: the scanner's `type` selects it.
const BLOCK_NODES = {
  fence: (block) => codeBlock(block.language, block.body.join('\n')),
  patch: (block, lines, start) =>
    patchView(lines.slice(start, block.end).join('\n'), { className: 'prose-diff' }),
  table: (block, _lines, _start, stars) => tableBlock(block.table, stars),
  heading: (block, _lines, _start, stars) => appendInline(el(`h${Math.min(block.level, 6)}`), block.text, stars),
  hr: () => el('hr'),
  quote: (block, _lines, _start, stars) => appendInline(el('blockquote'), block.body.join('\n'), stars),
  list: (block, _lines, _start, stars) => listBlock(block, stars),
  paragraph: (block, _lines, _start, stars) => appendInline(el('p'), block.body.join('\n'), stars),
};

/** Render `text` into `root`. `stars: false` keeps `*` literal (see tokenize),
 * for the chain of thought: everything else still reads as markdown. */
export function appendMarkdown(root, text, { stars = true } = {}) {
  const lines = String(text ?? '').replace(/\r\n/g, '\n').split('\n');
  for (let i = 0; i < lines.length; ) {
    const start = i, block = blockAt(lines, i);
    i = Math.max(block.end, i + 1);
    const node = BLOCK_NODES[block.type];
    if (node) root.appendChild(node(block, lines, start, stars));
  }
  return root;
}
