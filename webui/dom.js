/** DOM helpers: nodes only, never markup. */

export function el(tag, props = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else if (k === 'dataset') Object.assign(n.dataset, v);
    else if (k === 'on') for (const [e, f] of Object.entries(v)) n.addEventListener(e, f);
    else if (k in n) n[k] = v;
    else n.setAttribute(k, v);
  }
  return append(n, kids);
}

/** An SVG element with string attributes (the namespace `el` cannot make). */
export function svgEl(tag, attrs = {}, ...kids) {
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return append(n, kids);
}

export function append(parent, kids) {
  for (const c of kids.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    parent.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
  }
  return parent;
}

export function replace(parent, ...kids) {
  parent.replaceChildren();
  return append(parent, kids);
}

export function byId(id) {
  const n = document.getElementById(id);
  if (!n) throw new Error(`missing element #${id}`);
  return n;
}
const TOAST_MS = 3000;
const TOAST_LIMIT = 4;
const TOAST_EXIT_MS = 140;
const TOAST_GLYPHS = { info: '·', warn: '!', error: '✗', success: '✓' };

/** A popup notification over the log: transient feedback (a notice, a command
 * error, a hint) that belongs to the reader's eye for a moment, never to the
 * transcript. Cards stack under the pinned header, each lasting `ms` (3s by
 * default); an identical card still on screen is reused and its time reset
 * rather than repeated. Returns a function that dismisses the card at once. */
export function toast(message, options = {}) {
  const { level = 'info', detail = '', ms = TOAST_MS } =
    typeof options === 'number' ? { ms: options } : options;
  if (!message && !detail) return () => {};
  const host = byId('toasts');
  const text = String(message ?? '');
  const note = String(detail ?? '');
  const visible = [...host.querySelectorAll('.toast:not(.leaving)')];
  const same = visible.find((n) => n._text === text && n._note === note && n.dataset.level === level);
  if (same) {
    clearTimeout(same._timer);
    same._timer = setTimeout(() => dismissToast(same), ms);
    return () => dismissToast(same);
  }
  for (const stale of visible.slice(0, Math.max(0, visible.length - (TOAST_LIMIT - 1)))) dismissToast(stale);
  const node = el(
    'div',
    { class: 'toast', dataset: { level } },
    el('span', { class: 'toast-glyph', 'aria-hidden': 'true', text: TOAST_GLYPHS[level] || TOAST_GLYPHS.info }),
    el(
      'span',
      { class: 'toast-body' },
      text ? el('span', { class: 'toast-text', text }) : null,
      note ? el('span', { class: 'toast-detail', text: note }) : null,
    ),
  );
  node._text = text;
  node._note = note;
  node._timer = setTimeout(() => dismissToast(node), ms);
  host.appendChild(node);
  return () => dismissToast(node);
}

function dismissToast(node) {
  if (!node || node.classList.contains('leaving')) return;
  clearTimeout(node._timer);
  node.classList.add('leaving');
  node._timer = setTimeout(() => node.remove(), TOAST_EXIT_MS);
}

/** Clipboard write, with a textarea fallback for an insecure origin (a LAN
 * address over http) where navigator.clipboard is unavailable. */
export async function copyText(text) {
  try {
    if (navigator.clipboard?.writeText) return await navigator.clipboard.writeText(text), true;
  } catch {}
  try {
    const area = el('textarea', { value: text, readOnly: true });
    area.style.cssText = 'position:fixed;top:-1000px;opacity:0';
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand('copy');
    area.remove();
    return ok;
  } catch {
    return false;
  }
}
