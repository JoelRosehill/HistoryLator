/* HistoryLator, in the browser.
 *
 * No framework. The whole interface is this file, and it is written for a
 * laptop that is ten years old: plain DOM, no virtual DOM diffing, images
 * loaded only when they scroll into view, and long lists appended in chunks.
 *
 * The rule this file exists to honour: nothing typed is ever lost. Every
 * keystroke lands in localStorage immediately and on the server shortly
 * after, and an unsent change is flushed when the tab is hidden or closed.
 */
'use strict';

// --- tiny helpers ---------------------------------------------------------

const $ = (sel, root = document) => root.querySelector(sel);
const REDUCED = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const anim = (typeof anime === 'function' && !REDUCED)
  ? anime
  : () => ({ finished: Promise.resolve() });   // works fine with no animation

function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else if (key === 'html') node.innerHTML = value;
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, '');
    else if (value !== false && value != null) node.setAttribute(key, value);
  }
  for (const child of [].concat(children)) {
    if (child) node.appendChild(typeof child === 'string'
      ? document.createTextNode(child) : child);
  }
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json' }, ...options,
  });
  const text = await response.text();
  const data = text ? JSON.parse(text) : {};
  if (!response.ok) throw new Error(data.error || `request failed (${response.status})`);
  return data;
}

let toastTimer;
function toast(message, bad = false) {
  const node = $('#toast');
  node.textContent = message;
  node.classList.toggle('err', bad);
  node.hidden = false;
  anim({ targets: node, opacity: [0, 1], translateY: [8, 0], duration: 180, easing: 'easeOutQuad' });
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, bad ? 6000 : 2600);
}

function pageLabel(name) {
  const digits = name.match(/(\d+)/);
  return digits ? `Page ${parseInt(digits[1], 10)}` : name;
}

function grow(textarea) {
  textarea.style.height = 'auto';
  textarea.style.height = `${textarea.scrollHeight + 2}px`;
}

// --- saving ---------------------------------------------------------------
//
// Three layers, because each one fails differently. localStorage survives the
// tab closing but not the machine. The server survives everything but is the
// slowest and can be unreachable. sendBeacon covers the gap between the last
// keystroke and the tab going away.

const Saver = {
  slug: null, page: null, pending: null, timer: null, inflight: false,

  key() { return `hl:draft:${this.slug}:${this.page}`; },

  open(slug, page) {
    this.flushNow();
    this.slug = slug; this.page = page; this.pending = null;
  },

  /** Called on every keystroke. Cheap, synchronous, never awaits. */
  change(patch) {
    this.pending = merge(this.pending || { de: { lines: [] }, lv: { segments: [] } }, patch);
    try {
      localStorage.setItem(this.key(), JSON.stringify(
        { at: Date.now(), data: this.pending }));
    } catch (_) { /* private mode, or full: the server copy still runs */ }
    status('saving', 'Saving…');
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.flush(), 600);
  },

  async flush() {
    if (!this.pending || this.inflight || !this.slug) return;
    const body = this.pending;
    this.pending = null;
    this.inflight = true;
    try {
      const result = await api(
        `/api/projects/${this.slug}/pages/${this.page}/edits`,
        { method: 'PUT', body: JSON.stringify(body) });
      try { localStorage.removeItem(this.key()); } catch (_) {}
      status('saved', 'Saved');
      if (result.status) State.onStatus(result.status);
    } catch (err) {
      // Put it back and keep the local copy. Nothing is lost; it retries on
      // the next keystroke, and the draft is still in localStorage if the
      // whole browser goes away before then.
      this.pending = merge(body, this.pending || {});
      status('offline', 'Kept on this computer');
    } finally {
      this.inflight = false;
      if (this.pending) { clearTimeout(this.timer); this.timer = setTimeout(() => this.flush(), 1500); }
    }
  },

  /** Last chance, on the way out. Must be synchronous. */
  flushNow() {
    if (!this.pending || !this.slug) return;
    const url = `/api/projects/${this.slug}/pages/${this.page}/edits`;
    const blob = new Blob([JSON.stringify(this.pending)], { type: 'application/json' });
    if (navigator.sendBeacon && navigator.sendBeacon(url, blob)) {
      this.pending = null;
      try { localStorage.removeItem(this.key()); } catch (_) {}
    }
  },

  /** A draft this browser kept because it never reached the server. */
  recover(page, serverUpdated) {
    let stored;
    try { stored = JSON.parse(localStorage.getItem(`hl:draft:${this.slug}:${page}`) || 'null'); }
    catch (_) { return null; }
    if (!stored || !stored.data) return null;
    if (serverUpdated && stored.at < serverUpdated * 1000) {
      try { localStorage.removeItem(`hl:draft:${this.slug}:${page}`); } catch (_) {}
      return null;   // the server already has something newer
    }
    return stored.data;
  },
};

function merge(base, patch) {
  const out = { de: { lines: [...(base.de?.lines || [])] },
                lv: { segments: [...(base.lv?.segments || [])] } };
  for (const line of patch.de?.lines || []) {
    const at = out.de.lines.findIndex((x) => x.index === line.index);
    if (at >= 0) out.de.lines[at] = { ...out.de.lines[at], ...line };
    else out.de.lines.push(line);
  }
  for (const seg of patch.lv?.segments || []) {
    const at = out.lv.segments.findIndex((x) => x.anchor === seg.anchor);
    if (at >= 0) out.lv.segments[at] = { ...out.lv.segments[at], ...seg };
    else out.lv.segments.push(seg);
  }
  return out;
}

function status(kind, text) {
  const node = $('#save');
  node.className = `save ${kind}`;
  node.textContent = text;
  if (kind === 'saved') anim({ targets: node, opacity: [0.4, 1], duration: 220 });
}

addEventListener('visibilitychange', () => { if (document.hidden) Saver.flushNow(); });
addEventListener('pagehide', () => Saver.flushNow());
addEventListener('beforeunload', () => Saver.flushNow());

// --- progress strip -------------------------------------------------------

function showProgress(progress) {
  const strip = $('#progress-strip');
  if (!progress || !progress.pages) { strip.hidden = true; return; }
  strip.hidden = false;
  const done = progress.translated || 0;
  const pct = Math.round((done / progress.pages) * 100);
  anim({ targets: '#progress-fill', width: `${pct}%`, duration: 420, easing: 'easeOutQuad' });
  $('#progress-text').textContent =
    `${progress.pages} page${progress.pages === 1 ? '' : 's'} · `
    + `${progress.scanned} scanned · ${progress.de_checked} German checked · `
    + `${done} translated`;
}

// --- state and routing ----------------------------------------------------

/** Set by whichever page is open; the key handler is registered once. */
let turnPage = null;
addEventListener('keydown', (e) => {
  if (!e.altKey || !turnPage) return;
  if (e.key === 'ArrowLeft') { e.preventDefault(); turnPage(-1); }
  if (e.key === 'ArrowRight') { e.preventDefault(); turnPage(1); }
});

const State = {
  slug: null, title: null, page: null, data: null, pages: [],
  onStatus(status) {
    const row = this.pages.find((p) => p.page === status.page);
    if (row) Object.assign(row, status);
  },
};

/** The book's own name, cached, so a breadcrumb never shows a folder name. */
async function bookTitle(slug) {
  if (State.title && State.slug === slug) return State.title;
  try {
    const book = await api(`/api/projects/${slug}`);
    State.title = book.title;
    return book.title;
  } catch (_) { return slug; }
}

function crumbs(items) {
  const nav = $('#crumbs');
  nav.textContent = '';
  items.forEach((item, i) => {
    if (i) nav.appendChild(el('span', { class: 'sep', text: '›' }));
    nav.appendChild(item.href
      ? el('a', { href: item.href, text: item.text })
      : el('strong', { text: item.text }));
  });
}

function route() {
  Saver.flushNow();
  turnPage = null;
  stopWall();
  const parts = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean);
  const main = $('#main');
  main.textContent = '';
  if (parts[0] === 'b' && parts[1] && parts[2] === 'p' && parts[3]) {
    viewEditor(parts[1], parts[3]);
  } else if (parts[0] === 'b' && parts[1] && parts[2] === 'queue') {
    viewQueue(parts[1]);
  } else if (parts[0] === 'b' && parts[1]) {
    viewPages(parts[1]);
  } else {
    viewBooks();
  }
}

addEventListener('hashchange', route);

// --- screen 1: the books --------------------------------------------------

async function viewBooks() {
  crumbs([{ text: 'Your books' }]);
  showProgress(null);
  status('', '');
  const main = $('#main');
  main.appendChild(el('h1', { text: 'Your books' }));
  main.appendChild(el('p', {
    class: 'lede',
    text: 'Each book is one handwritten volume. Start one, add photographs of '
        + 'its pages, and work through them page by page.',
  }));

  const list = el('div', { class: 'books' });
  main.appendChild(list);
  main.appendChild(newBookCard());

  let data;
  try { data = await api('/api/projects'); }
  catch (err) { return void main.appendChild(el('p', { class: 'err', text: err.message })); }

  if (!data.projects.length) {
    list.appendChild(el('p', { class: 'empty', text: 'No books yet. Start one below.' }));
    return;
  }
  for (const book of data.projects) {
    list.appendChild(el('button', {
      class: 'card book',
      onclick: () => { location.hash = `#/b/${book.slug}`; },
    }, [
      el('h3', { text: book.title }),
      el('p', {
        class: 'muted',
        text: book.pages
          ? `${book.pages} page${book.pages === 1 ? '' : 's'} · ${book.translated} finished`
          : 'No pages yet',
      }),
    ]));
  }
  const stagger = (typeof anime === 'function' && anime.stagger) ? anime.stagger(30) : 0;
  anim({ targets: '.book', opacity: [0, 1], translateY: [6, 0], delay: stagger, duration: 260 });
}

function newBookCard() {
  const name = el('input', { type: 'text', id: 'new-title', placeholder: 'For example: Grandfather’s diary' });
  const create = el('button', { class: 'primary', text: 'Start this book' });
  const card = el('div', { class: 'card' }, [
    el('h2', { text: 'Start a new book' }),
    el('label', { for: 'new-title', text: 'What is this book called?' }),
    name,
    el('p', { class: 'muted', text: 'You can change how it is set up later.' }),
    create,
  ]);
  const submit = async () => {
    const title = name.value.trim();
    if (!title) { name.focus(); return toast('Give the book a name first', true); }
    create.disabled = true;
    try {
      const book = await api('/api/projects', { method: 'POST', body: JSON.stringify({ title }) });
      location.hash = `#/b/${book.slug}`;
    } catch (err) { toast(err.message, true); create.disabled = false; }
  };
  create.addEventListener('click', submit);
  name.addEventListener('keydown', (e) => { if (e.key === 'Enter') submit(); });
  return card;
}

// --- screen 2: the pages of one book -------------------------------------

async function viewPages(slug) {
  State.slug = slug;
  crumbs([{ text: 'Your books', href: '#/' }, { text: State.title || slug }]);
  bookTitle(slug).then((title) =>
    crumbs([{ text: 'Your books', href: '#/' }, { text: title }]));
  const main = $('#main');
  main.appendChild(el('h1', { text: 'Pages' }));

  const actions = el('div', { class: 'card row spread' });
  main.appendChild(actions);
  const grid = el('div', { class: 'pages' });
  main.appendChild(grid);

  const file = el('input', { type: 'file', multiple: true, accept: 'image/*', style: 'display:none' });
  const addBtn = el('button', { class: 'primary', text: 'Add photographs', onclick: () => file.click() });
  const scanBtn = el('button', { text: 'Scan every page' });
  const jobBox = el('div', { class: 'card', hidden: true });
  const liveBtn = el('button', { text: 'Watch it work',
    onclick: () => { location.hash = `#/b/${slug}/queue`; } });
  actions.appendChild(el('div', { class: 'row' }, [addBtn, file, scanBtn, liveBtn]));
  actions.appendChild(el('p', { class: 'muted', text: 'Scanning reads the handwriting. You can close this window while it runs.' }));
  main.insertBefore(jobBox, grid);

  file.addEventListener('change', () => upload(slug, [...file.files], grid));
  scanBtn.addEventListener('click', async () => {
    scanBtn.disabled = true;
    try { await api(`/api/projects/${slug}/scan`, { method: 'POST', body: '{}' }); pollJob(slug, jobBox, grid); }
    catch (err) { toast(err.message, true); scanBtn.disabled = false; }
  });

  await refreshPages(slug, grid);
  pollJob(slug, jobBox, grid);
}

async function refreshPages(slug, grid) {
  let data;
  try { data = await api(`/api/projects/${slug}/pages`); }
  catch (err) { grid.appendChild(el('p', { class: 'err', text: err.message })); return; }

  State.pages = data.pages;
  showProgress(data.progress);
  grid.textContent = '';
  if (!data.pages.length) {
    grid.appendChild(el('p', { class: 'empty', text: 'No pages yet. Add photographs to begin.' }));
    return;
  }
  // Appended in chunks so a 250-page book does not build 250 cards before the
  // first one is visible.
  let shown = 0;
  const step = () => {
    const slice = data.pages.slice(shown, shown + 60);
    for (const page of slice) grid.appendChild(pageCard(slug, page));
    shown += slice.length;
    if (shown < data.pages.length) requestAnimationFrame(step);
  };
  step();
}

const STATE_WORDS = {
  missing: 'no photo', new: 'not scanned', scanned: 'ready to check',
  checking: 'German to check', translating: 'to translate', done: 'finished',
};

function pageCard(slug, page) {
  return el('button', {
    class: 'card page-card',
    onclick: () => { location.hash = `#/b/${slug}/p/${page.page}`; },
  }, [
    el('img', { src: `/img/${slug}/${page.page}/thumb.jpg`, loading: 'lazy',
                decoding: 'async', alt: '' }),
    el('span', { class: 'name', text: pageLabel(page.page) }),
    el('span', { class: `chip ${page.state}`, text: STATE_WORDS[page.state] || page.state }),
  ]);
}

/** Filenames become page names, so they are cleaned up here rather than refused. */
function pageNameFor(filename) {
  const stem = filename.replace(/\.[^.]+$/, '');
  const cleaned = stem.replace(/[^A-Za-z0-9_-]+/g, '_').replace(/^_+|_+$/g, '');
  if (/^\d+$/.test(cleaned)) return `p${cleaned.padStart(4, '0')}`;
  return cleaned.slice(0, 64) || 'page';
}

async function upload(slug, files, grid) {
  if (!files.length) return;
  let done = 0;
  toast(`Uploading ${files.length} photograph${files.length === 1 ? '' : 's'}…`);
  for (const file of files) {
    const name = pageNameFor(file.name) + (file.name.match(/\.[^.]+$/)?.[0] || '.jpg').toLowerCase();
    try {
      await fetch(`/api/projects/${slug}/upload`, {
        method: 'POST',
        headers: { 'X-Filename': name, 'Content-Type': 'application/octet-stream' },
        body: file,
      }).then((r) => { if (!r.ok) throw new Error(`${file.name} was refused`); });
      done += 1;
    } catch (err) { toast(err.message, true); }
  }
  toast(`${done} photograph${done === 1 ? '' : 's'} added`);
  refreshPages(slug, grid);
}

let jobTimer;
async function pollJob(slug, box, grid) {
  clearTimeout(jobTimer);
  let job;
  try { job = await api(`/api/projects/${slug}/job`); }
  catch (_) { return; }

  if (job.state !== 'running') {
    box.hidden = true;
    if (job.state === 'done' || job.state === 'cancelled') refreshPages(slug, grid);
    return;
  }

  box.hidden = false;
  box.textContent = '';
  const pct = job.total ? Math.round((job.done / job.total) * 100) : 0;
  box.appendChild(el('div', { class: 'row spread' }, [
    el('strong', { text: `Scanning: ${job.done} of ${job.total} pages` }),
    el('button', {
      class: 'small danger', text: 'Stop',
      onclick: async () => {
        await api(`/api/projects/${slug}/job/cancel`, { method: 'POST', body: '{}' });
        toast('Stopping after this page');
      },
    }),
  ]));
  box.appendChild(el('div', { class: 'progress-track' },
    [el('div', { class: 'progress-fill', style: `width:${pct}%` })]));
  box.appendChild(el('p', {
    class: 'muted',
    text: `${job.page ? pageLabel(job.page) + ' · ' : ''}${job.step || ''}`
        + (job.remaining ? ` · about ${Math.ceil(job.remaining / 60)} min left` : ''),
  }));
  if (job.errors.length) {
    box.appendChild(el('div', { class: 'log' },
      job.errors.map((e) => el('div', { class: 'err', text: e }))));
  }
  showProgress(job.progress);
  jobTimer = setTimeout(() => pollJob(slug, box, grid), 1800);
}

// --- screen 3: one page ---------------------------------------------------

async function viewEditor(slug, page) {
  State.slug = slug; State.page = page;
  Saver.open(slug, page);
  const trail = (title) => crumbs([
    { text: 'Your books', href: '#/' },
    { text: title, href: `#/b/${slug}` },
    { text: pageLabel(page) }]);
  trail(State.title || slug);
  bookTitle(slug).then(trail);

  const main = $('#main');
  main.appendChild(el('p', { class: 'muted', text: 'Loading…' }));

  if (State.slug !== slug) State.title = null;
  if (!State.pages.length || State.slug !== slug) {
    try { State.pages = (await api(`/api/projects/${slug}/pages`)).pages; }
    catch (_) { State.pages = []; }
  }

  let data;
  try { data = await api(`/api/projects/${slug}/pages/${page}`); }
  catch (err) { main.textContent = ''; return void main.appendChild(el('p', { class: 'err', text: err.message })); }

  const draft = Saver.recover(page, data.updated);
  if (draft) {
    applyDraft(data, draft);
    Saver.change(draft);
    toast('Carried on from where you left off');
  }

  State.data = data;
  main.textContent = '';
  main.appendChild(pageHeader(slug, page));

  const body = el('div');
  const tabs = el('div', { class: 'tabs', role: 'tablist' });
  const wanted = new URLSearchParams(location.hash.split('?')[1] || '').get('tab') || 'de';
  for (const [id, label] of [['de', 'Check the German'], ['compare', 'German and Latvian side by side']]) {
    const tab = el('button', { role: 'tab', 'aria-selected': String(id === wanted), text: label });
    tab.addEventListener('click', () => {
      for (const other of tabs.children) other.setAttribute('aria-selected', String(other === tab));
      body.textContent = '';
      body.appendChild(id === 'de' ? germanEditor(slug, page, data) : compareView(slug, page, data));
      history.replaceState(null, '', `#/b/${slug}/p/${page}?tab=${id}`);
    });
    tabs.appendChild(tab);
  }
  main.appendChild(tabs);
  main.appendChild(body);
  body.appendChild(wanted === 'de' ? germanEditor(slug, page, data) : compareView(slug, page, data));
  showProgress(null);
  status('saved', 'Saved');
}

function applyDraft(data, draft) {
  for (const line of draft.de?.lines || []) {
    const target = data.de.lines.find((x) => x.index === line.index);
    if (target) Object.assign(target, line);
  }
  for (const seg of draft.lv?.segments || []) {
    const target = data.lv.segments.find((x) => x.anchor === seg.anchor);
    if (target) Object.assign(target, seg);
  }
}

function pageHeader(slug, page) {
  const names = State.pages.map((p) => p.page);
  const at = names.indexOf(page);
  const go = (delta) => {
    const next = names[at + delta];
    if (next) location.hash = `#/b/${slug}/p/${next}`;
    else toast(delta < 0 ? 'This is the first page' : 'This is the last page');
  };
  turnPage = go;

  return el('div', { class: 'row spread' }, [
    el('h1', { text: pageLabel(page) }),
    el('div', { class: 'row' }, [
      el('button', { text: '← Previous page', onclick: () => go(-1) }),
      el('button', { text: 'Next page →', onclick: () => go(1) }),
    ]),
  ]);
}

// --- the German editor ----------------------------------------------------
//
// One line of handwriting, its picture directly above the box you type in.
// That layout is the whole trick: the eye never has to travel between a page
// image somewhere else on the screen and the text being corrected.
//
// The box is an ordinary textarea, on purpose. Undo, redo, select, spellcheck,
// accented keyboards and phone keyboards all work because the browser is doing
// them, not us. Custom word-by-word editors look cleverer and break every one
// of those.

function germanEditor(slug, page, data) {
  const wrap = el('div');
  if (!data.de.lines.length) {
    wrap.appendChild(el('p', { class: 'empty', text: 'This page has not been scanned yet.' }));
    return wrap;
  }

  wrap.appendChild(el('p', {
    class: 'lede',
    text: 'Compare each line with the picture above it. Orange words are where '
        + 'the readers disagreed: click one to use it. Press Ctrl and Enter '
        + 'when a line is right.',
  }));

  const boxes = [];
  for (const line of data.de.lines) {
    const card = el('div', { class: `line${line.done ? ' done' : ''}${line.hints.length ? ' uncertain' : ''}` });

    const box = el('textarea', { rows: 1, spellcheck: 'false', lang: 'de' });
    box.value = line.text || '';
    boxes.push(box);

    const mark = el('button', {
      class: 'small', text: line.done ? 'Correct ✓' : 'Mark correct',
      onclick: () => setDone(!line.done),
    });
    const setDone = (value) => {
      line.done = value;
      card.classList.toggle('done', value);
      mark.textContent = value ? 'Correct ✓' : 'Mark correct';
      Saver.change({ de: { lines: [{ index: line.index, text: box.value, done: value }] } });
    };

    const crop = el('img', {
      class: 'crop', loading: 'lazy', decoding: 'async', alt: `Line ${line.index + 1} of the manuscript`,
      src: `/img/${slug}/${page}/line/${line.index}.png`,
    });
    crop.addEventListener('error', () => crop.remove());

    card.appendChild(el('div', { class: 'line-top' }, [
      el('span', { class: 'line-no', text: `Line ${line.index + 1}` }),
      mark,
    ]));
    card.appendChild(crop);
    card.appendChild(box);
    if (line.hints.length) card.appendChild(hintRow(line, box));
    wrap.appendChild(card);

    box.addEventListener('input', () => {
      grow(box);
      Saver.change({ de: { lines: [{ index: line.index, text: box.value }] } });
    });
    box.addEventListener('focus', () => card.classList.add('active'));
    box.addEventListener('blur', () => { card.classList.remove('active'); Saver.flush(); });
    box.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        setDone(true);
        boxes[boxes.indexOf(box) + 1]?.focus();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        box.value = line.machine || '';
        grow(box);
        Saver.change({ de: { lines: [{ index: line.index, text: box.value }] } });
        toast('Put back what the machine read');
      }
    });
    requestAnimationFrame(() => grow(box));
  }
  return wrap;
}

function hintRow(line, box) {
  const row = el('div', { class: 'hints' },
    [el('span', { class: 'label', text: 'Readers disagreed:' })]);
  for (const hint of line.hints) {
    for (const option of hint.options) {
      // A reading that would modernise the writer's own spelling is still
      // offered, because the reviewer decides, but it says what it is. The
      // adjudicator already refused this one on purpose.
      const note = (hint.notes || {})[option];
      const chip = el('button', {
        class: `hint${note ? ' modern' : ''}`,
        title: [describe(hint), note].filter(Boolean).join('\n'),
      }, [
        el('b', { text: option }),
        document.createTextNode(` instead of ${hint.chosen || '(nothing)'}`),
        note ? el('em', { class: 'why', text: ` — ${note}` }) : null,
      ]);
      chip.addEventListener('click', () => {
        // Swap by text, not by position: the human may already have retyped
        // the line, and a word index into the machine's reading would then
        // point at the wrong word.
        const pattern = new RegExp(`(^|\\W)${escapeRe(hint.chosen)}(?=\\W|$)`);
        if (!hint.chosen || !pattern.test(box.value)) {
          chip.classList.add('gone');
          chip.disabled = true;
          return void toast('That word is no longer in the line');
        }
        box.value = box.value.replace(pattern, `$1${option}`);
        grow(box);
        Saver.change({ de: { lines: [{ index: line.index, text: box.value }] } });
        chip.classList.add('gone');
      });
      row.appendChild(chip);
    }
  }
  return row;
}

const escapeRe = (s) => String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const describe = (hint) => Object.entries(hint.by || {})
  .map(([engine, text]) => `${engine} read “${text}”`).join('\n');

// --- side by side ---------------------------------------------------------
//
// Source on the left, translation on the right, one paragraph per row. This is
// how every translation tool worth using is laid out, for one reason: the two
// halves of the same sentence stay on the same line of the screen, so checking
// is reading across rather than hunting.

function compareView(slug, page, data) {
  const wrap = el('div');
  if (!data.lv.segments.length) {
    wrap.appendChild(el('p', {
      class: 'empty',
      text: 'No translation for this page yet. Check the German first, then run '
          + 'the translation from the command line with: make translate',
    }));
    return wrap;
  }

  wrap.appendChild(el('p', {
    class: 'lede',
    text: 'German on the left, Latvian on the right. Edit the Latvian directly. '
        + 'Press Ctrl and Enter when a paragraph is right.',
  }));

  const list = el('div', { class: 'compare' });
  wrap.appendChild(list);
  const boxes = [];

  for (const seg of data.lv.segments) {
    const flagged = (seg.issues && seg.issues.length) || (seg.flags && seg.flags.length);
    const pair = el('div', { class: `pair${seg.done ? ' done' : ''}${flagged && !seg.done ? ' flagged' : ''}` });

    const box = el('textarea', { rows: 3, lang: 'lv', spellcheck: 'true' });
    box.value = seg.text || '';
    boxes.push(box);

    const mark = el('button', {
      class: 'small', text: seg.done ? 'Correct ✓' : 'Mark correct',
      onclick: () => setDone(!seg.done),
    });
    const setDone = (value) => {
      seg.done = value;
      pair.classList.toggle('done', value);
      mark.textContent = value ? 'Correct ✓' : 'Mark correct';
      Saver.change({ lv: { segments: [{ anchor: seg.anchor, text: box.value, done: value }] } });
    };

    pair.appendChild(el('div', { class: 'side' }, [
      el('h4', { text: 'German, as written' }),
      el('div', { class: 'source', text: seg.source }),
    ]));
    pair.appendChild(el('div', { class: 'side' }, [
      el('h4', { text: 'Latvian' }), box,
    ]));

    const foot = el('div', { class: 'foot' }, [mark]);
    if (seg.checked === true) foot.appendChild(el('span', { class: 'muted', text: 'Both checks passed' }));
    for (const issue of seg.issues || []) foot.appendChild(el('span', { class: 'issue', text: issue }));
    for (const flag of seg.flags || []) foot.appendChild(el('span', { class: 'issue', text: flag }));
    foot.appendChild(el('button', {
      class: 'small ghost', text: 'Undo my changes',
      onclick: () => {
        box.value = seg.machine || '';
        grow(box);
        Saver.change({ lv: { segments: [{ anchor: seg.anchor, text: box.value }] } });
      },
    }));
    pair.appendChild(foot);
    list.appendChild(pair);

    box.addEventListener('input', () => {
      grow(box);
      Saver.change({ lv: { segments: [{ anchor: seg.anchor, text: box.value }] } });
    });
    box.addEventListener('blur', () => Saver.flush());
    box.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        setDone(true);
        boxes[boxes.indexOf(box) + 1]?.focus();
      }
    });
    requestAnimationFrame(() => grow(box));
  }
  return wrap;
}


// --- the live wall --------------------------------------------------------
//
// Every page that is being worked on, shown at once, with the picture painted
// in as the lines are read. Eighteen at a time: past that the tiles are too
// small to tell anything from, and the ones not shown are waiting their turn
// with nothing to see. They take their places as the ones on screen finish.
//
// Tiles are kept and updated rather than rebuilt on every poll. Rebuilding
// eighteen canvases twice a second is what turns a live view into a stuttering
// one on the kind of laptop this has to run on.

const Wall = { timer: null, tiles: new Map(), version: -1, overlays: new Map() };

function stopWall() {
  clearTimeout(Wall.timer);
  Wall.timer = null;
  Wall.tiles.clear();
  Wall.overlays.clear();
  Wall.version = -1;
}

async function viewQueue(slug) {
  State.slug = slug;
  crumbs([{ text: 'Your books', href: '#/' }, { text: State.title || slug, href: `#/b/${slug}` },
          { text: 'Live' }]);
  bookTitle(slug).then((title) => crumbs([
    { text: 'Your books', href: '#/' }, { text: title, href: `#/b/${slug}` },
    { text: 'Live' }]));

  const main = $('#main');
  main.appendChild(el('div', { class: 'row spread' }, [
    el('h1', { text: 'What the machine is doing' }),
    el('div', { class: 'row' }, [
      el('button', { text: 'Scan everything not done', onclick: async () => {
        try { await api(`/api/projects/${slug}/scan`, { method: 'POST', body: '{}' }); }
        catch (err) { toast(err.message, true); }
      } }),
      el('button', { text: 'Pages →', onclick: () => { location.hash = `#/b/${slug}`; } }),
    ]),
  ]));

  const legend = el('div', { class: 'legend' });
  main.appendChild(legend);
  const grid = el('div', { class: 'wall' });
  main.appendChild(grid);
  const idle = el('p', { class: 'empty', text: 'Nothing in the queue. Photograph a page, or press Scan.' });
  main.appendChild(idle);

  const tick = async () => {
    let data;
    try { data = await api(`/api/projects/${slug}/queue?limit=18`); }
    catch (_) { Wall.timer = setTimeout(tick, 2000); return; }

    idle.hidden = data.total > 0;
    if (data.version !== Wall.version) {
      Wall.version = data.version;
      if (!legend.childElementCount) drawLegend(legend, data.layers);
      paintWall(slug, grid, data);
      showProgress(null);
      $('#progress-strip').hidden = false;
      const pct = data.total ? Math.round((data.done / data.total) * 100) : 0;
      anim({ targets: '#progress-fill', width: `${pct}%`, duration: 400, easing: 'easeOutQuad' });
      $('#progress-text').textContent =
        `${data.working} being worked on · ${data.done} finished`
        + (data.failed ? ` · ${data.failed} failed` : '')
        + (data.waiting ? ` · ${data.waiting} waiting their turn` : '');
    }
    Wall.timer = setTimeout(tick, data.working ? 600 : 2500);
  };
  tick();
}

function drawLegend(node, layers) {
  node.textContent = '';
  layers.forEach((layer, i) => {
    node.appendChild(el('span', { class: 'step' }, [
      el('b', { text: String(i + 1) }), ' ', layer.label,
    ]));
  });
  node.appendChild(el('span', { class: 'step key' }, [
    el('i', { class: 'swatch read' }), ' lines already read',
  ]));
}

function paintWall(slug, grid, data) {
  const seen = new Set();
  for (const row of data.showing) {
    seen.add(row.page);
    let tile = Wall.tiles.get(row.page);
    if (!tile) {
      tile = makeTile(slug, row);
      Wall.tiles.set(row.page, tile);
      grid.appendChild(tile.node);
      // A new page arriving should be noticeable without being distracting.
      anim({ targets: tile.node, opacity: [0, 1], scale: [0.92, 1],
             duration: 320, easing: 'easeOutQuad' });
    }
    updateTile(slug, tile, row);
  }

  for (const [page, tile] of [...Wall.tiles]) {
    if (seen.has(page)) continue;
    Wall.tiles.delete(page);
    Wall.overlays.delete(page);
    const node = tile.node;
    anim({ targets: node, opacity: 0, scale: 0.94, duration: 260,
           easing: 'easeInQuad' }).finished.then(() => node.remove());
    if (REDUCED) node.remove();
  }
}

function makeTile(slug, row) {
  const image = el('img', { alt: '', decoding: 'async', loading: 'lazy' });
  const canvas = el('canvas', { class: 'overlay' });
  const dots = el('div', { class: 'dots' });
  const caption = el('p', { class: 'caption' });
  const note = el('p', { class: 'note' });

  const node = el('button', {
    class: 'tile',
    title: 'Open this page',
    onclick: () => { location.hash = `#/b/${slug}/p/${row.page}`; },
  }, [
    el('div', { class: 'tile-top' }, [el('span', { class: 'name', text: pageLabel(row.page) }), dots]),
    el('div', { class: 'shot' }, [image, canvas]),
    caption, note,
  ]);
  return { node, image, canvas, dots, caption, note, frame: -1, src: '' };
}

function updateTile(slug, tile, row) {
  const src = `/img/${slug}/${row.page}/thumb.jpg?v=${row.done_layers.length}`;
  if (tile.src !== src) { tile.src = src; tile.image.src = src; }

  tile.node.className = `tile ${row.layer}`;
  tile.caption.textContent = row.layer === 'read' && row.lines
    ? `${row.label} · ${row.lines_read} of ${row.lines} lines`
    : row.label;
  tile.note.textContent = row.error || (row.notes[0] || '');
  tile.note.className = row.error ? 'note err' : 'note';

  tile.dots.textContent = '';
  for (const layer of ['clean', 'cut', 'read', 'settle']) {
    const state = row.done_layers.includes(layer) ? 'done'
      : row.layer === layer ? 'now' : 'todo';
    tile.dots.appendChild(el('i', { class: `dot ${state}` }));
  }

  if (row.frame !== tile.frame) {
    tile.frame = row.frame;
    refreshOverlay(slug, tile, row.page);
  }
}

/** The line boxes, painted in as they are read.
 *
 * Geometry rather than a picture with the boxes drawn on it: the browser can
 * then colour a line the moment it is read without fetching an image again,
 * which across eighteen tiles is the whole difference in cost. */
async function refreshOverlay(slug, tile, page) {
  let data;
  try { data = await api(`/api/projects/${slug}/pages/${page}/overlay`); }
  catch (_) { return; }
  Wall.overlays.set(page, data);
  drawOverlay(tile, data);
}

function drawOverlay(tile, data) {
  const canvas = tile.canvas;
  const box = tile.image.getBoundingClientRect();
  const width = Math.max(Math.round(box.width) || tile.image.clientWidth || 150, 1);
  const height = Math.max(Math.round(box.height) || tile.image.clientHeight || 200, 1);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width; canvas.height = height;
  }
  const pen = canvas.getContext('2d');
  pen.clearRect(0, 0, width, height);
  if (!data.lines.length || !data.width || !data.height) return;

  const sx = width / data.width, sy = height / data.height;
  const read = new Set(data.read);
  pen.lineWidth = 1;
  data.lines.forEach((boxen, index) => {
    const [x0, y0, x1, y1] = boxen;
    const x = x0 * sx, y = y0 * sy, w = (x1 - x0) * sx, h = (y1 - y0) * sy;
    if (read.has(index)) {
      pen.fillStyle = 'rgba(26,122,68,.30)';
      pen.fillRect(x, y, w, h);
      pen.strokeStyle = 'rgba(26,122,68,.85)';
    } else {
      pen.strokeStyle = 'rgba(31,95,168,.55)';
    }
    pen.strokeRect(x + 0.5, y + 0.5, Math.max(w - 1, 1), Math.max(h - 1, 1));
  });
}

// --- global keys ----------------------------------------------------------

addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
    e.preventDefault();
    Saver.flush();
    toast('Saved');
  }
});
$('#help-btn').addEventListener('click', () => $('#help').showModal());

route();
