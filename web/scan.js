/* Photographing pages with a phone.
 *
 * The whole job is: point at a page, fill the frame, press the button, and
 * have the picture be on the machine and already being cleaned before the next
 * one is taken. Nothing to name, nothing to transfer afterwards.
 *
 * Two ways to get a picture, and which one is available is not our choice.
 * A browser only gives a page the camera over HTTPS or from localhost, so a
 * phone reaching this server over the house network gets nothing unless the
 * server was started with a certificate. When that happens we hand over to the
 * phone's own camera app, which always works and loses the framing grid.
 */
'use strict';

const $ = (s) => document.querySelector(s);
const view = $('#view');
const scratch = $('#scratch');

let slug = null;
let nextNumber = 1;
let stream = null;
let sending = 0;
const recent = [];

function say(text, kind = '') {
  const node = $('#status');
  node.textContent = text;
  node.className = `status ${kind}`;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const text = await response.text();
  const data = text ? JSON.parse(text) : {};
  if (!response.ok) throw new Error(data.error || `request failed (${response.status})`);
  return data;
}

// --- which book, and which page is next -----------------------------------

function pageName(n) { return `p${String(n).padStart(4, '0')}`; }

/** The next unused number, so shooting can stop and resume without collisions. */
async function findNextNumber() {
  try {
    const data = await api(`/api/projects/${slug}/pages`);
    const used = data.pages
      .map((p) => parseInt((p.page.match(/(\d+)/) || [0, 0])[1], 10))
      .filter((n) => !Number.isNaN(n));
    nextNumber = used.length ? Math.max(...used) + 1 : 1;
  } catch (_) { nextNumber = 1; }
  showNext();
}

function showNext() {
  $('#next').textContent = `page ${nextNumber}`;
}

async function loadBooks() {
  const select = $('#book');
  let data;
  try { data = await api('/api/projects'); }
  catch (err) { return say(err.message, 'bad'); }

  if (!data.projects.length) {
    say('No books yet. Make one on the computer first.', 'bad');
    $('#shoot').disabled = true;
    return;
  }
  select.textContent = '';
  for (const book of data.projects) {
    const option = document.createElement('option');
    option.value = book.slug;
    option.textContent = book.title;
    select.appendChild(option);
  }
  const remembered = localStorage.getItem('hl:scan:book');
  if (remembered && data.projects.some((b) => b.slug === remembered)) select.value = remembered;
  slug = select.value;

  select.addEventListener('change', () => {
    slug = select.value;
    try { localStorage.setItem('hl:scan:book', slug); } catch (_) {}
    recent.length = 0;
    drawRecent();
    findNextNumber();
  });
  await findNextNumber();
}

// --- the camera -----------------------------------------------------------

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return useFallback('This browser will not open the camera here.');
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: 3840 }, height: { ideal: 2160 },
      },
      audio: false,
    });
  } catch (err) {
    const insecure = !window.isSecureContext;
    return useFallback(insecure
      ? 'The camera needs a secure connection. Start the server with ./start --phone.'
      : `The camera did not open: ${err.name}.`);
  }

  view.srcObject = stream;
  await view.play().catch(() => {});
  document.body.classList.add('ready');
  const track = stream.getVideoTracks()[0];
  const { width, height } = track.getSettings();
  say(width ? `Ready. ${width}x${height}.` : 'Ready.', 'good');
}

/** No camera for the page. Use the phone's own camera app instead. */
function useFallback(reason) {
  document.body.classList.add('fallback');
  $('#guide').style.display = 'none';
  $('#hint').textContent = 'Your phone’s camera app will open. Fill the frame with one page.';
  say(reason, 'bad');

  const picker = $('#fallback');
  $('#shoot').addEventListener('click', () => picker.click());
  picker.addEventListener('change', async () => {
    const file = picker.files && picker.files[0];
    picker.value = '';
    if (file) await send(file, file.name.match(/\.(jpe?g|png)$/i) ? file.name.slice(-4) : '.jpg');
  });
}

// --- taking one ------------------------------------------------------------

function flash() {
  const node = document.createElement('div');
  node.className = 'flash';
  document.body.appendChild(node);
  node.animate([{ opacity: 0.85 }, { opacity: 0 }], { duration: 220, easing: 'ease-out' })
      .finished.finally(() => node.remove());
}

/** Cut the picture down to what the framing guide showed.
 *
 * The preview is object-fit: cover, so the sensor is wider or taller than what
 * was on screen. Cropping to the guide means the photograph is what the person
 * framed, rather than what the sensor happened to see around it.
 */
function frameToCanvas() {
  const vw = view.videoWidth, vh = view.videoHeight;
  const box = view.getBoundingClientRect();
  const scale = Math.max(box.width / vw, box.height / vh);
  const shownW = box.width / scale, shownH = box.height / scale;
  const offsetX = (vw - shownW) / 2, offsetY = (vh - shownH) / 2;

  // The guide is inset 4% of its own 100x140 box on every side.
  const inset = 0.04;
  const sx = offsetX + shownW * inset;
  const sy = offsetY + shownH * inset;
  const sw = shownW * (1 - 2 * inset);
  const sh = shownH * (1 - 2 * inset);

  scratch.width = Math.round(sw);
  scratch.height = Math.round(sh);
  scratch.getContext('2d').drawImage(view, sx, sy, sw, sh, 0, 0, sw, sh);
  return scratch;
}

async function capture() {
  if (!stream) return;
  flash();
  const canvas = frameToCanvas();
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.94));
  if (!blob) return say('The photograph did not come out. Try again.', 'bad');
  await send(blob, '.jpg', canvas.toDataURL('image/jpeg', 0.3));
}

/** Upload, and keep going even if the network stumbles. */
async function send(blob, suffix, preview) {
  const name = pageName(nextNumber) + suffix;
  const mine = nextNumber;
  nextNumber += 1;
  showNext();
  sending += 1;
  say(`Sending page ${mine}…`);

  try {
    await fetch(`/api/projects/${slug}/upload`, {
      method: 'POST',
      headers: { 'X-Filename': name, 'Content-Type': 'application/octet-stream' },
      body: blob,
    }).then((r) => { if (!r.ok) throw new Error(`page ${mine} was refused`); });

    recent.unshift({ n: mine, preview });
    recent.length = Math.min(recent.length, 4);
    drawRecent();
    say(`Page ${mine} is on the machine and being cleaned.`, 'good');
  } catch (err) {
    // Give the number back so the next press reuses it rather than leaving a
    // hole in the book.
    nextNumber = Math.min(nextNumber, mine);
    showNext();
    say(`${err.message}. It was not sent; try again.`, 'bad');
  } finally {
    sending -= 1;
  }
}

function drawRecent() {
  const box = $('#recent');
  box.textContent = '';
  for (const item of recent) {
    if (item.preview) {
      const img = document.createElement('img');
      img.src = item.preview;
      img.alt = `page ${item.n}`;
      box.appendChild(img);
    }
  }
  if (recent.length) {
    const count = document.createElement('span');
    count.className = 'count';
    count.textContent = `sent ${recent[0].n}`;
    box.appendChild(count);
  }
}

// --- wiring ---------------------------------------------------------------

$('#shoot').addEventListener('click', () => { if (stream) capture(); });

// Keep the screen awake: a phone that sleeps between pages has to be woken and
// re-aimed for every single one.
if ('wakeLock' in navigator) {
  const hold = () => navigator.wakeLock.request('screen').catch(() => {});
  hold();
  document.addEventListener('visibilitychange', () => { if (!document.hidden) hold(); });
}

addEventListener('pagehide', () => {
  if (stream) stream.getTracks().forEach((t) => t.stop());
});

(async () => {
  await loadBooks();
  if (slug) await startCamera();
})();
