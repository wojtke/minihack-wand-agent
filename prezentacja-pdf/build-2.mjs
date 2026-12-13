// Prints presentation 2 (website/presentation-2.html) to a PDF with headless Chrome (no npm packages).
// One 16:9 page per slide, the slides look as on the site; the game viewers point to the website.
// Usage, from the repository root: node prezentacja-pdf/build-2.mjs
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';
import { tmpdir } from 'node:os';

const ROOT = resolve(import.meta.dirname, '..');
const OUT = join(ROOT, 'prezentacja-pdf', 'out');
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const SITE = 'https://wojtke.github.io/minihack-wand-agent/presentation-2.html';
const PDF_NAME = 'Prezentacja 2 – Iśtok, Jasiński.pdf';
const W = 1600, H = 900;

const types = { '.html': 'text/html', '.png': 'image/png', '.svg': 'image/svg+xml', '.css': 'text/css', '.js': 'text/javascript', '.json': 'application/json' };
const server = createServer((req, res) => {
  const path = join(ROOT, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!path.startsWith(ROOT) || !existsSync(path)) { res.writeHead(404).end(); return; }
  res.writeHead(200, { 'content-type': types[extname(path)] || 'application/octet-stream' }).end(readFileSync(path));
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;

const profile = mkdtempSync(join(tmpdir(), 'wand-pdf-'));
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
  '--no-first-run', '--hide-scrollbars', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const wsUrl = await new Promise((ok, fail) => {
  let buf = '';
  chrome.stderr.on('data', d => { buf += d; const m = buf.match(/DevTools listening on (ws:\S+)/); if (m) ok(m[1]); });
  chrome.on('exit', () => fail(new Error('Chrome exited')));
});
const port = new URL(wsUrl).port;
const target = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r));
let nextId = 0; const pending = new Map();
ws.addEventListener('message', e => { const m = JSON.parse(e.data); if (pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
const send = (method, params = {}) => new Promise((ok, fail) => {
  const id = ++nextId; pending.set(id, m => m.error ? fail(new Error(`${method}: ${m.error.message}`)) : ok(m.result));
  ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async expression => {
  const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};
const sleep = ms => new Promise(r => setTimeout(r, ms));
await send('Page.enable'); await send('Runtime.enable');

// Lay the slides out at the size of a PDF page, with screen styles (not the site's print styles).
await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
await send('Emulation.setEmulatedMedia', { media: 'screen' });
await send('Page.navigate', { url: `${base}/website/presentation-2.html` });
await evaluate(`new Promise(r => document.readyState === 'complete' ? r() : addEventListener('load', r))`);
await evaluate('document.fonts.ready.then(() => true)');

const pages = await evaluate(`(() => {
  const site = ${JSON.stringify(SITE)};
  const slides = [...document.querySelectorAll('.slide')];
  const style = document.createElement('style');
  style.textContent = \`
    @page { size: ${W}px ${H}px; margin: 0 }
    html, body { width: ${W}px; overflow: visible !important }
    .topbar, .bottom-bar, #viewer-dialog { display: none !important }
    .slide, .slide[hidden] { display: flex !important; flex-direction: column; position: relative;
      width: ${W}px; max-width: none; height: ${H}px !important; min-height: 0; margin: 0;
      padding-top: 64px !important; padding-bottom: 64px !important;
      break-after: page; overflow: hidden; box-sizing: border-box }
    .slide:last-of-type { break-after: auto }
    .title-block { min-height: ${H - 128}px }
    .pdf-foot { position: absolute; left: 4vw; right: 4vw; bottom: 22px; display: flex; justify-content: space-between;
      font-size: 14px; color: var(--muted) }
    .pdf-live { font-size: 19px; line-height: 1.5; color: var(--muted); margin-top: 18px; padding-top: 18px; border-top: 1px solid var(--line) }
    .pdf-live a { color: var(--accent); font-weight: 600 }
    .title-art .sprite { box-shadow: none !important; animation: none !important }
    .demo-slot { position: relative } .pdf-link { position: absolute; inset: 0 }\`;
  document.head.append(style);
  const live = document.createElement('p');
  live.className = 'pdf-live';
  live.innerHTML = 'Interactive version with the recorded games:<br><a href="' + site + '">' + site.replace('https://', '') + '</a>';
  document.querySelector('.title-text').append(live);
  slides.forEach((slide, i) => {
    slide.hidden = false;
    // A game viewer cannot open in a PDF: the card links to the slide on the website instead.
    slide.querySelectorAll('.demo-slot').forEach(button => {
      button.querySelector('.open').textContent = '▶ Game viewer on the website';
      const link = document.createElement('a');
      link.className = 'pdf-link'; link.href = site + '#' + (i + 1); link.setAttribute('aria-label', button.dataset.title);
      button.append(link);
    });
    const foot = document.createElement('div');
    foot.className = 'pdf-foot';
    foot.innerHTML = '<span>Iśtok, Jasiński</span><span>' + String(i + 1).padStart(2, '0') + ' / ' + String(slides.length).padStart(2, '0') + '</span>';
    slide.prepend(foot); // not last: the site centres content with .slide>:last-child{margin-bottom:auto}
  });
  return slides.length;
})()`);
await sleep(800);

// PDF viewers smooth small images when they scale them up, so pixel art comes out blurred. Scale every
// raster image up with nearest-neighbour sampling first, to at least twice its size on the page.
const scaled = await evaluate(`(async () => {
  const imgs = [...document.querySelectorAll('.slide img')].filter(img => !/\\.svg(\\?|$)/.test(img.src));
  await Promise.all(imgs.map(img => img.decode().catch(() => {})));
  let n = 0;
  for (const img of imgs) {
    const shown = img.getBoundingClientRect().width;
    const k = Math.min(Math.ceil(2 * shown / img.naturalWidth), Math.floor(4096 / img.naturalWidth));
    if (!img.naturalWidth || k < 2) continue;
    const c = document.createElement('canvas');
    c.width = img.naturalWidth * k; c.height = img.naturalHeight * k;
    const ctx = c.getContext('2d'); ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, 0, 0, c.width, c.height);
    img.src = c.toDataURL('image/png'); await img.decode(); n++;
  }
  return n;
})()`);
console.log(`pixel-art images scaled up: ${scaled}`);

// Report slides whose content does not fit the page.
const overflow = await evaluate(`[...document.querySelectorAll('.slide')].map((s, i) => s.scrollHeight > s.clientHeight + 1 ? (i + 1) + ': ' + s.scrollHeight : null).filter(Boolean)`);
if (overflow.length) console.warn('slides taller than the page:', overflow.join(', '));

const pdf = await send('Page.printToPDF', { preferCSSPageSize: true, printBackground: true, marginTop: 0, marginBottom: 0, marginLeft: 0, marginRight: 0 });
mkdirSync(OUT, { recursive: true });
writeFileSync(join(OUT, PDF_NAME), Buffer.from(pdf.data, 'base64'));
console.log(`pdf (${pages} slides): ${join(OUT, PDF_NAME)}`);

ws.close(); chrome.kill(); server.close();
