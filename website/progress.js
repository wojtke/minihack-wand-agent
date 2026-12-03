'use strict';
// Slide navigation for presentation 2: arrows, Page Up/Down, #n in the address.
const slides = [...document.querySelectorAll('.slide')];
const count = document.querySelector('#slide-count');
let current = 0;

function show(index, updateHash = true) {
  current = Math.max(0, Math.min(slides.length - 1, index));
  slides.forEach((slide, i) => { slide.hidden = i !== current; slide.classList.toggle('active', i === current); });
  count.textContent = `${String(current + 1).padStart(2, '0')} / ${String(slides.length).padStart(2, '0')}`;
  document.querySelector('#prev').disabled = current === 0;
  document.querySelector('#next').disabled = current === slides.length - 1;
  document.title = `${slides[current].dataset.title} · MiniHack: Wand of Death`;
  if (updateHash) history.replaceState(null, '', `#${current + 1}`);
  window.scrollTo(0, 0);
}

const fromHash = () => show((parseInt(location.hash.slice(1), 10) || 1) - 1, false);
document.querySelector('#prev').addEventListener('click', () => show(current - 1));
document.querySelector('#next').addEventListener('click', () => show(current + 1));
document.querySelector('#fullscreen').addEventListener('click', () =>
  document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen());
window.addEventListener('hashchange', fromHash);
document.addEventListener('keydown', event => {
  if (document.querySelector('#viewer-dialog').open || event.target.closest('iframe, input, select, textarea') || event.metaKey || event.ctrlKey || event.altKey) return;
  if (['ArrowRight', 'PageDown', ' '].includes(event.key)) { event.preventDefault(); show(current + 1); }
  else if (['ArrowLeft', 'PageUp'].includes(event.key)) { event.preventDefault(); show(current - 1); }
  else if (event.key === 'Home') show(0);
  else if (event.key === 'End') show(slides.length - 1);
});
fromHash();

// Game viewers open in a full-screen dialog; Esc or Close returns to the slide.
const viewer = document.querySelector('#viewer-dialog');
const frame = document.querySelector('#viewer-frame');
document.querySelectorAll('.demo-slot[data-src]').forEach(slot => slot.addEventListener('click', () => {
  document.querySelector('#viewer-title').textContent = slot.dataset.title;
  frame.src = slot.dataset.src;
  viewer.showModal();
  frame.addEventListener('load', () => frame.focus(), { once: true });
}));
document.querySelector('#viewer-close').addEventListener('click', () => viewer.close());
viewer.addEventListener('close', () => { frame.src = 'about:blank'; });
frame.addEventListener('load', () => {
  try { frame.contentWindow.addEventListener('keydown', e => { if (e.key === 'Escape') viewer.close(); }); } catch (e) { /* other origin */ }
});
