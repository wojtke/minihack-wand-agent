'use strict';
// Home page as a small dungeon to explore. Rooms light up when entered; corridors show their walls next
// to the player. The first room holds the staircases to the presentations, the wand and a sleeping minotaur;
// the hall below holds the scoreboard and recorded games; around them are a graveyard of failed experiments
// and a garden. Creatures wander about. The player can run, pick up and throw flint stones and zap the wand.
(() => {
  const W = 64, H = 40;
  const ROOMS = {
    hub: { x: 20, y: 2, w: 26, h: 13 },
    graveyard: { x: 2, y: 3, w: 13, h: 11 },
    garden: { x: 51, y: 2, w: 12, h: 13 },
    hall: { x: 14, y: 21, w: 38, h: 16 },
  };
  // Doorway, the direction out of its room, the other doorway and its direction out.
  const LINKS = [
    [[20, 8], [-1, 0], [14, 8], [1, 0]],
    [[45, 8], [1, 0], [51, 8], [-1, 0]],
    [[33, 14], [0, 1], [33, 21], [0, -1]],
    [[8, 13], [0, 1], [14, 29], [-1, 0]],
    [[57, 14], [0, 1], [51, 29], [1, 0]],
  ];
  const START = { x: 33, y: 9 };
  const SCOREBOARD = { x: 27, y: 24, w: 12, h: 5 };
  const SCORES = [['BEST AGENT SO FAR', '#ffffff'], ['EASY   200/200', '#f3d36b'], ['MEDIUM 200/200', '#f3d36b'],
                  ['HARD   169/200', '#f3d36b'], ['PRO    123/200', '#f3d36b']];
  const FOUNTAIN = [
    'You look into the fountain and see your reflection: someone who should watch presentation 2.',
    'The fountain gurgles. A water nymph steals nothing; there is nothing to steal.',
    'You wish for a better Pro score. The fountain dries up for a moment, then refills.',
    'The cool water reminds you: 195 of 200 Pro games can be won.',
  ];

  // Things that stay in place. block: cannot be walked over.
  const THINGS = [
    { x: 25, y: 4, sprite: 'stairs', label: '1 · Environment', href: 'presentation-1.html', button: 'Go down ▸', text: 'A staircase down to presentation 1: the environment and our plan.' },
    { x: 33, y: 4, sprite: 'stairs', label: '2 · Trained agents', href: 'presentation-2.html', button: 'Go down ▸', text: 'A staircase down to presentation 2: the trained agents.' },
    { x: 41, y: 4, sprite: 'stairs', label: '3 · coming soon', muted: true, text: 'This staircase is still blocked: presentation 3 comes with the next stage of the project.' },
    { x: 28, y: 11, sprite: 'wand', item: 'wand', label: 'Play the game', href: 'presentation-1.html#5', button: 'Play the real game ▸',
      text: 'You see here a wand of death. Press , to pick it up, or play the real game.' },
    { x: 23, y: 12, tile: 'fountain', block: true, fountain: true, text: FOUNTAIN[0] },
    { x: 38, y: 11, tile: 'gold', text: '123 gold pieces, one for every game the best agent won on Pro.' },
    { x: 44, y: 13, tile: 'sink', block: true, text: 'A kitchen sink. Nobody knows why it is here.' },
    // Graveyard of experiments that did not work.
    { x: 5, y: 5, tile: 'grave', text: 'Here lies LSTM seed 4. It never pressed zap.' },
    { x: 9, y: 5, tile: 'grave', text: 'Here lies the zap macro-action. Removed at the milestone meeting; the agent learned without it.' },
    { x: 5, y: 8, tile: 'grave', text: 'Here lie 6,717 flint stones, thrown at a minotaur. Not one killed it.' },
    { x: 9, y: 8, tile: 'grave', text: 'Here lies the waste penalty. Fewer loops, many more deaths.' },
    { x: 5, y: 11, tile: 'grave', text: 'Here lies entropy decay. It broke the sampled policy.' },
    { x: 9, y: 11, tile: 'grave', text: 'Here lies Double DQN. It never won a game on Pro.' },
    { x: 12, y: 4, tile: 'candle', text: 'A wax candle, still burning for seed 4.' },
    // Garden.
    ...[[53, 4], [56, 3], [60, 4], [53, 9], [61, 9], [54, 13], [60, 13]].map(([x, y]) => ({ x, y, tile: 'tree', block: true, text: 'A tree.' })),
    ...[[56, 7], [57, 7], [58, 7], [56, 8], [57, 8], [58, 8], [57, 9]].map(([x, y]) => ({ x, y, tile: 'pool', block: true, water: true, text: 'The water is cold and deep. The minotaur cannot swim either.' })),
    { x: 54, y: 6, tile: 'boulder', block: true, push: true, text: 'You try to move the boulder.' },
    // Hall: recorded games and a pile of flint.
    { x: 19, y: 33, tile: 'altar', label: 'Pro: a win', href: 'assets/progress/demo-pro-1.html', button: 'Watch ▸', text: 'A recorded game: the best agent wins on Pro.' },
    { x: 27, y: 33, tile: 'altar', label: 'Pro: unseen minotaur', href: 'assets/progress/demo-pro-7.html?truth=1', button: 'Watch ▸', text: 'A recorded game: the agent is killed by a minotaur it never saw.' },
    { x: 37, y: 33, tile: 'altar', label: 'Hard: wand in a wall', href: 'assets/progress/demo-hard-wall.html?truth=1', button: 'Watch ▸', text: 'A recorded game on Hard: the wand lies inside a wall and no one can win.' },
    { x: 45, y: 33, tile: 'altar', label: 'Pro: the oracle', href: 'assets/progress/demo-oracle-pro-60.html?t=307&truth=1', button: 'Watch ▸', text: 'A recorded game: a scripted player that sees through walls lures the minotaur away.' },
    { x: 48, y: 24, tile: 'flint', item: 'flint', text: 'A pile of flint stones. Press , to take some. Our agent threw thousands of these until a penalty taught it not to.' },
    { x: 17, y: 24, tile: 'throne', text: 'A throne. You sit down and feel like the best agent so far.' },
  ];
  // Creatures. mode: still (sleeps), wander (random steps), follow (stays near the player), fly (fast, erratic).
  const CREATURES = [
    { name: 'minotaur', x: 43, y: 12, sprite: 'minotaur', mode: 'still', label: 'zzz', text: 'The minotaur is asleep. You had better not wake it without a wand.' },
    { name: 'kitten', x: 34, y: 10, tile: 'kitten', mode: 'follow', text: 'You pet the kitten. It purrs.' },
    { name: 'bat', x: 8, y: 6, tile: 'bat', mode: 'fly', text: 'The bat flutters out of reach.' },
    { name: 'newt', x: 55, y: 11, tile: 'newt', mode: 'wander', text: 'The newt is not interested in you.' },
    { name: 'newt', x: 59, y: 5, tile: 'newt', mode: 'wander', text: 'The newt is not interested in you.' },
    { name: 'jackal', x: 61, y: 12, tile: 'jackal', mode: 'wander', text: 'The jackal yips at you and runs off.' },
    { name: 'floating eye', x: 59, y: 11, tile: 'eye', mode: 'still', text: 'You decide not to hit the floating eye. Wise choice.' },
    { name: 'gnome', x: 18, y: 30, tile: 'gnome', mode: 'wander', text: 'The gnome mumbles something about random seeds.' },
  ];
  const ROOM_TEXT = { hub: 'Presentations', graveyard: 'Graveyard of experiments', garden: 'Garden', hall: 'Results and recorded games' };
  const ROOM_ENTER = {
    hub: 'The entrance hall. Staircases lead to the presentations; a wand lies on the floor.',
    graveyard: 'A graveyard. The tombstones carry the names of experiments that did not work.',
    garden: 'A small garden with a pond.',
    hall: 'The hall of results. The scoreboard shows the best agent; step on an altar to watch a recorded game.',
  };
  // 3x5 pixel font for the scoreboard.
  const FONT = {
    A: '010101111101101', B: '110101110101110', D: '110101101101110', E: '111100110100111', F: '111100110100100',
    G: '011100101101011', H: '101101111101101', I: '111010010010111', M: '101111111101101', N: '110101101101101',
    O: '111101101101111', P: '110101110100100', R: '110101110101101', S: '011100010001110', T: '111010010010010',
    U: '101101101101111', W: '101101111111101', Y: '101101010010010', 0: '111101101101111', 1: '010110010010111',
    2: '110001010100111', 3: '110001010001110', 6: '011100111101111', 9: '111101111001110', '/': '001001010100100',
    ' ': '000000000000000',
  };

  // --- Map: ' ' rock, '.' floor, '#' corridor, '+' doorway, 'w' room wall, 'c' corridor wall.
  const grid = Array.from({ length: H }, () => Array(W).fill(' '));
  const wallTile = {};
  const k = (x, y) => `${x},${y}`;
  for (const r of Object.values(ROOMS)) {
    for (let y = r.y; y < r.y + r.h; y++) for (let x = r.x; x < r.x + r.w; x++) {
      const top = y === r.y, bottom = y === r.y + r.h - 1, left = x === r.x, right = x === r.x + r.w - 1;
      if (top || bottom || left || right) {
        grid[y][x] = 'w';
        wallTile[k(x, y)] = top && left ? 'tl' : top && right ? 'tr' : bottom && left ? 'bl' : bottom && right ? 'br'
          : top || bottom ? 'hwall' : 'vwall';
      } else grid[y][x] = '.';
    }
  }
  for (const [[ax, ay], [adx, ady], [bx, by], [bdx, bdy]] of LINKS) {
    grid[ay][ax] = '+'; grid[by][bx] = '+';
    let x = ax + adx, y = ay + ady;
    const tx = bx + bdx, ty = by + bdy;
    const carve = () => { if (grid[y][x] === ' ') grid[y][x] = '#'; };
    carve();
    if (ady) { while (y !== ty) { y += Math.sign(ty - y); carve(); } while (x !== tx) { x += Math.sign(tx - x); carve(); } }
    else { while (x !== tx) { x += Math.sign(tx - x); carve(); } while (y !== ty) { y += Math.sign(ty - y); carve(); } }
  }
  const isPath = (x, y) => x >= 0 && y >= 0 && x < W && y < H && '#+'.includes(grid[y][x]);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    if (grid[y][x] !== ' ') continue;
    const n = isPath(x, y - 1), s = isPath(x, y + 1), e = isPath(x + 1, y), w = isPath(x - 1, y);
    const se = isPath(x + 1, y + 1), sw = isPath(x - 1, y + 1), ne = isPath(x + 1, y - 1), nw = isPath(x - 1, y - 1);
    if (!(n || s || e || w || se || sw || ne || nw)) continue;
    grid[y][x] = 'c';
    wallTile[k(x, y)] = (n || s) && !(e || w) ? 'hwall' : (e || w) && !(n || s) ? 'vwall' : (e || w) ? 'hwall'
      : se ? 'tl' : sw ? 'tr' : ne ? 'bl' : 'br';
  }

  let things, creatures, player, inventory, dead, seen, lit, lastRoom, fountainTurn = 0;
  function reset() {
    things = new Map(THINGS.map(t => [k(t.x, t.y), { ...t }]));
    creatures = CREATURES.map(c => ({ ...c, home: { x: c.x, y: c.y } }));
    player = { ...START };
    inventory = { wand: 0, flint: 0 };
    dead = false;
    seen = seen || new Set(); lit = lit || new Set();
    lastRoom = 'hub';
  }
  const onBoard = (x, y) => x >= SCOREBOARD.x && x < SCOREBOARD.x + SCOREBOARD.w && y >= SCOREBOARD.y && y < SCOREBOARD.y + SCOREBOARD.h;
  const creatureAt = (x, y) => creatures.find(c => c.x === x && c.y === y);
  const inside = (x, y) => x >= 0 && y >= 0 && x < W && y < H;
  const floor = (x, y) => inside(x, y) && '.#+'.includes(grid[y][x]);
  const solid = (x, y) => !floor(x, y) || onBoard(x, y) || (things.get(k(x, y))?.block && !things.get(k(x, y))?.water);
  const free = (x, y) => floor(x, y) && !onBoard(x, y) && !things.get(k(x, y))?.block && !creatureAt(x, y);
  const roomOf = (x, y) => Object.entries(ROOMS).find(([, r]) => x > r.x && x < r.x + r.w - 1 && y > r.y && y < r.y + r.h - 1)?.[0];
  const near = (a, b) => Math.max(Math.abs(a.x - b.x), Math.abs(a.y - b.y));

  // --- Exploration
  function look() {
    const room = roomOf(player.x, player.y);
    if (room) {
      lit.add(room);
      const r = ROOMS[room];
      for (let y = r.y; y < r.y + r.h; y++) for (let x = r.x; x < r.x + r.w; x++) seen.add(k(x, y));
    }
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const x = player.x + dx, y = player.y + dy;
      if (inside(x, y) && grid[y][x] !== ' ') seen.add(k(x, y));
    }
  }
  const visible = (x, y) => {
    const room = roomOf(x, y);
    return (room && room === roomOf(player.x, player.y)) || near({ x, y }, player) <= 1;
  };

  // --- Drawing
  const canvas = document.querySelector('#world'), ctx = canvas.getContext('2d');
  const messageBox = document.querySelector('#message'), inventoryBox = document.querySelector('#inventory');
  const SHEET = ['stone', 'vwall', 'hwall', 'tl', 'tr', 'bl', 'br', 'door', 'room', 'corr', 'upstair', 'dnstair', 'altar', 'fountain',
                 'tree', 'grave', 'throne', 'sink', 'pool', 'kitten', 'newt', 'bat', 'jackal', 'eye', 'gnome', 'boulder', 'flint', 'gold', 'candle'];
  const images = {};
  let pending = 0;
  for (const [key, src] of [['sheet', 'assets/menu-tiles.png'], ['player', 'assets/icon-player.png'], ['wand', 'assets/icon-wand.png'],
                            ['minotaur', 'assets/icon-minotaur.png'], ['stairs', 'assets/icon-stairs.png']]) {
    pending++;
    const img = new Image();
    img.onload = () => { if (--pending === 0) draw(); };
    img.src = src;
    images[key] = img;
  }
  let size = 40, cam = { x: 0, y: 0 }, dpr = 1;
  const TOP = 64;  // room for the title bar
  function resize() {
    dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(innerWidth * dpr); canvas.height = Math.round(innerHeight * dpr);
    size = Math.max(24, Math.min(52, Math.floor(Math.min(innerHeight / 18, innerWidth / 28))));
    draw();
  }
  function camera() {
    const cols = innerWidth / size, rows = (innerHeight - 96 - TOP) / size;
    const clamp = (v, span, total) => total <= span ? (total - span) / 2 : Math.max(-1, Math.min(total - span + 1, v));
    // A room that fits on the screen is shown whole; elsewhere the camera follows the player.
    const r = ROOMS[roomOf(player.x, player.y)];
    const fx = r && r.w + 1 <= cols ? r.x + r.w / 2 : player.x + 0.5;
    const fy = r && r.h + 1.5 <= rows ? r.y + r.h / 2 - 0.4 : player.y + 0.5;
    cam.x = clamp(fx - cols / 2, cols, W);
    cam.y = clamp(fy - rows / 2, rows, H);
  }
  const sx = x => (x - cam.x) * size, sy = y => (y - cam.y) * size + TOP;
  const tile = (name, x, y) => ctx.drawImage(images.sheet, SHEET.indexOf(name) * 16, 0, 16, 16, sx(x), sy(y), size, size);
  const icon = (img, x, y) => ctx.drawImage(img, 0, 0, 16, 16, sx(x), sy(y), size, size);
  const draw1 = (o, x, y) => o.sprite ? icon(images[o.sprite], x, y) : tile(o.tile, x, y);
  function label(x, y, text, muted = false) {
    ctx.font = `600 ${Math.max(11, Math.round(size * 0.28))}px Menlo, Consolas, monospace`;
    const w = ctx.measureText(text).width + 12, h = Math.round(size * 0.4) + 6;
    const cx = sx(x + 0.5), top = sy(y) - h - 3;
    ctx.fillStyle = muted ? 'rgba(0,0,0,.55)' : 'rgba(0,0,0,.8)';
    ctx.fillRect(cx - w / 2, top, w, h);
    ctx.fillStyle = muted ? '#99a' : '#fff';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(text, cx, top + h / 2 + 1);
  }
  function scoreboard() {
    const b = SCOREBOARD, x = sx(b.x), y = sy(b.y), w = b.w * size, h = b.h * size;
    ctx.fillStyle = '#15191c'; ctx.fillRect(x + 4, y + 4, w - 8, h - 8);
    ctx.strokeStyle = '#b8860b'; ctx.lineWidth = Math.max(2, size / 12); ctx.strokeRect(x + 6, y + 6, w - 12, h - 12);
    const px = size / 8, lineH = 7 * px, textH = SCORES.length * lineH - 2 * px;
    let ty = y + (h - textH) / 2;
    for (const [text, color] of SCORES) {
      let tx = x + (w - (text.length * 4 * px - px)) / 2;
      ctx.fillStyle = color;
      for (const ch of text) {
        const bits = FONT[ch] || FONT[' '];
        for (let i = 0; i < 15; i++) if (bits[i] === '1') ctx.fillRect(Math.round(tx + (i % 3) * px), Math.round(ty + Math.floor(i / 3) * px), Math.ceil(px), Math.ceil(px));
        tx += 4 * px;
      }
      ty += lineH;
    }
  }
  let effects = [];  // flying stones and ray segments: {x, y, kind, dx, dy}
  function draw() {
    if (pending) return;
    camera();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, innerWidth, innerHeight);
    const x0 = Math.max(0, Math.floor(cam.x)), y0 = Math.max(0, Math.floor(cam.y - TOP / size));
    const x1 = Math.min(W, Math.ceil(cam.x + innerWidth / size)), y1 = Math.min(H, Math.ceil(cam.y + innerHeight / size));
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      if (!seen.has(k(x, y))) continue;
      const c = grid[y][x];
      if (c === 'w' || c === 'c') tile(wallTile[k(x, y)], x, y);
      else if (c === '#') tile('corr', x, y);
      else if (c === '+') tile('door', x, y);
      else if (c === '.') tile('room', x, y);
    }
    if (lit.has('hall')) scoreboard();
    for (const t of things.values()) if (seen.has(k(t.x, t.y))) draw1(t, t.x, t.y);
    for (const c of creatures) if (seen.has(k(c.x, c.y)) && (c.mode === 'still' || visible(c.x, c.y))) draw1(c, c.x, c.y);
    if (!dead) icon(images.player, player.x, player.y);
    for (const e of effects) {
      if (e.kind === 'stone') { tile('flint', e.x, e.y); continue; }
      // Death ray: a bright line through the square in its direction.
      const cx = sx(e.x) + size / 2, cy = sy(e.y) + size / 2, len = size * 0.55;
      ctx.strokeStyle = '#fff'; ctx.lineWidth = Math.max(3, size / 8); ctx.lineCap = 'round';
      ctx.shadowColor = '#9cf'; ctx.shadowBlur = 12;
      ctx.beginPath(); ctx.moveTo(cx - e.dx * len, cy - e.dy * len); ctx.lineTo(cx + e.dx * len, cy + e.dy * len); ctx.stroke();
      ctx.shadowBlur = 0;
    }
    if (path.length) {
      const [tx, ty] = path[path.length - 1];
      ctx.strokeStyle = 'rgba(243,211,107,.8)'; ctx.lineWidth = 2;
      ctx.strokeRect(sx(tx) + 2, sy(ty) + 2, size - 4, size - 4);
    }
    for (const [room, text] of Object.entries(ROOM_TEXT)) if (lit.has(room)) {
      const r = ROOMS[room];
      label(r.x + r.w / 2 - 0.5, r.y + 1.15, text, true);
    }
    for (const t of things.values()) if (t.label && seen.has(k(t.x, t.y))) label(t.x, t.y, t.label, t.muted);
    for (const c of creatures) if (c.label && seen.has(k(c.x, c.y)) && (c.mode === 'still' || visible(c.x, c.y))) label(c.x, c.y, c.awake ? '!' : sleepy ? 'zzz' : 'zz', !c.awake);
    if (dead) { ctx.fillStyle = 'rgba(80,0,0,.35)'; ctx.fillRect(0, 0, innerWidth, innerHeight); }
  }
  function showInventory() {
    const items = [];
    if (inventory.wand) items.push(`f - a wand of death (0:${inventory.wand})`);
    if (inventory.flint) items.push(`c - ${inventory.flint} flint stone${inventory.flint > 1 ? 's' : ''}`);
    inventoryBox.textContent = items.length ? `Inventory: ${items.join(' · ')}` : 'Inventory: empty';
  }

  // --- Messages and actions
  let action = null, prompt = null;  // prompt: what the next direction key does (zap or throw)
  function say(text, button) {
    messageBox.replaceChildren(document.createTextNode(text));
    action = button || null;
    if (button) {
      const b = document.createElement('button');
      b.type = 'button'; b.textContent = button.label;
      b.addEventListener('click', button.run);
      messageBox.append(b);
    }
  }
  function arrive() {
    const t = things.get(k(player.x, player.y));
    const room = roomOf(player.x, player.y);
    if (t?.href) say(t.text, { label: t.button, run: () => { window.location.href = t.href; } });
    else if (t) say(t.text);
    else if (room && room !== lastRoom) say(ROOM_ENTER[room]);
    else if (!room && grid[player.y][player.x] === '#') say('A narrow corridor.');
    else if (action) say('');
    lastRoom = room || lastRoom;
  }
  function die(cause) {
    dead = true; path = []; clearInterval(timer); prompt = null;
    draw();
    say(`You die... ${cause} Do you want your possessions identified?`, { label: 'Try again ▸', run: () => { reset(); look(); showInventory(); draw(); say('You are back at the entrance. The minotaur is asleep again.'); } });
  }
  function bump(x, y) {
    const c = creatureAt(x, y);
    if (c) {
      if (c.name === 'minotaur' && c.awake) { die('killed by a minotaur, just like our agent in 27 games on Pro.'); return; }
      say(c.text); return;
    }
    if (onBoard(x, y)) { say('The scoreboard: Easy 200, Medium 200, Hard 169 and Pro 123 wins out of 200 games per level.'); return; }
    const t = things.get(k(x, y));
    if (t?.fountain) { say(FOUNTAIN[fountainTurn++ % FOUNTAIN.length]); return; }
    if (t) say(t.text);
  }
  function step(dx, dy) {
    if (dead) return false;
    const x = player.x + dx, y = player.y + dy;
    const pet = creatureAt(x, y);
    if (pet?.mode === 'follow' && floor(x, y) && !(dx && dy && (grid[player.y][player.x] === '+' || grid[y][x] === '+'))) {
      // As in NetHack, the player swaps places with the pet.
      [pet.x, pet.y] = [player.x, player.y];
      player = { x, y };
      look(); arrive(); draw();
      if (!things.get(k(x, y))) say('You swap places with your kitten.');
      return true;
    }
    if (creatureAt(x, y) || onBoard(x, y)) { bump(x, y); return false; }
    const t = things.get(k(x, y));
    if (t?.push) {
      const nx = x + dx, ny = y + dy;
      if (free(nx, ny) && !things.get(k(nx, ny))) {
        things.delete(k(x, y)); t.x = nx; t.y = ny; things.set(k(nx, ny), t);
        say('With great effort you move the boulder.');
      } else { say('You try to move the boulder, but in vain.'); return false; }
    } else if (t?.block) { bump(x, y); return false; }
    if (!floor(x, y)) return false;
    if (dx && dy && (grid[player.y][player.x] === '+' || grid[y][x] === '+')) return false;  // no diagonal moves through doorways
    player = { x, y };
    look(); arrive(); draw();
    return true;
  }
  function pickUp() {
    const t = things.get(k(player.x, player.y));
    if (t?.item === 'wand') {
      things.delete(k(player.x, player.y));
      inventory.wand = 7;
      say('f - a wand of death (0:7). Press z and a direction to zap it.');
    } else if (t?.item === 'flint') {
      inventory.flint += 10;
      say('c - 10 flint stones. Press t and a direction to throw one.');
    } else say('There is nothing here to pick up.');
    showInventory(); draw();
  }

  // --- Throwing and zapping
  const anim = (ms, fn) => new Promise(done => { let i = 0; const id = setInterval(() => { if (fn(i++) === false) { clearInterval(id); done(); } }, ms); });
  async function throwStone(dx, dy) {
    inventory.flint--; showInventory();
    let x = player.x, y = player.y;
    say('You throw a flint stone.');
    await anim(45, i => {
      const nx = x + dx, ny = y + dy;
      if (i >= 9 || solid(nx, ny)) { effects = []; draw(); return false; }
      x = nx; y = ny;
      const c = creatureAt(x, y);
      if (c) {
        effects = []; draw();
        if (c.name === 'minotaur') {
          if (!c.awake) { c.awake = true; c.mode = 'chase'; say('The flint stone hits the minotaur. It wakes up! Run, or zap it.'); }
          else say('The flint stone bounces off the minotaur. Flint never killed one.');
        } else if (Math.random() < 0.5) say(`The flint stone misses the ${c.name}.`);
        else if (c.name === 'kitten') say('The flint stone hits the kitten. It gives you a hurt look.');
        else say(`The flint stone hits the ${c.name}. It does not seem to care.`);
        return false;
      }
      effects = [{ x, y, kind: 'stone' }]; draw();
    });
  }
  async function zap(dx, dy) {
    inventory.wand--; showInventory();
    let x = player.x, y = player.y, range = 7 + Math.floor(Math.random() * 7), bounced = false;
    const killed = [];
    effects = [];
    say('You zap the wand of death.');
    await anim(35, () => {
      if (range-- <= 0) return false;
      let nx = x + dx, ny = y + dy;
      if (solid(nx, ny)) {
        // Bounce: reverse the blocked components, as the ray in NetHack does.
        bounced = true;
        if (solid(x + dx, y)) dx = -dx;
        if (solid(x, y + dy)) dy = -dy;
        if (solid(x + dx, y + dy)) { dx = -dx; dy = -dy; }
        nx = x + dx; ny = y + dy;
        range--;
      }
      x = nx; y = ny;
      effects.push({ x, y, kind: 'ray', dx, dy });
      const c = creatureAt(x, y);
      if (c) { creatures = creatures.filter(o => o !== c); killed.push(c.name); }
      if (x === player.x && y === player.y) { range = 0; killed.push('you'); }
      draw();
    });
    await anim(250, i => i < 1);
    effects = []; draw();
    if (killed.includes('you')) { die(`killed by a bouncing death ray${killed.length > 1 ? `, after killing the ${killed.filter(n => n !== 'you').join(' and the ')}` : ''}. Our agent did this 11 times on Pro.`); return; }
    if (killed.includes('minotaur')) say('You kill the minotaur! Welcome to experience level 2. This is what our agent learned to do.');
    else if (killed.includes('kitten')) say('You kill the kitten! You hear the shrieks of anguish. You murderer!');
    else if (killed.length) say(`You kill the ${killed.join(' and the ')}!`);
    else say(bounced ? 'The death ray bounces! Luckily it misses you.' : 'The death ray hits nothing.');
    if (!inventory.wand) say(messageBox.textContent + ' The wand is out of charges.');
  }
  function begin(kind) {
    if (dead) return;
    if (kind === 'zap' && !inventory.wand) { say("You don't have anything to zap. (Pick up the wand first.)"); return; }
    if (kind === 'throw' && !inventory.flint) { say("You don't have anything to throw. (The flint stones are in the hall below.)"); return; }
    prompt = kind;
    say('In what direction? (Esc to cancel)');
  }

  // --- Creatures move on their own.
  let sleepy = true;
  const DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
  function moveCreature(c) {
    const home = roomOf(c.x, c.y);
    if (c.mode === 'chase' || (c.mode === 'follow' && near(c, player) > 2)) {
      const target = route(player.x, player.y, c, true)[0];
      if (target && !(target[0] === player.x && target[1] === player.y) && free(...target)) [c.x, c.y] = target;
      return;
    }
    const options = DIRS.map(([dx, dy]) => [c.x + dx, c.y + dy])
      .filter(([x, y]) => free(x, y) && !(x === player.x && y === player.y) && grid[y][x] === '.' && !things.get(k(x, y))
        && (c.mode === 'follow' || roomOf(x, y) === home));
    if (options.length) [c.x, c.y] = options[Math.floor(Math.random() * options.length)];
  }
  setInterval(() => {
    sleepy = !sleepy;
    if (dead) return;
    for (const c of creatures) {
      if (c.mode === 'still') continue;
      if (c.mode === 'fly') { moveCreature(c); moveCreature(c); }
      else if (c.mode === 'follow' || c.mode === 'chase' || Math.random() < 0.45) moveCreature(c);
      if (c.mode === 'chase' && near(c, player) <= 1) { die('killed by a minotaur, just like our agent in 27 games on Pro.'); return; }
    }
    draw();
  }, 420);

  // --- Walking along a path (click), running (Shift) and the shortest path.
  let path = [], timer = null;
  function route(tx, ty, from = player, throughUnseen = false) {
    const prev = new Map([[k(from.x, from.y), null]]), queue = [[from.x, from.y]];
    while (queue.length) {
      const [x, y] = queue.shift();
      if (x === tx && y === ty) break;
      for (const [dx, dy] of DIRS) {
        const nx = x + dx, ny = y + dy, key = k(nx, ny);
        const goal = nx === tx && ny === ty;
        if (prev.has(key) || (!throughUnseen && !seen.has(key)) || !floor(nx, ny) || onBoard(nx, ny) || things.get(key)?.block) continue;
        if (!goal && creatureAt(nx, ny)) continue;
        if (dx && dy && (grid[y][x] === '+' || grid[ny][nx] === '+')) continue;
        prev.set(key, [x, y]); queue.push([nx, ny]);
      }
    }
    if (!prev.has(k(tx, ty))) return [];
    const out = [];
    for (let p = [tx, ty]; p && !(p[0] === from.x && p[1] === from.y); p = prev.get(k(...p))) out.unshift(p);
    return out;
  }
  function walk(ms = 70) {
    clearInterval(timer);
    timer = setInterval(() => {
      const next = path.shift();
      if (!next || !step(next[0] - player.x, next[1] - player.y)) { path = []; clearInterval(timer); draw(); }
    }, ms);
  }
  function run(dx, dy) {
    // Run until something interesting: a wall, a doorway, an item or a creature next to the player.
    clearInterval(timer);
    timer = setInterval(() => {
      if (!step(dx, dy) || things.get(k(player.x, player.y)) || grid[player.y][player.x] === '+'
          || creatures.some(c => near(c, player) <= 1)) clearInterval(timer);
    }, 40);
  }
  canvas.addEventListener('click', e => {
    if (dead) return;
    const x = Math.floor(e.clientX / size + cam.x), y = Math.floor((e.clientY - TOP) / size + cam.y);
    if (prompt) { const kind = prompt; prompt = null; const d = [Math.sign(x - player.x), Math.sign(y - player.y)]; if (d[0] || d[1]) (kind === 'zap' ? zap : throwStone)(...d); return; }
    if (x === player.x && y === player.y) { action?.run(); return; }
    if (near({ x, y }, player) === 1 && (creatureAt(x, y) || things.get(k(x, y))?.block || onBoard(x, y))) { bump(x, y); return; }
    path = route(x, y);
    walk();
  });
  const KEYS = { arrowleft: [-1, 0], arrowright: [1, 0], arrowup: [0, -1], arrowdown: [0, 1],
    a: [-1, 0], d: [1, 0], w: [0, -1], s: [0, 1], h: [-1, 0], l: [1, 0], k: [0, -1], j: [0, 1],
    y: [-1, -1], u: [1, -1], b: [-1, 1], n: [1, 1] };
  document.addEventListener('keydown', e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const key = e.key.toLowerCase(), move = KEYS[key];
    if (dead) { if (e.key === 'Enter' && action) { e.preventDefault(); action.run(); } return; }
    if (prompt) {
      e.preventDefault();
      const kind = prompt; prompt = null;
      if (move) (kind === 'zap' ? zap : throwStone)(...move);
      else say('Never mind.');
      return;
    }
    if (move) { e.preventDefault(); path = []; clearInterval(timer); if (e.shiftKey) run(...move); else step(...move); }
    else if (e.key === ',') { e.preventDefault(); pickUp(); }
    else if (key === 'z') { e.preventDefault(); begin('zap'); }
    else if (key === 't') { e.preventDefault(); begin('throw'); }
    else if (key === 'f') { e.preventDefault(); toggleFullscreen(); }
    else if (['Enter', '>', ' '].includes(e.key) && action) { e.preventDefault(); action.run(); }
  });

  function toggleFullscreen() {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen?.().catch(() => say('This browser window does not allow full screen; try F11 or the browser menu.'));
  }
  const fullButton = document.querySelector('#fullscreen');
  fullButton.addEventListener('click', () => { toggleFullscreen(); fullButton.blur(); });
  document.addEventListener('fullscreenchange', () => { fullButton.textContent = document.fullscreenElement ? 'Exit full screen (f)' : 'Full screen (f)'; });
  window.addEventListener('resize', resize);
  reset();
  look();
  showInventory();
  say('Welcome to MiniHack: Wand of Death. The staircases lead to the presentations; doorways lead to the rest of the dungeon.');
  resize();
})();
