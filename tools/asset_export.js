// From a designer's drawing to `art.vxm` (D83). Started by tools/asset, with a request on stdin:
// {mockups, folder, recipe, recipe_text, out}, where a file of the recipe that begins with ./ lies
// in `folder`, the asset's own. Writes the art and prints what it holds as JSON; a problem
// goes to stderr in plain words, with exit code 1. Node, no packages.
//
// The layout of art.vxm is read by crates/vx_engine/src/ship/art.rs. Both name FORMAT.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm'), crypto = require('crypto');

const MAGIC = 'VXMODEL\n', FORMAT = 3;
const HULL_VOXEL_M = 0.125;
/// Voxel of a fine part over the hull's, when the drawing does not say: 1/32 m.
const FINE = 0.25;
/// Distance of two sRGB colours that `calm` takes for one.
const NEAR = 30;
/// Greatest glow the engine can hold.
const MAX_GLOW = 3.9;
/// Share of a cell above which a part fills it, as in the drawings' own `put`.
const FILLED = 0.18;
/// What art.rs and build.rs of the engine take at most: cells of all grids together, cells of the
/// box around everything with its empty border, and the edges of a part's voxel in metres.
const MAX_CELLS = 256e6, MAX_EXTENT = 64e6, BORDER = 13, VOXEL_M = [0.002, 4];
const TIMEOUT_MS = 300000;
const DIR = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

class Problem extends Error {}
const fail = text => { throw new Problem(text); };
const notes = [];
const note = text => { if (!notes.includes(text)) notes.push(text); };
const list = names => names.length ? names.join(', ') : 'none';

// ---------- the page that a drawing expects

/// Anything a drawing calls on a canvas or an element does nothing.
function stub(own = {}) {
  return new Proxy(function () {}, {
    get: (t, k) => k in own ? own[k] : k === Symbol.toPrimitive ? () => 0 : k === Symbol.iterator ? undefined : k === 'then' ? undefined : stub(),
    set: (t, k, v) => { own[k] = v; return true; },
    apply: () => stub(), construct: () => stub(),
  });
}

function canvas() {
  const context = stub({
    measureText: () => ({ width: 10 }),
    getImageData: (x, y, w, h) => {
      note('The drawing reads pixels back from a canvas. There is no canvas here, so they are all empty: draw with voxels.');
      return { width: w, height: h, data: new Uint8ClampedArray(4 * w * h) };
    },
  });
  return stub({ width: 0, height: 0, getContext: () => context });
}

function page() {
  let seed = 1;
  const random = () => {
    note('The drawing uses Math.random. Here it gives the same numbers every time, on the page it does not: use rnd.');
    seed = Math.imul(seed, 1664525) + 1013904223 >>> 0;
    return seed / 4294967296;
  };
  const say = (...a) => console.error(...a);
  const world = {
    console: { log: say, warn: say, error: say, info: say, debug: say },
    document: stub({ createElement: canvas, getElementById: () => null, querySelector: () => null, querySelectorAll: () => [] }),
    performance: { now: () => 0 }, devicePixelRatio: 1, OffscreenCanvas: canvas,
    requestAnimationFrame: () => 0, cancelAnimationFrame() {}, setTimeout: () => 0, clearTimeout() {}, setInterval: () => 0, clearInterval() {},
    addEventListener() {}, removeEventListener() {}, postMessage() {}, importScripts() {},
    Image: stub(), Worker: stub(), location: { href: '', search: '', hash: '' }, navigator: { userAgent: '' },
  };
  world.window = world.self = world;
  vm.createContext(world);
  vm.runInContext('Math', world).random = random;
  return world;
}

/// Where in the drawings an error happened, and the code there.
function where(error, sources) {
  const stack = String(error && error.stack || '');
  const at = /([^\s()/\\]+\.js|make|origin|replace|state [^:\n]*):(\d+)(?::(\d+))?/;
  let found = null;
  const own = name => sources.has(name) ? name : `./${name}`;
  for (const line of stack.split('\n')) {
    const m = at.exec(line);
    if (m && (sources.has(own(m[1])) || !m[1].endsWith('.js'))) { found = m; break; }
  }
  if (!found) return '';
  let column = +found[3] || 0;
  if (!column) {
    // A syntax error shows the line with a caret under it.
    const caret = stack.split('\n').find(l => /^\s*\^+\s*$/.test(l));
    column = caret ? caret.indexOf('^') + 1 : 0;
  }
  const code = ((sources.get(own(found[1])) || '').split('\n')[found[2] - 1] || '').slice(Math.max(0, column - 30), column + 50).trim();
  return `${found[1]}, line ${found[2]}${column ? `, column ${column}` : ''}${code ? `, near: ${code}` : ''}`;
}

/// The top level names of a drawing.
const defined = text => [...text.matchAll(/^(?:const|let|var|class|function\*?)\s+([A-Za-z_$][\w$]*)/gm)].map(m => m[1]);

function explain(error, sources, mockups) {
  if (error instanceof Problem) return error.message;
  let text = error && error.message !== undefined ? `${error.name}: ${error.message}` : String(error);
  if (error && error.code === 'ERR_SCRIPT_EXECUTION_TIMEOUT') text = `it ran for more than ${TIMEOUT_MS / 60000} minutes: is there a loop that never ends?`;
  const missing = /(\S+) is not defined$/.exec(text), twice = /Identifier '([^']+)' has already been declared/.exec(text);
  const place = where(error, sources);
  let hint = '';
  if (missing) {
    const files = fs.readdirSync(mockups).filter(f => f.endsWith('.js') && defined(fs.readFileSync(path.join(mockups, f), 'utf8')).includes(missing[1]));
    if (files.some(f => sources.has(f))) hint = `${files.find(f => sources.has(f))} defines ${missing[1]}, but it stands too late in "files".`;
    else if (files.length) hint = `${files.join(' or ')} defines ${missing[1]}: add it to "files", before the file that uses it.`;
    else hint = `No file in ${mockups} defines ${missing[1]} at the start of a line. Is it spelled right?`;
  }
  if (twice) {
    const files = [...sources].filter(([, t]) => defined(t).includes(twice[1])).map(([f]) => f);
    hint = `${files.join(' and ')} define the same name: leave one of them out of "files".`;
  }
  return [text, place && `  at ${place}`, hint && `  ${hint}`].filter(Boolean).join('\n');
}

// ---------- running a drawing

const isGrid = v => !!v && typeof v === 'object' && [v.W, v.H, v.D].every(n => Number.isInteger(n)) && ArrayBuffer.isView(v.a) && Array.isArray(v.pal);

class Drawing {
  constructor(files, sources) {
    this.world = page();
    this.sources = sources;
    /// The name of the kit's function that made a grid. A turned or cut grid keeps its palette, so
    /// the palette carries the name.
    this.kit = new WeakMap();
    for (const f of files) this.run(sources.get(f), f);
    const seen = new Set();
    for (const f of files) for (const n of defined(sources.get(f))) if (n !== 'KIT') this.watch(this.run(`typeof ${n}==='undefined'?undefined:${n}`, f), seen, 3);
  }

  run(code, filename) {
    return new vm.Script(code, { filename }).runInContext(this.world, { timeout: TIMEOUT_MS });
  }

  /// An expression of the recipe.
  value(expression, what, asset) {
    this.world.asset = asset;
    try { return this.run(`(${expression}\n)`, what); } finally { delete this.world.asset; }
  }

  watch(object, seen, depth) {
    if (!object || typeof object !== 'object' || seen.has(object) || !depth || ArrayBuffer.isView(object) || Array.isArray(object)) return;
    seen.add(object);
    const kit = this.kit;
    for (const [name, d] of Object.entries(Object.getOwnPropertyDescriptors(object))) {
      if (!d.writable) continue;
      if (typeof d.value !== 'function') { this.watch(d.value, seen, depth - 1); continue; }
      const made = d.value;
      if (/^class\b/.test(Function.prototype.toString.call(made))) continue;
      const wrapped = function (...a) { const r = made.apply(this, a); if (isGrid(r)) kit.set(r.pal, name); return r; };
      object[name] = Object.assign(wrapped, made);
    }
  }
}

// ---------- what a drawing returned, in one shape

const triple = v => (Array.isArray(v) || ArrayBuffer.isView(v)) && v.length === 3 && Array.from(v).every(Number.isFinite);
const mask = (v, n, name) => {
  if (v === undefined || v === null) return new Uint8Array(n);
  if (!Array.isArray(v) && !ArrayBuffer.isView(v)) fail(`"${name}" of the drawing is not an array.`);
  if (v.length !== n) fail(`"${name}" of the drawing has ${v.length} entries, and "g" has ${n} cells. It needs one per cell.`);
  return Uint8Array.from(v);
};

/// {g: hull grid or null, inner, in2, ghost, props, lamps, low, quads, groups}, in the drawing's cells.
/// `groups` has a matrix for each group of props that is drawn turned.
function bundle(r, kit) {
  const none = { g: null, props: [], lamps: [], low: [], quads: [], groups: {} };
  if (r && typeof r.then === 'function' && !isGrid(r)) fail('The expression gives a promise. The builder has to return the voxels at once, without await.');
  if (isGrid(r)) return { ...none, props: [{ g: r, s: FINE, at: [0, 0, 0] }], lone: true };
  if (Array.isArray(r) && r.length && r.every(p => p && isGrid(p.g))) return { ...none, props: r.map(p => ({ s: FINE, at: [0, 0, 0], ...p })), lone: true };
  if (r && isGrid(r.g) && r.s !== undefined && !r.props) return { ...none, props: [{ at: [0, 0, 0], ...r }], lone: true };
  if (!r || !isGrid(r.g)) {
    const got = r === null || typeof r !== 'object' ? String(r) : `an object with ${list(Object.keys(r).slice(0, 12))}`;
    fail(`"make" has to give {g, inner, in2, props, lamps, low} or one Grid. It gave ${got}.`);
  }
  const n = r.g.W * r.g.H * r.g.D;
  const all = (v, name) => v === undefined || v === null ? [] : Array.isArray(v) ? [...v] : fail(`"${name}" of the drawing is not a list.`);
  const b = {
    g: r.g, inner: mask(r.inner, n, 'inner').map(v => v ? 1 : 0), in2: mask(r.in2, n, 'in2'), ghost: r.ghost ? mask(r.ghost, n, 'ghost') : null,
    props: all(r.props, 'props'), lamps: all(r.lamps, 'lamps'), low: all(r.low, 'low'), quads: all(r.quads, 'quads'),
    groups: Object.fromEntries(Object.entries(r.groups || {}).map(([name, m]) => [name, turnOf(m, name)])),
  };
  if (r.out && isGrid(r.out.g)) {
    // The outside of a station: a second drawing in cells twice as large.
    const k = 2, off = triple(r.outOff) ? r.outOff : [0, 0, 0], place = p => Array.from(p, (v, i) => v * k + off[i]);
    b.props.push({ g: r.out.g, s: k, at: off, name: 'outside', stand: true });
    for (const p of all(r.out.props, 'out.props')) if (!p) fail('"out.props" of the drawing holds an empty entry.'); else b.props.push({ ...p, at: triple(p.at) ? place(p.at) : p.at, s: (p.s || FINE) * k });
    for (const set of ['lamps', 'low']) for (const l of lampsOf(all(r.out[set], `out.${set}`), `out.${set}`)) b[set].push({ ...l, p: place(l.p), r: l.r * k });
  }
  if (r.ships && r.ships.length) note(`${r.ships.length} ship(s) that stand in the drawing are left out: each is an asset of its own.`);
  return b;
}

// ---------- parts that do not lie along the axes

/// How far a matrix of single precision may be off a pure turn.
const TURN_SLACK = 1e-4;

/// {x, y, z, d, q} of a 4 x 4 matrix, column by column as WebGL takes it: where the three axes
/// point, the shift, and the turn as a quaternion.
function turnOf(m, name) {
  if (!m || m.length !== 16 || !Array.from(m).every(Number.isFinite)) fail(`groups["${name}"] of the drawing has to be 16 numbers, a matrix column by column.`);
  const [x, y, z, d] = [0, 4, 8, 12].map(i => Array.from(m.slice(i, i + 3)));
  const dot = (a, b) => a.reduce((n, v, k) => n + v * b[k], 0), cross = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
  const off = [dot(x, x) - 1, dot(y, y) - 1, dot(x, y), ...cross.map((v, k) => v - z[k]), m[3], m[7], m[11], m[15] - 1];
  if (off.some(v => Math.abs(v) > TURN_SLACK)) fail(`groups["${name}"] of the drawing does more than turn and shift: a part cannot be scaled, sheared or mirrored.`);
  // From the largest of the four parts, so that no small number is divided by.
  const parts = [1 + x[0] - y[1] - z[2], 1 - x[0] + y[1] - z[2], 1 - x[0] - y[1] + z[2], 1 + x[0] + y[1] + z[2]];
  const i = parts.indexOf(Math.max(...parts)), [a, b, c] = [y[2] - z[1], z[0] - x[2], x[1] - y[0]], [e, f, g] = [x[1] + y[0], z[0] + x[2], y[2] + z[1]];
  const q = [[parts[0], e, f, a], [e, parts[1], g, b], [f, g, parts[2], c], [a, b, c, parts[3]]][i], length = Math.hypot(...q);
  return { x, y, z, d, q: q.map(v => v / length) };
}

/// Where a turned group has a point of its own, `p` itself without a turn.
const turned = (t, p) => t ? t.d.map((v, k) => v + t.x[k] * p[0] + t.y[k] * p[1] + t.z[k] * p[2]) : p;

/// The box around a part of `size` cells with its first corner at `at`, as it stands.
function around(p, at, size) {
  const corners = [0, 1, 2, 3, 4, 5, 6, 7].map(i => turned(p.turn, at.map((v, k) => v + (i >> k & 1) * size[k] * p.s)));
  return { low: [0, 1, 2].map(k => Math.min(...corners.map(c => c[k]))), high: [0, 1, 2].map(k => Math.max(...corners.map(c => c[k]))) };
}

// ---------- grids as the engine holds them

const code = c => Math.max(0, Math.min(255, Math.round(255 * Math.pow(Math.max(0, c), 1 / 2.2))));

/// A colour of the drawing: {kind, rgb, value}; null for a hidden one.
function paint(m, place, inHull) {
  if (!m || !triple(m.c)) fail(`${place}: a colour is not made with id('#rrggbb', {...}).`);
  if (m.hid) return null;
  const rgb = Array.from(m.c, code);
  if (m.g && m.al !== undefined && !(m.al >= 0 && m.al <= 255)) fail(`${place}: a glass has al: ${m.al}. It has to be a number from 0 (clear) to 255 (opaque).`);
  if (m.g) return { kind: 1, rgb, value: Math.min(1, (m.al || (inHull ? 150 : 110)) / 255) };
  if (m.e) {
    if (!(m.e > 0 && Number.isFinite(m.e))) fail(`${place}: a colour has e: ${m.e}. It has to be a number over 0.`);
    if (m.e > MAX_GLOW) note(`${place}: a glow of ${m.e} is taken as ${MAX_GLOW}, the most the engine holds.`);
    return { kind: m.lamp ? 3 : 2, rgb, value: Math.min(MAX_GLOW, m.e) };
  }
  return { kind: 0, rgb, value: 0 };
}

const PAINT_LIMIT = 'A grid holds 255 colours at most. Round computed colours to fewer steps, or split the part.';

/// The grid cut to what is in it, with one entry per colour used. `also` are masks of the same size
/// whose cells count as filled, `inside` a second set of cells that names the same colours.
function pack(g, place, inHull = false, also = [], inside = null) {
  const { W, H, D } = g, a = g.a;
  if (!(W > 0 && H > 0 && D > 0) || a.length !== W * H * D) fail(`${place}: the grid's size ${W} x ${H} x ${D} is not that of its cells.`);
  if (g.pal.length > 256) fail(`${place} has ${g.pal.length - 1} colours. ${PAINT_LIMIT}`);
  const paints = [], of = new Map(), to = new Int16Array(256).fill(-1);
  let hidden = 0;
  const colour = v => {
    if (!v) return 0;
    if (to[v] >= 0) return to[v];
    if (v >= g.pal.length) fail(`${place}: a cell holds colour ${v}, and there are ${g.pal.length - 1}. Was it set with a colour of another grid?`);
    const p = paint(g.pal[v], place, inHull);
    if (!p) return to[v] = 0;
    const key = JSON.stringify(p);
    if (!of.has(key)) { paints.push(p); of.set(key, paints.length); }
    return to[v] = of.get(key);
  };
  const low = [W, H, D], high = [-1, -1, -1];
  const cells = new Uint8Array(a.length), inner = inside && new Uint8Array(a.length);
  for (let z = 0, i = 0; z < D; z++) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++, i++) {
    cells[i] = colour(a[i]);
    if (a[i] && !cells[i]) hidden++;
    if (inside && cells[i]) inner[i] = colour(inside[i]);
    if (!cells[i] && !also.some(m => m[i])) continue;
    if (x < low[0]) low[0] = x; if (y < low[1]) low[1] = y; if (z < low[2]) low[2] = z;
    if (x > high[0]) high[0] = x; if (y > high[1]) high[1] = y; if (z > high[2]) high[2] = z;
  }
  if (hidden) note(`${place}: ${hidden} hidden cells (hid) are left out, so nothing closes the opening there.`);
  if (high[0] < 0) return null;
  const size = high.map((h, k) => h - low[k] + 1);
  const cut = v => {
    const out = new Uint8Array(size[0] * size[1] * size[2]);
    for (let z = 0, o = 0; z < size[2]; z++) for (let y = 0; y < size[1]; y++, o += size[0]) {
      const from = low[0] + W * (low[1] + y + H * (low[2] + z));
      out.set(v.subarray(from, from + size[0]), o);
    }
    return out;
  };
  return { size, low, paints, cells: cut(cells), inside: inner && cut(inner), masks: also.map(cut) };
}

/// Colours that are nearly the same become the one that is used most.
function calm(grid, near) {
  const count = new Array(grid.paints.length + 1).fill(0);
  for (const v of grid.cells) count[v]++;
  for (const v of grid.inside || []) count[v]++;
  const order = grid.paints.map((_, i) => i + 1).sort((a, b) => count[b] - count[a] || a - b), kept = [], to = new Uint8Array(256);
  for (const i of order) {
    const p = grid.paints[i - 1];
    let best = null, least = near;
    for (const k of kept) {
      const q = grid.paints[k - 1], d = Math.hypot(...p.rgb.map((v, j) => v - q.rgb[j]));
      if (p.kind === q.kind && d <= least) { best = k; least = d; }
    }
    if (best) to[i] = kept.indexOf(best) + 1; else { kept.push(i); to[i] = kept.length; }
  }
  const turn = v => v.map(c => to[c]);
  return { ...grid, paints: kept.map(i => grid.paints[i - 1]), cells: turn(grid.cells), inside: grid.inside && turn(grid.inside) };
}

// ---------- parts with names and places

const matches = (pattern, p) => {
  const r = new RegExp('^' + String(pattern).replace(/[.+?^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*') + '$');
  return r.test(p.name) || (p.group !== '' && r.test(p.group));
};

const PROP_KEYS = ['g', 's', 'at', 'name', 'grp', 'stand', 'shell'];

/// `base`, or with the first number that is free.
function free(base, taken) {
  let name = base;
  for (let n = 2; taken.has(name); n++) name = `${base} ${n}`;
  taken.add(name);
  return name;
}

/// The parts of a bundle: [{name, group, turn, g, s, at, solid, shell}], `at` before the turn. A
/// shell is the outside of a ship much larger than its rooms, in coarser voxels: only seen.
function parts(b, kit) {
  const taken = new Set();
  for (const name in b.groups) if (!b.props.some(p => p && p.grp === name)) note(`groups["${name}"] turns nothing: no part has it as "grp".`);
  return b.props.map((p, i) => {
    if (!p || !isGrid(p.g)) fail(`props[${i}] of the drawing has no grid "g".`);
    if (p.shell && p.grp) fail(`props[${i}] of the drawing is a shell with a "grp": a shell cannot move.`);
    const group = String(p.grp || ''), base = String(p.name || kit.get(p.g.pal) || group || 'part'), name = free(base, taken), s = p.s === undefined ? FINE : p.s;
    if (!triple(p.at)) fail(`Part "${name}" has the place "at": ${JSON.stringify(p.at)}. It has to be three numbers.`);
    if (!(s > 0 && Number.isFinite(s))) fail(`Part "${name}" has the voxel size "s": ${s}. It has to be over 0.`);
    if (s * HULL_VOXEL_M < VOXEL_M[0] || s * HULL_VOXEL_M > VOXEL_M[1]) fail(`Part "${name}" has voxels of ${s * HULL_VOXEL_M} m ("s": ${s}, times ${HULL_VOXEL_M} m). The engine takes ${VOXEL_M[0]} to ${VOXEL_M[1]} m.`);
    for (const k in p) if (!PROP_KEYS.includes(k)) note(`Part "${name}": "${k}" is not known and does nothing.${/^(r[xyz]?|rot.*|turn|angle|yaw)$/i.test(k) ? ' To turn a part, turn its grid with KIT.turn(grid, quarters), or by any angle give its "grp" a matrix in "groups".' : ''}`);
    return { name, group, turn: Object.hasOwn(b.groups, group) ? b.groups[group] : undefined, g: p.g, s, at: Array.from(p.at), shell: !!p.shell, solid: !p.shell && (!!p.stand || group !== '' || stands(p, s, b)) };
  });
}

/// Whether the drawing lets a part stand in the way: its cells are in `ghost`. What moves is never
/// in there, because the drawing's cells do not follow it.
function stands(p, s, b) {
  if (!b.ghost) return true;
  const { W, H, D } = b.g, g = p.g, count = new Map();
  for (let z = 0, i = 0; z < g.D; z++) for (let y = 0; y < g.H; y++) for (let x = 0; x < g.W; x++, i++) {
    const m = g.a[i] && g.pal[g.a[i]];
    if (!m || m.g) continue;
    const X = Math.floor(p.at[0] + (x + .5) * s), Y = Math.floor(p.at[1] + (y + .5) * s), Z = Math.floor(p.at[2] + (z + .5) * s);
    if (X < 0 || Y < 0 || Z < 0 || X >= W || Y >= H || Z >= D) continue;
    const c = X + W * (Y + H * Z);
    count.set(c, (count.get(c) || 0) + 1);
  }
  let filled = 0;
  for (const [c, n] of count) if (n > FILLED / (s * s * s) && !b.g.a[c]) { if (!b.ghost[c]) return false; filled++; }
  return filled > 0;
}

/// Stops before anything is made of a drawing that the engine cannot hold.
function checkSize(b, all) {
  // A shell has a lattice of its own.
  const boxes = all.filter(p => !p.shell).map(p => ({ name: `Part "${p.name}"`, ...around(p, p.at, [p.g.W, p.g.H, p.g.D]) }));
  if (!b.lone) boxes.push({ name: 'The hull', low: [0, 0, 0], high: [b.g.W, b.g.H, b.g.D] });
  if (!boxes.length) return;
  const room = of => [0, 1, 2].reduce((n, k) => n * (Math.ceil(Math.max(...of.map(q => q.high[k])) - Math.min(...of.map(q => q.low[k]))) + 2 * BORDER), 1);
  if (room(boxes) > MAX_EXTENT) {
    // The part without which the rest takes least room is the one that lies apart.
    let worst = null, least = Infinity;
    if (boxes.length > 1) for (const q of b.lone ? boxes : boxes.slice(0, -1)) { const n = room(boxes.filter(o => o !== q)); if (n < least) { least = n; worst = q; } }
    const at = worst && worst.low.map(v => +v.toFixed(1)).join(', ');
    fail(worst && least <= MAX_EXTENT ? `${worst.name} lies too far from the rest, at (${at}) in cells of ${HULL_VOXEL_M} m. Check its "at", or make it an asset of its own.`
      : `The drawing is too large: the box around it has ${Math.round(room(boxes) / 1e6)} million cells of ${HULL_VOXEL_M} m, and the engine takes ${MAX_EXTENT / 1e6} million. Split it into several assets.`);
  }
  const cells = g => g.W * g.H * g.D, sum = all.reduce((n, p) => n + 2 * cells(p.g), 3 * (b.lone ? room(boxes) : cells(b.g)));
  if (sum > MAX_CELLS) {
    const most = all.reduce((m, p) => cells(p.g) > cells(m.g) ? p : m, all[0]);
    fail(`The parts have too many voxels for the engine${most ? `, the most are in "${most.name}": ${most.g.W} x ${most.g.H} x ${most.g.D}` : ''}. Draw with larger voxels ("s"), or split the asset.`);
  }
}

/// A box of hull cells as a part, in halves of a cell where it borders a room, so that it keeps
/// its colours on both sides.
function cutOut(b, low, high) {
  const { W, H, D } = b.g, size = low.map((l, k) => high[k] - l + 1);
  const at = (x, y, z) => x < 0 || y < 0 || z < 0 || x >= W || y >= H || z >= D ? -1 : x + W * (y + H * z);
  const g = { W: size[0] * 2, H: size[1] * 2, D: size[2] * 2, pal: b.g.pal, a: new Uint8Array(size[0] * size[1] * size[2] * 8) };
  for (let z = 0; z < g.D; z++) for (let y = 0; y < g.H; y++) for (let x = 0; x < g.W; x++) {
    const half = [x, y, z], c = half.map((v, k) => low[k] + (v >> 1)), i = at(...c);
    if (i < 0 || !b.g.a[i]) continue;
    const inside = b.in2[i] && half.some((v, k) => { const q = [...c]; q[k] += v & 1 ? 1 : -1; const n = at(...q); return n >= 0 && b.inner[n] && !b.g.a[n]; });
    g.a[x + g.W * (y + g.H * z)] = inside ? b.in2[i] : b.g.a[i];
  }
  return g;
}

function originOf(drawing, recipe, result, b) {
  const make = recipe.make;
  if (recipe.origin === undefined) {
    // The builder's own frame, if it tells one; else the middle of the footprint, on the ground.
    const name = /^\s*([A-Za-z_$][\w$]*)\s*\./.exec(make);
    for (const e of [name && `${name[1]}.at(0,0,0)`, 'asset.toRoom(0,0,0)']) {
      if (!e) continue;
      try { if (triple(drawing.value(e, 'origin', result))) { recipe.origin = e; break; } } catch { /* the drawing has no such function */ }
    }
    if (recipe.origin === undefined || b.lone) recipe.origin = 'bottom';
  }
  if (recipe.origin === 'bottom') {
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    const add = (g, s, at, place) => { const p = pack(g, place); if (p) for (let k = 0; k < 3; k++) { low[k] = Math.min(low[k], at[k] + p.low[k] * s); high[k] = Math.max(high[k], at[k] + (p.low[k] + p.size[k]) * s); } };
    if (b.g) add(b.g, 1, [0, 0, 0], 'The hull'); else for (const p of b.props) add(p.g, p.s, p.at, 'The part');
    if (low[0] === Infinity) fail('The drawing is empty.');
    return [(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2];
  }
  const o = typeof recipe.origin === 'string' ? drawing.value(recipe.origin, 'origin', result) : recipe.origin;
  if (!triple(o)) fail(`"origin" has to be "bottom", three numbers in the grid's cells, or an expression that gives them. It gave ${JSON.stringify(o)}.`);
  return Array.from(o);
}

// ---------- the recipe

const KEYS = ['files', 'make', 'states', 'origin', 'voxel', 'take', 'drop', 'replace', 'calm'];

function checkRecipe(r) {
  for (const k in r) if (!KEYS.includes(k)) fail(`recipe.json: "${k}" is not known. It can hold ${KEYS.join(', ')}.`);
  if (!Array.isArray(r.files) || !r.files.length || !r.files.every(f => typeof f === 'string')) fail('recipe.json: "files" has to be a list of the drawing\'s files, in the order a page loads them.');
  if (typeof r.make !== 'string' || !r.make.trim()) fail('recipe.json: "make" has to be the expression that builds the asset, such as "HAULER.build({})".');
  const object = v => v && typeof v === 'object' && !Array.isArray(v);
  for (const k of ['states', 'replace']) if (r[k] !== undefined && !(object(r[k]) && Object.values(r[k]).every(v => typeof v === 'string'))) fail(`recipe.json: "${k}" has to be {"name": "expression"}.`);
  for (const k of ['take', 'drop']) if (r[k] !== undefined && !Array.isArray(r[k])) fail(`recipe.json: "${k}" has to be a list.`);
  if (r.calm !== undefined && !Array.isArray(r.calm) && !(object(r.calm) && Object.values(r.calm).every(v => v >= 0))) fail('recipe.json: "calm" has to be ["part"] or {"part": distance}.');
  if (r.voxel !== undefined && !(r.voxel > 0)) fail('recipe.json: "voxel" has to be the edge of a lone part\'s voxel over 0.125 m, such as 0.25.');
}

/// Where a file of the recipe lies.
const placeOf = (f, mockups, folder) => f.startsWith('./') ? path.join(folder, f) : path.join(mockups, f);

function sourcesOf(mockups, folder, files) {
  const sources = new Map();
  for (const f of files) {
    if (!f.endsWith('.js')) fail(`"${f}" cannot be loaded, only .js files can: move the builder out of the page into one.`);
    if (path.isAbsolute(f) || f.split(/[\\/]/).includes('..')) fail(`"${f}" has to lie in ${mockups}, or beside the recipe as ./${path.basename(f)}.`);
    try { sources.set(f, fs.readFileSync(placeOf(f, mockups, folder), 'utf8')); } catch (e) {
      if (f.startsWith('./')) fail(`${f} is not beside the recipe, in ${folder}.`);
      const there = fs.readdirSync(mockups).filter(n => n.endsWith('.js'));
      fail(`${f} is not in ${mockups}. There are: ${list(there)}.`);
    }
  }
  return sources;
}

/// Written the same way in tools/asset, which finds out with it whether a drawing has changed.
function sourceHash(recipeText, sources) {
  const h = crypto.createHash('sha256');
  for (const [name, text] of [['recipe.json', recipeText], ...sources]) { const b = Buffer.from(text); h.update(`${name}\0${b.length}\0`); h.update(b); }
  return h.digest();
}

// ---------- the file

class Writer {
  constructor() { this.parts = []; }
  bytes(b) { this.parts.push(Buffer.from(b)); }
  uint(n) { const out = []; do { out.push(n % 128 + (n > 127 ? 128 : 0)); n = Math.floor(n / 128); } while (n); this.bytes(out); }
  text(s) { const b = Buffer.from(s); this.uint(b.length); this.bytes(b); }
  real(v) { const b = Buffer.alloc(8); b.writeDoubleLE(v); this.bytes(b); }
  reals(v) { for (const x of v) this.real(x); }

  /// Codes of `n * 4 + kind`: 0 a run of the byte that follows, 1 as the row before, 2 as the layer
  /// before, 3 bytes as they are.
  cells(cells, size) {
    const rows = [size[0], size[0] * size[1]];
    let plain = 0;
    const flush = end => { if (end > plain) { this.uint((end - plain) * 4 + 3); this.bytes(cells.subarray(plain, end)); } };
    for (let i = 0; i < cells.length;) {
      let run = 1;
      while (i + run < cells.length && cells[i + run] === cells[i]) run++;
      let best = run, kind = 0;
      rows.forEach((d, k) => { let n = 0; if (i >= d) while (i + n < cells.length && cells[i + n] === cells[i + n - d]) n++; if (n && n >= best) { best = n; kind = k + 1; } });
      if (best < 3) { i += best; continue; }
      flush(i);
      this.uint(best * 4 + kind);
      if (!kind) this.bytes([cells[i]]);
      plain = i += best;
    }
    flush(cells.length);
  }

  grid(g) {
    for (const s of g.size) this.uint(s);
    this.uint(g.paints.length);
    for (const p of g.paints) { this.bytes([p.kind, ...p.rgb]); this.real(p.value); }
    this.cells(g.cells, g.size);
  }
}

function lampsOf(set, name) {
  return set.map((l, i) => {
    if (!l || !triple(l.p) || !triple(l.c) || !Number.isFinite(l.k) || !(l.r > 0 && l.r < Infinity)) fail(`${name}[${i}] of the drawing has to be {p: [x, y, z], c: [r, g, b], k: strength, r: reach}.`);
    return l;
  });
}

function build(request) {
  const { mockups, folder, recipe, out } = request;
  checkRecipe(recipe);
  const sources = sourcesOf(mockups, folder, recipe.files);
  try {
    const drawing = new Drawing(recipe.files, sources);
    const read = (expression, what) => {
      const result = drawing.value(expression, what), b = bundle(result, drawing.kit);
      if (b.lone && recipe.voxel) for (const p of b.props) p.s = recipe.voxel;
      return { b, origin: originOf(drawing, recipe, result, b), parts: parts(b, drawing.kit) };
    };
    const main = read(recipe.make, 'make');
    // Named states are read only for what `take` wants of them.
    const wanted = new Set((recipe.take || []).map(t => t && t.state).filter(s => s !== undefined)), states = {};
    for (const [name, expression] of Object.entries(recipe.states || {})) if (wanted.has(name)) states[name] = read(expression, `state ${name}`);
    let all = main.parts;
    const b = main.b, origin = main.origin;
    const known = list_ => list([...new Set(list_.flatMap(p => p.group ? [p.name, p.group] : [p.name]))]);
    const find = (pattern, from, key) => { const r = from.filter(p => matches(pattern, p)); return r.length ? r : fail(`recipe.json, "${key}": no part or group is called "${pattern}". There are: ${known(from)}.`); };

    if (b.lone) {
      // An empty hull of whole cells around it.
      b.g = { W: 1, H: 1, D: 1, a: new Uint8Array(1), pal: [null] };
      b.inner = b.in2 = new Uint8Array(1);
    } else { b.g = { W: b.g.W, H: b.g.H, D: b.g.D, pal: b.g.pal, a: Uint8Array.from(b.g.a) }; }

    const extra = [];
    (recipe.take || []).forEach((t, i) => {
      const key = `take[${i}]`;
      if (!t || typeof t !== 'object' || typeof t.name !== 'string' || !t.name || (t.part === undefined) === (t.cells === undefined)) fail(`recipe.json, "${key}": it needs a "name", and either "part" or "cells": [x0, y0, z0, x1, y1, z1].`);
      for (const k in t) if (!['name', 'group', 'state', 'part', 'cells'].includes(k)) fail(`recipe.json, "${key}": "${k}" is not known.`);
      const from = t.state === undefined ? main : states[t.state] || fail(`recipe.json, "${key}": there is no state "${t.state}". There are: ${list(Object.keys(recipe.states || {}))}.`);
      const shift = origin.map((v, k) => v - from.origin[k]), group = t.group === undefined ? t.name : String(t.group);
      if (t.part !== undefined) {
        if (from === main) fail(`recipe.json, "${key}": "part" is there to take it from another state, so it needs a "state".`);
        const got = find(t.part, from.parts, key);
        got.forEach((p, n) => extra.push({ ...p, name: got.length > 1 ? `${t.name} ${n + 1}` : t.name, group, solid: !p.shell, at: p.at.map((v, k) => v + shift[k]) }));
        return;
      }
      if (!Array.isArray(t.cells) || t.cells.length !== 6 || !t.cells.every(Number.isInteger)) fail(`recipe.json, "${key}": "cells" has to be six whole numbers, as in the drawing's box(x0, y0, z0, x1, y1, z1).`);
      if (!from.b.g) fail(`recipe.json, "${key}": the drawing has no hull to take cells from.`);
      const base = from.origin.map(Math.floor), low = [0, 1, 2].map(k => base[k] + Math.min(t.cells[k], t.cells[k + 3])), high = [0, 1, 2].map(k => base[k] + Math.max(t.cells[k], t.cells[k + 3]));
      for (let k = 0; k < 3; k++) { low[k] = Math.max(low[k], 0); high[k] = Math.min(high[k], [from.b.g.W, from.b.g.H, from.b.g.D][k] - 1); }
      if (low.some((v, k) => v > high[k])) fail(`recipe.json, "${key}": the box lies outside of the drawing.`);
      const g = cutOut(from.b, low, high);
      if (!g.a.some(v => v)) fail(`recipe.json, "${key}": the hull is empty there.`);
      extra.push({ name: t.name, group, g, s: .5, at: low.map((v, k) => v + shift[k]), solid: true });
      if (from !== main) return;
      const { W, H, D } = b.g, box = [];
      for (let z = Math.max(0, low[2]); z <= Math.min(D - 1, high[2]); z++) for (let y = Math.max(0, low[1]); y <= Math.min(H - 1, high[1]); y++) for (let x = Math.max(0, low[0]); x <= Math.min(W - 1, high[0]); x++) box.push([x, y, z]);
      const inRoom = box.some(c => DIR.some(d => { const q = c.map((v, k) => v + d[k]); return q[0] >= 0 && q[1] >= 0 && q[2] >= 0 && q[0] < W && q[1] < H && q[2] < D && b.inner[q[0] + W * (q[1] + H * q[2])]; }));
      for (const [x, y, z] of box) { const c = x + W * (y + H * z); if (b.g.a[c]) { b.g.a[c] = 0; b.inner[c] = inRoom ? 1 : 0; } }
    });
    for (const pattern of recipe.drop || []) { const gone = new Set(find(pattern, all, 'drop')); all = all.filter(p => !gone.has(p)); }
    for (const [pattern, expression] of Object.entries(recipe.replace || {})) for (const p of find(pattern, all, 'replace')) {
      const r = drawing.value(expression, 'replace'), g = isGrid(r) ? r : r && r.g;
      if (!isGrid(g)) fail(`recipe.json, "replace": the expression for "${pattern}" does not give a Grid or {g, s, at}.`);
      p.g = g;
      if (!isGrid(r)) { if (r.s) p.s = r.s; if (triple(r.at)) p.at = p.at.map((v, k) => v + r.at[k]); }
    }
    const names = new Set(all.map(p => p.name));
    for (const p of extra) { if (names.has(p.name)) fail(`recipe.json, "take": there is a part "${p.name}" already, give it another name.`); names.add(p.name); }

    all = [...all, ...extra];
    checkSize(b, all);

    const softer = Array.isArray(recipe.calm) ? recipe.calm.map(c => [c, NEAR]) : Object.entries(recipe.calm || {});
    const nearOf = p => { let near = null; for (const [c, d] of softer) if (p === 'hull' ? c === 'hull' : matches(c, p)) near = d; return near; };
    for (const [c] of softer) if (c !== 'hull') find(c, all, 'calm');

    let hull = pack(b.g, 'The hull', true, [b.inner], b.in2);
    if (hull && nearOf('hull') !== null) hull = calm(hull, nearOf('hull'));
    const packed = [];
    for (const p of all) {
      let g = pack(p.g, `Part "${p.name}"`);
      if (!g) { note(`Part "${p.name}" is empty and is left out.`); continue; }
      if (nearOf(p) !== null) g = calm(g, nearOf(p));
      packed.push({ ...p, grid: g, at: p.at.map((v, k) => v + g.low[k] * p.s) });
    }
    if (!hull) {
      if (!packed.length) fail('The drawing is empty.');
      if (!b.lone) note('The hull is empty: only the parts are there.');
      const boxes = packed.map(p => around(p, p.at, p.grid.size));
      const low = [0, 1, 2].map(k => Math.floor(Math.min(...boxes.map(q => q.low[k])))), high = [0, 1, 2].map(k => Math.ceil(Math.max(...boxes.map(q => q.high[k]))));
      const size = high.map((h, k) => h - low[k]), empty = new Uint8Array(size[0] * size[1] * size[2]);
      hull = { size, low, paints: [], cells: empty, inside: empty, masks: [empty] };
    }

    // Everything counts from the corner of the hull that is kept.
    const local = p => Array.from(p, (v, k) => v - hull.low[k]);
    const w = new Writer();
    w.bytes(MAGIC);
    w.uint(FORMAT);
    w.bytes(sourceHash(request.recipe_text, sources));
    w.real(HULL_VOXEL_M);
    w.reals(local(origin));
    w.grid(hull);
    w.cells(hull.masks[0], hull.size);
    w.cells(hull.inside, hull.size);
    const grids = new Map();
    for (const p of packed) { const g = new Writer(); g.grid(p.grid); const bytes = Buffer.concat(g.parts), key = bytes.toString('latin1'); if (!grids.has(key)) grids.set(key, { i: grids.size, bytes }); p.index = grids.get(key).i; }
    w.uint(grids.size);
    for (const g of grids.values()) w.bytes(g.bytes);
    w.uint(packed.length);
    for (const p of packed) {
      w.text(p.name); w.text(p.group); w.uint(p.index); w.uint((p.solid ? 1 : 0) + (p.shell ? 2 : 0)); w.real(p.s); w.reals(local(p.at));
      // The shift between places that both count from the kept corner.
      w.uint(p.turn ? 1 : 0);
      if (p.turn) { w.reals(p.turn.q); w.reals(local(turned(p.turn, hull.low))); }
    }
    for (const [set, name] of [[b.lamps, 'lamps'], [b.low, 'low']]) {
      w.uint(set.length);
      for (const l of lampsOf(set, name)) { w.reals(local(l.p)); w.reals(l.c); w.real(l.k); w.real(l.r); }
    }
    // Lower left, lower right, upper right, upper left; the drawings begin at the upper left.
    const screens = [], count = new Map();
    for (const q of b.quads) if (q && Array.isArray(q.p) && q.p.length === 4 && q.p.every(triple)) {
      const base = String(q.f || 'screen'), n = (count.get(base) || 0) + 1;
      count.set(base, n);
      screens.push({ name: n > 1 ? `${base} ${n}` : base, corners: [3, 2, 1, 0].map(i => q.p[i]) });
    }
    w.uint(screens.length);
    for (const s of screens) { w.text(s.name); for (const c of s.corners) w.reals(local(c)); }
    const bytes = Buffer.concat(w.parts);
    if (out) { const temporary = `${out}.new`; fs.writeFileSync(temporary, bytes); fs.renameSync(temporary, out); }
    return {
      origin: recipe.origin, size: hull.size, bytes: bytes.length, notes,
      parts: packed.map(p => ({ name: p.name, group: p.group, solid: p.solid, size: p.grid.size.map(n => n * p.s * HULL_VOXEL_M), at: turned(p.turn, p.at).map((v, k) => v - origin[k]) })), lamps: b.lamps.length, low: b.low.length, screens: screens.map(s => s.name),
    };
  } catch (e) { throw new Problem(explain(e, sources, mockups)); }
}

// Page code may start work that fails here, such as loading a picture. The voxels do not wait for it.
process.on('unhandledRejection', e => console.error(`something in its page code failed later on and is ignored: ${e && e.message || e}`));
try {
  console.log(JSON.stringify(build(JSON.parse(fs.readFileSync(0, 'utf8')))));
} catch (e) {
  console.error(e instanceof Problem ? e.message : e.stack);
  process.exitCode = 1;
}
