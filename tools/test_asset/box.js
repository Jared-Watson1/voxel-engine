// The drawing that the tests of the asset pipeline read (D83): a box with one room, a doorway in its
// starboard wall, a window, a crate, a door leaf, a lamp, a dial and a turned panel with a gauge. It stands on its own, with the
// few things a drawing gets from voxel.js. The tests in crates/vx_engine/src/ship/art/tests.rs
// repeat its cells by hand.
'use strict';
const lin = h => Math.pow(h / 255, 2.2);
const id = (hex, o = {}) => ({ c: [1, 3, 5].map(i => lin(parseInt(hex.slice(i, i + 2), 16))), ...o });
class Grid {
  constructor(W, H, D) { this.W = W; this.H = H; this.D = D; this.a = new Uint8Array(W * H * D); this.pal = [null]; }
  id(hex, o) { return this.pal.push(id(hex, o)) - 1; }
  at(x, y, z) { return x + this.W * (y + this.H * z); }
  box(x0, y0, z0, x1, y1, z1, v) { for (let z = z0; z <= z1; z++) for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) this.a[this.at(x, y, z)] = v; }
}
const THINGS = {
  crate() { const g = new Grid(4, 4, 4); g.box(0, 0, 0, 3, 3, 3, g.id('#7a5c33')); g.box(0, 3, 0, 3, 3, 3, g.id('#d08a2e')); return g; },
  panel() { const g = new Grid(4, 2, 1); g.box(0, 0, 0, 3, 1, 0, g.id('#404850')); return g; },
  leaf() { const g = new Grid(2, 6, 4); g.box(0, 0, 0, 1, 5, 3, g.id('#8b8b86')); g.box(0, 3, 1, 0, 3, 1, g.id('#30ff80', { e: 1.5 })); return g; },
};
// Leans the top back by 35 degrees, then turns by 30 to starboard, with a corner at (3, 2, 4).
const LEAN = (() => {
  const [a, b] = [35, 30].map(v => v * Math.PI / 180), [ca, sa, cb, sb] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b)];
  return [cb, 0, -sb, 0, -sa * sb, ca, -sa * cb, 0, ca * sb, sa, ca * cb, 0, 3, 2, 4, 1];
})();
const BOX = {
  at: (x, y, z) => [x + 4.5, y + 1, z],
  build(o = {}) {
    const g = new Grid(9, 6, 10), n = g.a.length;
    const wall = g.id('#808080'), glass = g.id('#a0c0d0', { g: true, al: 102 }), lamp = g.id('#fff0d0', { e: 2, lamp: true }), lining = g.id('#c04020');
    const inner = new Uint8Array(n), in2 = new Uint8Array(n), ghost = new Uint8Array(n);
    g.box(0, 0, 0, 8, 5, 9, wall);
    g.box(1, 1, 1, 6, 4, 8, 0);
    g.box(7, 1, 2, 8, 3, 3, 0);
    g.box(3, 3, 0, 4, 3, 0, glass);
    g.box(3, 5, 4, 3, 5, 5, lamp);
    for (let z = 1; z <= 8; z++) for (let y = 1; y <= 4; y++) for (let x = 1; x <= 6; x++) inner[g.at(x, y, z)] = 1;
    for (let i = 0; i < n; i++) if (g.a[i] === wall) in2[i] = lining;
    ghost[g.at(2, 1, 6)] = 1;
    const props = [
      { g: THINGS.crate(), s: .25, at: [2, 1, 6] },
      { g: THINGS.leaf(), s: .5, at: [o.open ? 9 : 7, 1, 2], grp: 'door' },
      { g: THINGS.panel(), s: .5, at: [0, 0, 0], grp: 'lean' },
    ];
    const lamps = [{ p: [3.5, 4.5, 5], c: [1, .9, .7], k: 2, r: 8 }], low = [{ p: [3.5, 1.5, 8], c: [1, 0, 0], k: .5, r: 4 }];
    const quads = [{ f: 'dial', p: [[2, 3, 1.1], [4, 3, 1.1], [4, 2, 1.1], [2, 2, 1.1]] }];
    // On the front of the panel, a quarter of a cell from its edges.
    const on = (x, y, z) => [0, 1, 2].map(k => LEAN[12 + k] + x * LEAN[k] + y * LEAN[4 + k] + z * LEAN[8 + k]);
    quads.push({ f: 'gauge', p: [on(.25, .75, .51), on(1.75, .75, .51), on(1.75, .25, .51), on(.25, .25, .51)] });
    return { g, inner, in2, ghost, props, lamps, low, quads, groups: { lean: LEAN } };
  },
};
