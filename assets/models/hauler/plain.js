// What the engine needs of the hauler beyond its drawing (D83): plainer shapes for the three
// costliest parts, the shutter under the turret as a part of its own, the levers of the cockpit as
// parts, and small repairs. The rest of the ship is hauler5.js as it was drawn, with the low panel
// of cockpit5.js (D100).
'use strict';
const PLAIN = (() => {
  const { C, grid, turn } = KIT, H = HAULER;
  const at = (x, y, z) => [H.CX + x, H.Y0 + y, H.Z0 + z];
  const index = (g, x, y, z) => { const p = at(x, y, z); return p[0] + g.W * (p[1] + g.H * p[2]); };
  const colour = (g, hex, more) => g.id(C[hex] || hex, more);

  /// The turret in voxels of 0.075 m: the outline, belt, hatch and window of the kit's, with a
  /// square chamber in it.
  function ball() {
    const g = grid(28, 28, 28, (q, id, b) => {
      const plate = id('#8d8f90'), rib = id('#5d6063'), glass = id('glass', { g: 1 }), belt = id('orange'), top = id('steel2');
      for (let z = 0; z < 28; z++) for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
        const X = x - 13.5, Y = y - 13.5, Z = z - 13.5, r = Math.hypot(X, Y, Z);
        if (r > 13.95 || Math.max(Math.abs(X), Math.abs(Y), Math.abs(Z)) < 7.5) continue;
        const ring = Math.acos(Math.max(-1, Math.min(1, (-Z * .86 - Y * .5) / r)));
        let v = plate;
        if (ring < .95) v = ring > .82 || Math.abs(X) < 1 ? rib : glass;
        else if (Math.abs(Y) < 1) v = belt;
        else if (Y > 11.3 && Math.hypot(X, Z) < 6) v = top;
        q.set(x, y, z, v);
      }
      b(10, 7, 14, 17, 7, 20, id('leather'));
      b(10, 8, 19, 17, 17, 20, id('leather'));
      b(11, 9, 8, 16, 12, 8, id('#292b2f'));
      b(12, 10, 9, 15, 11, 9, id('#ffb545', { e: 1.1 }));
    });
    return { g, s: .6, at: [.1, .1, .1] };
  }

  /// The reactor at 1/16 m, across the room as in the drawing.
  function drum() {
    const g = grid(23, 25, 28, (q, id, b) => {
      const shell = id('steel'), dark = id('dark'), ring = id('orange'), brass = id('brass'), glow = id('#ffa040', { e: 1.7 });
      b(2, 0, 2, 20, 3, 25, dark);
      for (let z = 0; z < 28; z++) for (let y = 0; y < 23; y++) for (let x = 0; x < 23; x++) {
        const X = x - 11, Y = y - 11, r = Math.hypot(X, Y), end = z === 0 || z === 27, rib = !end && z % 9 < 2;
        if (r > (rib ? 11.4 : 10.5)) continue;
        let v = rib ? dark : shell;
        if (end) v = r > 9 ? ring : r > 2.5 && r < 6.6 && X && Y ? glow : dark;
        else if (!rib && Y > 6 && Math.abs(X) < 7 && X) v = glow;
        else if (!rib && z % 9 === 5) v = brass;
        q.set(x, y + 2, z, v);
      }
    });
    return { g: turn(g, 1), s: .5 };
  }

  /// The cargo net with square meshes, 0.375 m.
  function net() {
    return turn(grid(100, 56, 1, (g, id, b) => {
      const cord = id('#6b5a3a'), edge = id('orange');
      b(0, 0, 0, 99, 55, 0, (x, y) => y < 2 || y > 53 || x < 2 || x > 97 ? edge : (x - 2) % 12 > 9 || (y - 2) % 13 > 10 ? cord : 0);
    }), 1);
  }

  /// A switch for the lamps, beside the panel of the door.
  function lampSwitch() {
    return turn(grid(6, 10, 3, (g, id, b) => { b(0, 0, 1, 5, 9, 2, id('dark')); b(1, 1, 0, 4, 4, 0, id('white')); b(1, 6, 0, 4, 8, 0, id('#ffb545', { e: 1.1 })); }), 3);
  }

  /// A lever of the switch panel, up as `lever(true)` of cockpit.js draws it.
  function lever() {
    return grid(5, 9, 6, (g, id, b) => {
      const c = id('#d9d4c8');
      b(2, 4, 0, 2, 4, 1, c);
      b(1, 5, 1, 3, 6, 3, c);
      b(1, 7, 2, 3, 8, 4, id('#d46f22'));
    });
  }

  /// The tilted panels and the levers on the lowest one, each a group that its matrix turns.
  function cockpit(ship) {
    const pose = ship.pose(1);
    ship.groups = Object.fromEntries(Object.entries(pose).filter(([name]) => name.startsWith('face')));
    const origin = at(0, 0, 0);
    for (const { key, mat } of ship.switches) {
      // Its corner is put on the ship's origin, so that the sheet counts from the lever.
      const m = Array.from(mat);
      for (let k = 0; k < 3; k++) m[12 + k] -= m[k] * origin[0] + m[4 + k] * origin[1] + m[8 + k] * origin[2];
      ship.groups[`lever ${key}`] = m;
      ship.props.push({ g: lever(), s: COCKPIT5.s, at: origin, grp: `lever ${key}`, name: `lever ${key}` });
    }
  }

  const drawn = o => H.build({ hull: 'B', crew: 'berths', cargo: false, pit: 'low', ...o });

  function build(o) {
    const ship = drawn(o), g = ship.g;
    cockpit(ship);
    if (!o.landed) return ship;
    // A deck across the opening of the belly, one cell thick. It lies inside the ball or under the
    // shutter wherever the ball is, and keeps daylight and the walker from the hole: parts that
    // move close nothing.
    const deck = colour(g, 'hullDark'), lining = colour(g, 'steel2');
    for (let z = -10; z <= 9; z++) for (let x = -10; x <= 9; x++) {
      const i = index(g, x, 11, 66 + z);
      if (!g.a[i]) { g.a[i] = deck; ship.in2[i] = lining; }
    }
    // The floor that closes round the ball when it is out: what the flying ship has there and the
    // landed one has not.
    const out = drawn({ landed: false });
    const shutter = new Grid(20, 3, 20), low = [-10, 11, 56];
    const floor = colour(shutter, 'steel2'), under = colour(shutter, 'hullDark');
    for (let z = 0; z < 20; z++) for (let y = 0; y < 3; y++) for (let x = 0; x < 20; x++) {
      const i = index(g, low[0] + x, low[1] + y, low[2] + z);
      if (out.g.a[i] && !g.a[i]) shutter.set(x, y, z, y === 2 ? floor : under);
    }
    ship.props.push({ g: shutter, s: 1, at: at(...low), grp: 'shutter', name: 'shutter' });
    ship.props.push({ g: lampSwitch(), s: KIT.F, at: at(17.2, 23, 50.8), name: 'lamp switch' });
    return ship;
  }
  return { build, ball, drum, net };
})();
