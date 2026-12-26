// The main ship (D98, D99): the rooms of station.js at hatch 1 and the outside of way.js as one
// drawing, in station.js's cells of 0.125 m. x runs from the centre to starboard, y up from the
// corridor's floor, z to the stern. Added here are the collar from the docked hauler's drawing, the
// door at its outer end with the pocket it slides into, and the place cut for all that in the
// outside.
'use strict';
const PLAIN = (() => {
  const { F, turn } = KIT, S = STATION, H = HAULER;
  const [HATCH_Z, HATCH_W, HATCH_H] = [S.HATCH[1].z - 6, 12, 16];
  /// The outer face of the station's skin, and the hauler's: 4.75 m apart, as STATION.dock says.
  const SKIN = 35, END = SKIN + 38;
  /// Layers of the pocket and the wall before it. They end 0.375 m short of the hauler's skin,
  /// clear of the frames on it.
  const POCKET = [END - 6, END - 4];
  const LEAF_X = END - 5;
  /// Edge of an outside cell, and the corner of its cell (0, 0, 0).
  const OUT = 4, OUT_AT = WAY.O4;

  /// The rooms in a grid that reaches out to the end of the collar.
  function rooms() {
    const from = S.build({ cabin: 'window' }), g = new Grid(S.CX + END + 1, S.H, S.D), n = g.a.length;
    g.pal = from.g.pal;
    g.ids = from.g.ids;
    const ship = { ...from, g, inner: new Uint8Array(n), in2: new Uint8Array(n), ghost: new Uint8Array(n) };
    for (let z = 0; z < S.D; z++) for (let y = 0; y < S.H; y++) {
      const a = S.W * (y + S.H * z), b = g.W * (y + g.H * z);
      for (const [to, of] of [[g.a, from.g.a], [ship.inner, from.inner], [ship.in2, from.in2], [ship.ghost, from.ghost]]) to.set(of.subarray(a, a + S.W), b);
    }
    const index = (x, y, z) => S.CX + x + g.W * (S.Y0 + y + g.H * (S.Z0 + z));
    // Outside of the cabin's window is no room.
    for (let z = 0; z < S.LEN; z++) for (let y = 0; y < S.HT; y++) if (g.a[index(33, y, z)]) ship.inner[index(34, y, z)] = 0;
    return { ship, index };
  }

  /// The collar between the skins, as hauler5.js draws it on the docked hauler, which lies half a
  /// turn round. Its cells there are 21 to 58 across; the turn puts them half a cell off this grid,
  /// which is let go.
  function collar(ship, index) {
    const from = H.build({ hull: 'B', docked: true, crew: 'berths', pit: 'low' }).g, g = ship.g, own = new Map();
    const colour = v => {
      if (!own.has(v)) { g.pal.push(from.pal[v]); own.set(v, g.pal.length - 1); }
      return own.get(v);
    };
    const [door, floor, reach] = [H.DOOR, H.FLOOR, 3];
    for (let x = SKIN; x < END; x++) for (let z = HATCH_Z - reach; z < HATCH_Z + HATCH_W + reach; z++) for (let y = -reach; y < HATCH_H + reach; y++) {
      const v = from.get(H.CX + 20 + END - x, H.Y0 + floor + y, H.Z0 + door[1] + HATCH_Z - z), i = index(x, y, z);
      const inside = z >= HATCH_Z && z < HATCH_Z + HATCH_W && y >= 0 && y < HATCH_H;
      g.a[i] = v && !from.pal[v].hid ? colour(v) : 0;
      ship.inner[i] = inside ? 1 : 0;
      ship.in2[i] = 0;
    }
  }

  /// The door at the collar's outer end slides to the bow, into a pocket on the collar's side.
  function hatch(ship, index) {
    const g = ship.g, [panel, line, edge, stripe] = ['hull', 'hullLine', 'hullDark', 'orange'].map(c => g.id(KIT.C[c])), lamp = g.id('#ffb545', { e: 1.2 });
    for (let x = POCKET[0]; x <= POCKET[1]; x++) for (let z = HATCH_Z - HATCH_W - 1; z < HATCH_Z; z++) for (let y = -1; y <= HATCH_H; y++) {
      const rim = [x === POCKET[0], z === HATCH_Z - HATCH_W - 1, y === -1 || y === HATCH_H].filter(Boolean).length;
      g.a[index(x, y, z)] = rim || z === HATCH_Z - 1 ? edge : y === 4 || y === 5 ? stripe : y === 11 || z === HATCH_Z - 7 ? line : panel;
    }
    // The wheel looks into the ship.
    ship.props.push({ g: turn(PART.hatchDoor(), 3), s: F, at: [S.CX + LEAF_X, S.Y0, S.Z0 + HATCH_Z], grp: 'hatch', name: 'hatch leaf' });
    // Within the leaf and one voxel into the walls round it: no daylight comes through the joints of
    // the leaf's faces or past its edges.
    const seal = new Grid(1, 66, 50);
    seal.box(0, 0, 0, 0, 65, 49, seal.id(KIT.C.dark));
    ship.props.push({ g: seal, s: F, at: [S.CX + LEAF_X + 3 * F, S.Y0 - F, S.Z0 + HATCH_Z - F], grp: 'hatch', name: 'hatch seal' });
    // Switches: inside by the leaf, outside on the pocket.
    const switches = turn(PART.doorPanel(), 2);
    ship.props.push({ g: switches, s: F, at: [S.CX + POCKET[0] - 4, S.Y0 + 9, S.Z0 + HATCH_Z - .02], name: 'hatch panel' });
    const light = (x, y, z, k, r, c) => ({ p: [S.CX + x, S.Y0 + y, S.Z0 + z], c, k, r });
    for (const x of [46, 62]) {
      ship.lamps.push(light(x, 14, S.HATCH[1].z, 1.1, 10, [1, .8, .56]));
      ship.low.push(light(x, 14, S.HATCH[1].z, .4, 10, [1, .36, .2]));
    }
    // On the end of the collar, to be found from afar.
    for (const z of [HATCH_Z - 3, HATCH_Z + HATCH_W + 2]) for (let y = 6; y < 10; y++) g.a[index(END - 1, y, z)] = lamp;
  }

  /// The outside in 0.5 m cells without those that the rooms take up. It is solid, so what is left
  /// shows its faces to the open and, unseen, to the rooms' hull; the latter get one colour, so
  /// that they merge.
  function outside(ship) {
    const g = WAY.outside(), own = ship.g, taken = new Set(), at = [S.CX, S.Y0, S.Z0].map((v, k) => v + OUT_AT[k]);
    const cell = (x, y, z) => x + g.W * (y + g.H * z);
    // The drawing's own collar at hatch 1, for which there is the finer one.
    const z1 = Math.round((S.HATCH[1].z - OUT_AT[2]) / OUT - .5), [neck, mid] = [103, 56];
    g.box(neck + 1, mid - 4, z1 - 4, neck + 8, mid + 4, z1 + 4, 0);
    for (let z = 0, i = 0; z < own.D; z++) for (let y = 0; y < own.H; y++) for (let x = 0; x < own.W; x++, i++) {
      if (own.a[i] || ship.inner[i]) taken.add(cell(...[x, y, z].map((v, k) => Math.floor((v - at[k]) / OUT))));
    }
    const solid = Uint8Array.from(g.a), sides = [1, g.W, g.W * g.H].flatMap(d => [d, -d]), hidden = g.id(KIT.C.hullDark);
    for (const c of taken) g.a[c] = 0;
    for (const c of taken) for (const d of sides) if (g.a[c + d] && sides.every(e => solid[c + d + e])) g.a[c + d] = hidden;
    ship.props.push({ g, s: OUT, at, name: 'outside', shell: true });
  }

  function build() {
    const { ship, index } = rooms();
    collar(ship, index);
    hatch(ship, index);
    outside(ship);
    return ship;
  }
  return { build, origin: [S.CX + .5, S.Y0, S.Z0] };
})();
