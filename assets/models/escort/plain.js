// What the engine needs of the escort beyond its drawing (D83). fleet5.js hides the lower steps of
// the nose's glass from its pilot; nobody sits in it here, and without them the cockpit is open.
'use strict';
const PLAIN = (() => {
  function build(o) {
    const ship = FLEET.build(o);
    for (const paint of ship.g.pal) if (paint && paint.hid) paint.hid = 0;
    return ship;
  }
  return { build };
})();
