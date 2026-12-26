//! Where the hauler's cockpit shows which part of the instrument texture (D90). The panel around
//! them is voxels of the asset.

/// Width and height of the instrument texture.
#[cfg(test)]
pub const SHEET: [u32; 2] = [2048, 1024];

/// Name and rectangle in texels (left, top, width, height) of each screen, in the order of the
/// hauler's `screens`. `ball` and the four gauges are round in the drawing.
pub const SCREENS: [(&str, [u32; 4]); 16] = [
    ("ship", [0, 0, 480, 406]),
    ("map", [488, 0, 560, 474]),
    ("fuel", [1512, 0, 360, 464]),
    ("ball", [1056, 0, 448, 448]),
    ("speed", [0, 480, 320, 320]),
    ("height", [328, 480, 320, 320]),
    ("climb", [656, 480, 320, 320]),
    ("heat", [984, 480, 320, 320]),
    ("ann", [0, 808, 1560, 68]),
    ("auto", [0, 884, 192, 50]),
    ("gear", [200, 884, 192, 50]),
    ("ball switch", [400, 884, 192, 50]),
    ("page", [600, 884, 192, 50]),
    ("pump", [800, 884, 192, 50]),
    ("cool", [1000, 884, 192, 50]),
    ("lamps", [1200, 884, 192, 50]),
];
