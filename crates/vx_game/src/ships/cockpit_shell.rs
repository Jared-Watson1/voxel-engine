//! Where the hauler's cockpit shows which part of the instrument texture (D90). The panel around
//! them is voxels of the asset.

/// Width and height of the instrument texture.
#[cfg(test)]
pub const SHEET: [u32; 2] = [2048, 1024];

/// Name and rectangle in texels (left, top, width, height) of each screen, in the order of the
/// hauler's `screens`. `ball` and the four gauges are round in the drawing.
pub const SCREENS: [(&str, [u32; 4]); 18] = [
    ("ship", [0, 0, 428, 360]),
    ("map", [436, 0, 480, 388]),
    ("fuel", [924, 0, 312, 368]),
    ("ball", [1244, 0, 360, 360]),
    ("speed", [1612, 0, 284, 284]),
    ("height", [0, 396, 284, 284]),
    ("climb", [292, 396, 284, 284]),
    ("heat", [584, 396, 284, 284]),
    ("ann", [0, 688, 1560, 60]),
    ("auto", [0, 756, 192, 46]),
    ("gear", [200, 756, 192, 46]),
    ("ball switch", [400, 756, 192, 46]),
    ("page", [600, 756, 192, 46]),
    ("pump", [800, 756, 192, 46]),
    ("cool", [1000, 756, 192, 46]),
    ("lamps", [1200, 756, 192, 46]),
    ("jettison", [1184, 396, 344, 44]),
    ("note", [876, 396, 300, 224]),
];
