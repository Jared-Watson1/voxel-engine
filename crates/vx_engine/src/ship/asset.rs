//! An asset folder as a [`ShipModel`] (D83): the voxels of `art.vxm` with what `sheet.ron` says
//! about them. Without a sheet every part stands still where it was drawn.

use std::path::Path;

use glam::DVec3;
use vx_physics::{AirShape, Handling, Leg, ShipBox, ShipDesc, Swing, Tank, Thruster};

use super::art::{self, Art, ArtLamp, ArtPart};
use super::build::ShipError;
use super::doorway::{most, split};
use super::model::{
    Dock, Door, Drive, Hull, Lamp, Motion, Paint, PaintKind, Part, PartGrid, Piece, Ramp, Rest,
    Room, Screen, Seat, ShipModel, Slot, Spot, SpotKind,
};
use super::range;
use super::sheet::{self, DriveSheet, Frame, MotionSheet, PhysicsSheet, Sheet, Span, SpotTarget};

/// Reads the asset in `dir`, takes tens of milliseconds: for a job, never for the main thread
/// (D9). A broken file is an error that names the file and the line or the name.
pub fn load(dir: &Path) -> Result<ShipModel, ShipError> {
    let art = art::read(&dir.join("art.vxm"))?;
    let path = dir.join("sheet.ron");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return drawn(dir, art),
        Err(e) => return Err(broken(&path, e.to_string())),
    };
    sheet::parse(&text)
        .and_then(|sheet| assemble(folder_name(dir), art, sheet, &text))
        .map_err(|problem| broken(&path, problem))
}

/// The asset in `dir` as [`load`] gives it without its sheet.
pub fn load_drawing(dir: &Path) -> Result<ShipModel, ShipError> {
    drawn(dir, art::read(&dir.join("art.vxm"))?)
}

fn drawn(dir: &Path, art: Art) -> Result<ShipModel, ShipError> {
    assemble(folder_name(dir), art, Sheet::default(), "").map_err(|e| broken(dir, e))
}

fn broken(path: &Path, problem: String) -> ShipError {
    ShipError::File {
        path: path.display().to_string(),
        problem,
    }
}

fn folder_name(dir: &Path) -> String {
    dir.file_name()
        .map_or("asset".into(), |n| n.to_string_lossy().into_owned())
}

/// Looks names up and collects what is wrong, so that one look at a sheet shows all of it.
struct Names<'a> {
    text: &'a str,
    problems: Vec<String>,
}

impl Names<'_> {
    /// Notes a problem with the line where the sheet first has `name` in quotes.
    fn wrong(&mut self, name: &str, problem: String) {
        let quoted = format!("\"{name}\"");
        let line = self.text.lines().position(|l| l.contains(&quoted));
        self.problems.push(match line {
            Some(i) => format!("line {}: {problem}", i + 1),
            None => problem,
        });
    }

    /// The index of `name` in `all`, or 0 and a problem.
    fn find(&mut self, kind: &str, all: &[&str], name: &str, user: &str) -> usize {
        all.iter().position(|n| *n == name).unwrap_or_else(|| {
            let there = or_none(all);
            self.wrong(
                name,
                format!("{user}: there is no {kind} \"{name}\". There are: {there}"),
            );
            0
        })
    }

    fn all_different(&mut self, kind: &str, all: &[&str]) {
        for (i, name) in all.iter().enumerate() {
            if all[..i].contains(name) {
                self.wrong(name, format!("two of the {kind} are called \"{name}\""));
            }
        }
    }
}

fn or_none(names: &[&str]) -> String {
    if names.is_empty() {
        "none".into()
    } else {
        names.join(", ")
    }
}

/// Whether `pattern`, with `*` for any letters, is `name`.
fn matches(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == name,
        Some((head, tail)) => name.strip_prefix(head).is_some_and(|rest| {
            (0..=rest.len()).any(|i| rest.is_char_boundary(i) && matches(tail, &rest[i..]))
        }),
    }
}

/// The parts that go by a name or group.
fn chosen(parts: &[ArtPart], pattern: &str) -> Vec<usize> {
    (0..parts.len())
        .filter(|&i| {
            let p = &parts[i];
            matches(pattern, &p.name) || (!p.group.is_empty() && matches(pattern, &p.group))
        })
        .collect()
}

fn there(parts: &[ArtPart]) -> String {
    let mut names: Vec<&str> = Vec::new();
    for p in parts {
        let name = if p.group.is_empty() {
            &p.name
        } else {
            &p.group
        };
        if !names.contains(&name.as_str()) {
            names.push(name);
        }
    }
    or_none(&names)
}

fn assemble(folder: String, mut art: Art, sheet: Sheet, text: &str) -> Result<ShipModel, String> {
    let mut names = Names {
        text,
        problems: Vec::new(),
    };
    let frame = Frame {
        voxel_m: art.voxel_m,
        within: art.origin - art.origin.floor(),
    };
    repaint(&mut art, &sheet, &mut names);
    let (pieces, piece_of) = pieces(&art, &sheet, frame, &mut names);
    let piece_names: Vec<&str> = pieces.iter().map(|p| p.name.as_str()).collect();

    let at_m = -art.origin * art.voxel_m;
    let (rooms, mut room) = rooms(&art, &sheet, frame, at_m, &mut names);
    let room_names: Vec<&str> = rooms.iter().map(|r| r.name.as_str()).collect();
    let doors: Vec<Door> = sheet
        .doors
        .iter()
        .map(|d| Door {
            name: d.name.clone(),
            way: d.way.metres(frame),
            out: d.out.0,
            ramp: d.ramp.as_ref().map(|r| Ramp {
                top_m: r.top.metres(frame),
                foot_m: r.foot.metres(frame),
                width_m: r.width_m,
                piece: names.find(
                    "piece",
                    &piece_names,
                    &r.piece,
                    &format!("the ramp of \"{}\"", d.name),
                ) as u16,
            }),
            open_s: d.open_s,
        })
        .collect();
    for door in &doors {
        split(&art.hull, &mut room, door, at_m, art.voxel_m);
    }

    // The sheet's pieces move; the others only lie as they were drawn.
    let is_fixed = |piece: u16| piece == 0 || usize::from(piece) > sheet.pieces.len();
    let mut parts: Vec<Part> = Vec::new();
    let empty = PartGrid {
        size: glam::UVec3::ZERO,
        paints: Vec::new(),
        cells: Vec::new(),
    };
    for (part, &piece) in art.parts.iter_mut().zip(&piece_of) {
        let room = (!part.shell)
            .then(|| room_of(part, &art.hull, &room))
            .flatten();
        parts.push(Part {
            name: part.name.clone(),
            grid: std::mem::replace(&mut part.grid, empty.clone()),
            voxel_m: part.voxel * art.voxel_m,
            at_m: at_m + part.at * art.voxel_m,
            piece,
            room,
            // What moves is met as the blocks of its piece.
            solid: part.solid && is_fixed(piece),
            shell: part.shell,
        });
    }
    for s in &sheet.parts {
        let user = format!("parts, \"{}\"", s.name);
        let of = chosen(&art.parts, &s.name);
        if of.is_empty() {
            let there = there(&art.parts);
            names.wrong(
                &s.name,
                format!("{user}: the drawing has no such part or group. There are: {there}"),
            );
        }
        for i in of {
            if let Some(room) = &s.room {
                parts[i].room =
                    (room != OUTSIDE).then(|| names.find("room", &room_names, room, &user) as u8);
            }
            if let Some(solid) = s.solid {
                if solid && !is_fixed(piece_of[i]) {
                    names.wrong(
                        &s.name,
                        format!("{user}: it moves, so it cannot be solid; give its piece blocks"),
                    );
                }
                parts[i].solid = solid;
            }
            if let Some(shift) = s.shift {
                parts[i].at_m += shift.metres(frame);
            }
        }
    }

    let lamps = |drawn: &[ArtLamp], more: &[sheet::LampSheet]| -> Vec<Lamp> {
        let drawn = drawn.iter().filter(|_| sheet.drawn_lamps).map(|l| Lamp {
            at_m: at_m + l.at * art.voxel_m,
            colour: l.colour.as_vec3().to_array(),
            strength: l.strength as f32,
            reach_m: (l.reach * art.voxel_m) as f32,
        });
        let more = more.iter().map(|l| Lamp {
            at_m: l.at.metres(frame),
            colour: l.colour,
            strength: l.strength,
            reach_m: l.reach_m,
        });
        drawn.chain(more).collect()
    };
    let (lamps, low_lamps) = (
        lamps(&art.lamps, &sheet.lamps),
        lamps(&art.low_lamps, &sheet.low_lamps),
    );

    let seats: Vec<Seat> = sheet
        .seats
        .iter()
        .map(|s| Seat {
            name: s.name.clone(),
            eye_m: s.eye.metres(frame),
            facing: tilted_down(s.facing.0, s.down_deg),
            view_rad: s.view_deg.map(f64::to_radians),
            stand_m: s.stand.metres(frame),
        })
        .collect();
    let door_names: Vec<&str> = doors.iter().map(|d| d.name.as_str()).collect();
    let docks = docks(&sheet, frame, &door_names, &mut names);
    let seat_names: Vec<&str> = seats.iter().map(|s| s.name.as_str()).collect();
    names.all_different("doors", &door_names);
    names.all_different("seats", &seat_names);
    let spots = sheet
        .spots
        .iter()
        .map(|s| Spot {
            target: s.target.metres(frame),
            what: match &s.what {
                SpotTarget::Door(d) => SpotKind::Door(names.find("door", &door_names, d, "spots")),
                SpotTarget::Seat(d) => SpotKind::Seat(names.find("seat", &seat_names, d, "spots")),
                SpotTarget::Game(n) => SpotKind::Game(*n),
            },
            reach_m: s.reach_m,
        })
        .collect();
    let screens = sheet
        .screens
        .iter()
        .map(|s| {
            let corners_m = corners(s, &art, frame, at_m, &mut names);
            Screen {
                corners_m,
                uv: s.uv,
                room: names.find("room", &room_names, &s.room, "screens") as u8,
                piece: under(&corners_m, &pieces, &parts, sheet.pieces.len()),
            }
        })
        .collect();
    let slots = sheet
        .slots
        .iter()
        .map(|s| Slot {
            name: s.name.clone(),
            at_m: s.at.metres(frame),
        })
        .collect();
    let hull = Hull {
        grid: art.hull,
        voxel_m: art.voxel_m,
        at_m,
        room,
        inside: art.inside,
    };
    let physics = match &sheet.physics {
        Some(p) => physics(p, frame),
        None => still(&hull, &pieces, &parts),
    };
    if !names.problems.is_empty() {
        return Err(names.problems.join("\n"));
    }
    let model = ShipModel {
        name: sheet.name.unwrap_or(folder),
        hull,
        parts,
        pieces,
        rooms,
        lamps,
        low_lamps,
        doors,
        docks,
        seats,
        spots,
        screens,
        slots,
        physics,
    };
    range::check(&model)?;
    Ok(model)
}

/// In a sheet, the room of a part that is in none.
const OUTSIDE: &str = "outside";

/// Gives the colours that the sheet names another surface.
fn repaint(art: &mut Art, sheet: &Sheet, names: &mut Names) {
    for s in &sheet.paints {
        let hex = s.colour.strip_prefix('#').filter(|h| h.len() == 6);
        let Some(code) = hex.and_then(|h| u32::from_str_radix(h, 16).ok()) else {
            names.wrong(
                &s.colour,
                format!("paints: \"{}\" is not a colour like #8b8b86", s.colour),
            );
            continue;
        };
        let kinds: Vec<PaintKind> = [
            s.roughness.map(|roughness| PaintKind::Solid { roughness }),
            s.opacity.map(|opacity| PaintKind::Glass { opacity }),
            s.glow.map(|strength| PaintKind::Glow { strength }),
            s.lamp.map(|strength| PaintKind::Lamp { strength }),
        ]
        .into_iter()
        .flatten()
        .collect();
        let &[kind] = kinds.as_slice() else {
            names.wrong(
                &s.colour,
                format!(
                    "paints, \"{}\": it needs one of roughness, opacity, glow and lamp",
                    s.colour
                ),
            );
            continue;
        };
        let rgb = [(code >> 16) as u8, (code >> 8) as u8, code as u8];
        let grids = std::iter::once(&mut art.hull).chain(art.parts.iter_mut().map(|p| &mut p.grid));
        let mut found = false;
        for paint in grids
            .flat_map(|g| g.paints.iter_mut())
            .filter(|p| p.rgb == rgb)
        {
            *paint = Paint { rgb, kind };
            found = true;
        }
        if !found {
            names.wrong(
                &s.colour,
                format!("paints: nothing in the drawing has the colour {}", s.colour),
            );
        }
    }
}

/// The pieces, the ship itself first, those of the sheet, then one for each other group that was
/// drawn turned; and the piece of each part.
fn pieces(art: &Art, sheet: &Sheet, frame: Frame, names: &mut Names) -> (Vec<Piece>, Vec<u16>) {
    let mut piece_of = vec![0; art.parts.len()];
    let mut pieces = vec![Piece {
        name: "ship".into(),
        ..Piece::default()
    }];
    let turn_of = |p: usize| rest(&art.parts[p], art);
    let door_names: Vec<&str> = sheet.doors.iter().map(|d| d.name.as_str()).collect();
    let thrusters = sheet.physics.as_ref().map_or(&[][..], |p| &p.thrusters);
    let thruster_names: Vec<&str> = thrusters.iter().map(|t| t.name.as_str()).collect();
    let legs = sheet.physics.as_ref().map_or(&[][..], |p| &p.legs);
    let leg_names: Vec<&str> = legs.iter().map(|l| l.name.as_str()).collect();
    for (i, s) in sheet.pieces.iter().enumerate() {
        let user = format!("piece \"{}\"", s.name);
        let mut lies: Option<Rest> = None;
        for pattern in &s.parts {
            let of = chosen(&art.parts, pattern);
            if of.is_empty() {
                let there = there(&art.parts);
                names.wrong(
                    pattern,
                    format!(
                        "{user}: the drawing has no part or group \"{pattern}\". There are: {there}"
                    ),
                );
            }
            for p in of {
                let own = i as u16 + 1;
                if piece_of[p] != 0 && piece_of[p] != own {
                    let (part, other) = (&art.parts[p].name, &pieces[piece_of[p] as usize].name);
                    names.wrong(
                        pattern,
                        format!("{user}: the part \"{part}\" belongs to piece \"{other}\" already"),
                    );
                }
                piece_of[p] = own;
                if *lies.get_or_insert(turn_of(p)) != turn_of(p) {
                    let part = &art.parts[p].name;
                    names.wrong(
                        pattern,
                        format!(
                            "{user}: the part \"{part}\" lies turned another way than the rest"
                        ),
                    );
                }
            }
        }
        let motions = s
            .motions
            .iter()
            .map(|(drive, motion)| {
                let drive = match drive {
                    DriveSheet::Door(d) => Drive::Door(names.find("door", &door_names, d, &user)),
                    DriveSheet::LegStowed(l) => {
                        Drive::LegStowed(names.find("leg", &leg_names, l, &user))
                    }
                    DriveSheet::LegPressed(l) => {
                        Drive::LegPressed(names.find("leg", &leg_names, l, &user))
                    }
                    DriveSheet::Swing(t) => {
                        let index = names.find("thruster", &thruster_names, t, &user);
                        if thrusters.get(index).is_some_and(|t| t.swing.is_none()) {
                            names.wrong(t, format!("{user}: the thruster \"{t}\" has no swing"));
                        }
                        Drive::Swing(index)
                    }
                    DriveSheet::Game(n) => Drive::Game(*n),
                };
                let motion = match *motion {
                    MotionSheet::Slide { by } => Motion::Slide {
                        by_m: by.metres(frame),
                    },
                    MotionSheet::Turn {
                        pivot,
                        axis,
                        from_deg,
                        to_deg,
                    } => Motion::Turn {
                        pivot_m: pivot.metres(frame),
                        axis: axis.0,
                        from_rad: from_deg.to_radians(),
                        to_rad: to_deg.to_radians(),
                    },
                    MotionSheet::Show { above } => Motion::Show { above },
                };
                (drive, motion)
            })
            .collect();
        pieces.push(Piece {
            name: s.name.clone(),
            rest: lies.unwrap_or_default(),
            motions,
            blocks: s.blocks.iter().map(|b| b.metres(frame)).collect(),
        });
    }
    let all: Vec<&str> = pieces.iter().map(|p| p.name.as_str()).collect();
    names.all_different("pieces", &all);
    names.all_different("thrusters", &thruster_names);
    names.all_different("legs", &leg_names);
    for (p, piece) in piece_of.iter_mut().enumerate() {
        let lies = turn_of(p);
        if *piece != 0 || !lies.is_turned() {
            continue;
        }
        let drawn = &pieces[sheet.pieces.len() + 1..];
        let there = drawn.iter().position(|other| other.rest == lies);
        let index = there.map_or(pieces.len(), |i| sheet.pieces.len() + 1 + i);
        if index == pieces.len() {
            pieces.push(Piece {
                name: art.parts[p].group.clone(),
                rest: lies,
                ..Piece::default()
            });
        }
        *piece = index as u16;
    }
    (pieces, piece_of)
}

/// How a part lies in ship space, from the turn it has in the drawing's cells.
fn rest(part: &ArtPart, art: &Art) -> Rest {
    part.turn.map_or(Rest::default(), |(turn, shift)| Rest {
        turn,
        shift_m: (turn * art.origin - art.origin + shift) * art.voxel_m,
    })
}

/// How far a screen may be from the panel it belongs to.
const ON_PANEL_M: f64 = 0.1;
/// Cosine of the angle within which a screen lies along a piece's axes.
const FLAT: f64 = 0.9999;

/// The turned piece on whose face a screen lies, or the ship. The pieces of the sheet move and
/// carry none.
fn under(corners_m: &[DVec3; 4], pieces: &[Piece], parts: &[Part], sheet_pieces: usize) -> u16 {
    let [low_left, low_right, up_right, up_left] = *corners_m;
    let out = (low_right - low_left)
        .cross(up_left - low_left)
        .normalize_or_zero();
    let middle = 0.5 * (low_left + up_right);
    let mut best = (0, ON_PANEL_M);
    for part in parts.iter().filter(|p| usize::from(p.piece) > sheet_pieces) {
        let rest = pieces[usize::from(part.piece)].rest;
        if (rest.turn.inverse() * out).abs().max_element() < FLAT {
            continue;
        }
        let half_m = part.grid.size.as_dvec3() * part.voxel_m * 0.5;
        let centre_m = part.at_m + half_m;
        let distance = ShipBox { centre_m, half_m }.distance_m(rest.point_back(middle));
        if distance < best.1 {
            best = (part.piece, distance);
        }
    }
    best.0
}

fn docks(sheet: &Sheet, frame: Frame, doors: &[&str], names: &mut Names) -> Vec<Dock> {
    let all: Vec<&str> = sheet.docks.iter().map(|d| d.name.as_str()).collect();
    names.all_different("docks", &all);
    let mut docks = Vec::with_capacity(all.len());
    for d in &sheet.docks {
        let user = format!("dock \"{}\"", d.name);
        if d.outward.0.dot(d.up.0).abs() > 1e-6 {
            names.wrong(
                &d.name,
                format!("{user}: up has to be at a right angle to outward"),
            );
        }
        docks.push(Dock {
            door: names.find("door", doors, &d.door, &user),
            centre_m: d.centre.metres(frame),
            outward: d.outward.0,
            up: d.up.0,
        });
    }
    docks
}

/// Centres of a grid's cells in ship space, in the order of its cells.
fn centres(size: glam::UVec3, at_m: DVec3, voxel_m: f64) -> impl Iterator<Item = DVec3> {
    let [w, h, d] = size.to_array();
    (0..d).flat_map(move |z| {
        (0..h).flat_map(move |y| {
            (0..w).map(move |x| {
                let c = DVec3::new(f64::from(x), f64::from(y), f64::from(z));
                at_m + (c + 0.5) * voxel_m
            })
        })
    })
}

/// The rooms, and the room of each cell of the hull. The drawing marks the cells that belong to a
/// room, the sheet's boxes say which: the box a cell is in, else the nearest. A box in which the
/// drawing marks nothing takes its empty cells.
fn rooms(
    art: &Art,
    sheet: &Sheet,
    frame: Frame,
    at_m: DVec3,
    names: &mut Names,
) -> (Vec<Room>, Vec<u8>) {
    let hull = &art.hull;
    let mut room = vec![0; hull.cells.len()];
    let place = || centres(hull.size, at_m, art.voxel_m).enumerate();
    let marked = |i: usize| art.inner[i] != 0 && hull.cells[i] == 0;
    if sheet.rooms.is_empty() {
        let mut span: Option<(DVec3, DVec3)> = None;
        for (i, p) in place().filter(|&(i, _)| marked(i)) {
            room[i] = 1;
            span = Some(span.map_or((p, p), |(low, high)| (low.min(p), high.max(p))));
        }
        let half = 0.5 * art.voxel_m;
        let rooms = span.map(|(low, high)| Room {
            name: "inside".into(),
            min_m: low - half,
            max_m: high + half,
        });
        return (rooms.into_iter().collect(), room);
    }
    let boxes: Vec<ShipBox> = sheet.rooms.iter().map(|r| r.space.metres(frame)).collect();
    let room_names: Vec<&str> = sheet.rooms.iter().map(|r| r.name.as_str()).collect();
    names.all_different("rooms", &room_names);
    if room_names.contains(&OUTSIDE) {
        names.wrong(OUTSIDE, "a room cannot be called \"outside\"".into());
    }
    if boxes.len() > 64 {
        names.problems.push("there are more than 64 rooms".into());
        return (Vec::new(), room);
    }
    let mut holds_marks = vec![false; boxes.len()];
    for (i, p) in place().filter(|&(i, _)| marked(i)) {
        let mut best = (0, f64::INFINITY);
        for (r, b) in boxes.iter().enumerate() {
            let distance = b.distance_m(p).max(0.0);
            if distance < best.1 {
                best = (r, distance);
            }
        }
        holds_marks[best.0] |= best.1 == 0.0;
        room[i] = best.0 as u8 + 1;
    }
    for (r, b) in boxes.iter().enumerate().filter(|&(r, _)| !holds_marks[r]) {
        let mut any = false;
        for (i, _) in place().filter(|&(i, p)| hull.cells[i] == 0 && b.holds(p)) {
            if room[i] == 0 {
                room[i] = r as u8 + 1;
                any = true;
            }
        }
        if !any {
            let name = &sheet.rooms[r].name;
            names.wrong(
                name,
                format!("room \"{name}\": there is no empty cell of the hull in its box"),
            );
        }
    }
    let rooms = sheet.rooms.iter().zip(&boxes);
    let rooms = rooms.map(|(r, b)| Room {
        name: r.name.clone(),
        min_m: b.centre_m - b.half_m,
        max_m: b.centre_m + b.half_m,
    });
    (rooms.collect(), room)
}

/// The room most of a part's voxels stand in; for one sunk in a wall the room it borders.
fn room_of(part: &ArtPart, hull: &PartGrid, room: &[u8]) -> Option<u8> {
    let size = hull.size.as_ivec3();
    let cell = |c: glam::IVec3| {
        let there = c.cmpge(glam::IVec3::ZERO).all() && c.cmplt(size).all();
        there.then(|| (c.x + size.x * (c.y + size.y * c.z)) as usize)
    };
    // Each cell once per voxel in it; the cells of a row repeat, so the last is kept.
    let filled = || {
        centres(part.grid.size, part.at, part.voxel)
            .zip(&part.grid.cells)
            .filter(|&(_, &c)| c != 0)
            .map(|(p, _)| part.turn.map_or(p, |(turn, shift)| turn * p + shift))
            .map(|p| p.floor().as_ivec3())
    };
    let empty = |c| match cell(c) {
        Some(i) if hull.cells[i] != 0 => None,
        Some(i) => Some(room[i]),
        None => Some(0),
    };
    let own = most(filled().filter_map(empty));
    let own = own.or_else(|| {
        let steps = super::mesh::FACES.map(glam::IVec3::from_array);
        let near = filled().flat_map(|c| steps.map(|s| c + s));
        most(near.filter_map(empty).filter(|&r| r != 0))
    });
    own.unwrap_or(0).checked_sub(1)
}

fn corners(
    s: &sheet::ScreenSheet,
    art: &Art,
    frame: Frame,
    at_m: DVec3,
    names: &mut Names,
) -> [DVec3; 4] {
    match (&s.drawn, s.corners) {
        (Some(drawn), None) => {
            let all: Vec<&str> = art.screens.iter().map(|s| s.name.as_str()).collect();
            let i = names.find("screen in the drawing", &all, drawn, "screens");
            art.screens.get(i).map_or([DVec3::ZERO; 4], |s| {
                s.corners.map(|c| at_m + c * art.voxel_m)
            })
        }
        (None, Some(corners)) => corners.map(|c| c.metres(frame)),
        _ => {
            names.problems.push(
                "screens: each needs either drawn, the name of a screen in the drawing, or corners"
                    .into(),
            );
            [DVec3::ZERO; 4]
        }
    }
}

fn physics(p: &PhysicsSheet, frame: Frame) -> ShipDesc {
    let boxes = |v: &[Span]| v.iter().map(|b| b.metres(frame)).collect();
    ShipDesc {
        dry_mass_kg: p.dry_mass_kg,
        centre_of_mass_m: p.centre_of_mass.metres(frame),
        inertia_half_m: p.inertia_half.metres(frame),
        hull: boxes(&p.hull),
        thrusters: p
            .thrusters
            .iter()
            .map(|t| Thruster {
                position_m: t.at.metres(frame),
                direction: t.direction.0,
                max_n: t.max_n,
                response_s: t.response_s,
                swing: t.swing.as_ref().map(|s| Swing {
                    axis: s.axis.0,
                    min_rad: s.min_deg.to_radians(),
                    max_rad: s.max_deg.to_radians(),
                    steered_max_rad: s.steered_max_deg.map(f64::to_radians),
                    rate_rad_s: s.rate_deg_s.to_radians(),
                }),
                main: t.main,
            })
            .collect(),
        legs: p
            .legs
            .iter()
            .map(|l| Leg {
                hip_m: l.hip.metres(frame),
                length_m: l.length_m,
                travel_m: l.travel_m,
                spring_n_m: l.spring_n_m,
                damping_n_s_m: l.damping_n_s_m,
                foot_radius_m: l.foot_radius_m,
                friction: l.friction,
                deploy_s: l.deploy_s,
            })
            .collect(),
        air: AirShape {
            drag_area_m2: p.air.drag_area_m2,
            lift_area_m2: p.air.lift_area_m2,
            centre_m: p.air.centre.metres(frame),
            spin_damping_n_m_s: p.air.spin_damping_n_m_s,
        },
        floats: boxes(&p.floats),
        tank: Tank {
            capacity_kg: p.tank.capacity_kg,
            centre_m: p.tank.centre.metres(frame),
            burn_kg_n_s: p.tank.burn_kg_n_s,
            reserve_thrust: p.tank.reserve_thrust,
        },
        hold_m: p.hold.metres(frame),
        handling: p.handling,
    }
}

/// Mean density of a drawing without a sheet, that of a light ship.
const STILL_KG_M3: f64 = 100.0;

/// The physics of a thing that only stands there: one box around it, no engine and no leg.
fn still(hull: &Hull, pieces: &[Piece], parts: &[Part]) -> ShipDesc {
    let end = |g: &PartGrid, voxel_m: f64| g.size.as_dvec3() * voxel_m;
    let (mut low, mut high) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    let empty = hull.grid.cells.iter().all(|&c| c == 0);
    if !empty || parts.is_empty() {
        (low, high) = (hull.at_m, hull.at_m + end(&hull.grid, hull.voxel_m));
    }
    for p in parts {
        let rest = pieces[usize::from(p.piece)].rest;
        let span = rest.around(p.at_m, p.at_m + end(&p.grid, p.voxel_m));
        low = low.min(span.0);
        high = high.max(span.1);
    }
    let around = ShipBox {
        centre_m: (low + high) * 0.5,
        half_m: (high - low) * 0.5,
    };
    ShipDesc {
        dry_mass_kg: (high - low).element_product() * STILL_KG_M3,
        centre_of_mass_m: around.centre_m,
        inertia_half_m: around.half_m,
        hull: vec![around],
        thrusters: Vec::new(),
        legs: Vec::new(),
        air: AirShape {
            drag_area_m2: DVec3::ZERO,
            lift_area_m2: 0.0,
            centre_m: around.centre_m,
            spin_damping_n_m_s: 0.0,
        },
        floats: Vec::new(),
        tank: Tank {
            capacity_kg: 0.0,
            centre_m: around.centre_m,
            burn_kg_n_s: 0.0,
            reserve_thrust: 0.0,
        },
        hold_m: around.centre_m,
        handling: Handling {
            cruise_m_s: 1.0,
            boost_m_s: 1.0,
            hover_m_s: 1.0,
            hover_below_m: 1.0,
            climb_m_s: 1.0,
            accel_m_s2: 1.0,
            turn_rad_s: 1.0,
            lean_rad: 1.0,
            hard_landing_m_s: 1.0,
            fast: None,
            by_hand: Default::default(),
        },
    }
}

/// `ahead` lowered by an angle; within 80 degrees, so that a heading is left.
fn tilted_down(ahead: DVec3, down_deg: f64) -> DVec3 {
    let down = down_deg.clamp(-80.0, 80.0).to_radians();
    ahead * down.cos() + DVec3::NEG_Y * down.sin()
}

#[cfg(test)]
mod tests;
