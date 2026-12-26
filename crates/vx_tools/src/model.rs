//! `vx_tools model`: what an asset costs and what to put right in it (D83). `tools/asset check`
//! runs it.

use std::path::Path;

use vx_core::Budgets;
use vx_engine::ship::check::{MAX_FACES, PART_FACES, Report, inspect};
use vx_engine::ship::model::ShipModel;
use vx_engine::ship::{load, load_drawing};

/// Lines of the table of parts.
const ROWS: usize = 12;
/// As the game's workers on a middling machine.
const THREADS: usize = 4;

/// Checks the asset folders in `args`, or those of `assets/models` by name. An error if one of
/// them cannot be shown or its sheet is wrong.
pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("name an asset, such as: vx_tools model hauler".into());
    }
    let mut bad = Vec::new();
    for (i, arg) in args.iter().enumerate() {
        let mut dir = Path::new(arg).to_path_buf();
        if !dir.is_dir() {
            dir = Path::new("assets/models").join(arg);
        }
        if i > 0 {
            println!();
        }
        if let Err(e) = one(&dir) {
            println!("  ERROR   {}", e.replace('\n', "\n          "));
            bad.push(arg.as_str());
        }
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(format!("to put right: {}", bad.join(", ")))
    }
}

fn one(dir: &Path) -> Result<(), String> {
    let (model, sheet) = match load(dir) {
        Ok(model) => (model, Ok(())),
        // A mistake in the sheet does not hide what there is to say about the drawing.
        Err(e) => match load_drawing(dir) {
            Ok(model) => (model, Err(e.to_string())),
            Err(e) => return Err(e.to_string()),
        },
    };
    let report = inspect(&model, THREADS).map_err(|e| e.to_string())?;
    print(&model, &report);
    sheet.map_err(|e| {
        format!("{e}\nUntil this is right the asset does not load; the table is without the sheet.")
    })?;
    if report.light_map.is_none() {
        return Err("too big for the light map, see above".into());
    }
    Ok(())
}

fn print(model: &ShipModel, report: &Report) {
    let s = report.size_m;
    let share = |of: f64, all: f64| format!("{:.0} %", 100.0 * of / all);
    println!("{}, {:.1} x {:.1} x {:.1} m", model.name, s.x, s.y, s.z);
    let faces = report.faces();
    println!(
        "  faces   {faces}, {} of {MAX_FACES}",
        share(faces as f64, MAX_FACES as f64)
    );
    if let Some((w, h)) = report.light_map {
        println!("  texels  {}, light map {w} x {h}", report.texels());
        println!(
            "  memory  {:.1} MB, {} of the {} MB for all ships",
            report.bytes as f64 / 1e6,
            share(report.bytes as f64, Budgets::GPU_SHIP_BYTES as f64),
            Budgets::GPU_SHIP_BYTES / 1_000_000
        );
    }
    let rooms: Vec<&str> = model.rooms.iter().map(|r| r.name.as_str()).collect();
    println!(
        "  rooms   {}",
        if rooms.is_empty() {
            "none: the drawing marks none with \"inner\", so all of it counts as outside".into()
        } else {
            rooms.join(", ")
        }
    );
    println!(
        "  lamps   {} and {} that stay on",
        model.lamps.len(),
        model.low_lamps.len()
    );
    println!("  built   in {:.1} s on {THREADS} threads", report.build_s);
    println!("  {:<24} {:>7} {:>8}", "part", "faces", "texels");
    for (i, c) in report.costs.iter().take(ROWS).enumerate() {
        let much = if c.faces > PART_FACES && c.name != "hull" && i < ROWS {
            "  much for one part"
        } else {
            ""
        };
        println!("  {:<24} {:>7} {:>8}{much}", c.name, c.faces, c.texels);
    }
    let rest = &report.costs[report.costs.len().min(ROWS)..];
    if !rest.is_empty() {
        let sum =
            |of: fn(&vx_engine::ship::check::Cost) -> usize| rest.iter().map(of).sum::<usize>();
        println!(
            "  {:<24} {:>7} {:>8}",
            format!("{} more", rest.len()),
            sum(|c| c.faces),
            sum(|c| c.texels)
        );
    }
    for w in &report.warnings {
        println!("  WARNING {w}");
    }
}
