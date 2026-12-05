//! Photo boxes on a page, fixed by hand: drag to add a box, click one to select it, Delete removes it.
//! Every change is written straight into the page's cache file, the one the crop stage reads.
use std::path::{Path, PathBuf};

use iced::mouse;
use iced::widget::canvas::{self, Frame, Geometry, Stroke};
use iced::{color, Point, Rectangle, Renderer, Size, Theme};
use serde_json::{json, Value};

#[derive(Debug, Clone)]
pub enum Edit {
    Select(Option<usize>),
    /// [ymin, xmin, ymax, xmax] in 0-1000, like the engine's boxes
    Add([f64; 4]),
}

/// Drawn over the page image (an image widget under it, same fitting): software rendering paints
/// canvas images above canvas shapes, so the page cannot be drawn inside the canvas.
pub struct Editor<'a, M> {
    pub size: (u32, u32),
    pub boxes: &'a [[f64; 4]],
    pub selected: Option<usize>,
    pub editable: bool,
    /// window scale factor (1.25 at 125%), for the renderer workaround in draw()
    pub scale: f32,
    pub on_edit: fn(Edit) -> M,
}

#[derive(Default)]
pub struct Drag {
    start: Option<Point>,
    now: Option<Point>,
}

/// Where the page image sits inside the widget (fitted, centred).
fn fit(area: Size, (w, h): (u32, u32)) -> Rectangle {
    let s = (area.width / w.max(1) as f32).min(area.height / h.max(1) as f32);
    let (fw, fh) = (w as f32 * s, h as f32 * s);
    Rectangle { x: (area.width - fw) / 2.0, y: (area.height - fh) / 2.0, width: fw, height: fh }
}

fn to_rect(r: Rectangle, b: [f64; 4]) -> Rectangle {
    let (x0, y0) = (r.x + b[1] as f32 / 1000.0 * r.width, r.y + b[0] as f32 / 1000.0 * r.height);
    let (x1, y1) = (r.x + b[3] as f32 / 1000.0 * r.width, r.y + b[2] as f32 / 1000.0 * r.height);
    Rectangle { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }
}

fn to_box(r: Rectangle, a: Point, b: Point) -> [f64; 4] {
    let nx = |x: f32| (((x - r.x) / r.width * 1000.0) as f64).clamp(0.0, 1000.0);
    let ny = |y: f32| (((y - r.y) / r.height * 1000.0) as f64).clamp(0.0, 1000.0);
    [ny(a.y.min(b.y)), nx(a.x.min(b.x)), ny(a.y.max(b.y)), nx(a.x.max(b.x))]
}

impl<M> canvas::Program<M> for Editor<'_, M> {
    type State = Drag;

    fn update(&self, st: &mut Drag, event: canvas::Event, bounds: Rectangle, cursor: mouse::Cursor) -> (canvas::event::Status, Option<M>) {
        use canvas::event::Status::{Captured, Ignored};
        let canvas::Event::Mouse(ev) = event else { return (Ignored, None) };
        match ev {
            mouse::Event::ButtonPressed(mouse::Button::Left) => match cursor.position_in(bounds) {
                Some(p) => {
                    (st.start, st.now) = (Some(p), Some(p));
                    (Captured, None)
                }
                None => (Ignored, None),
            },
            mouse::Event::CursorMoved { .. } if st.start.is_some() => {
                if let Some(p) = cursor.position_from(bounds.position()) {
                    st.now = Some(Point::new(p.x.clamp(0.0, bounds.width), p.y.clamp(0.0, bounds.height)));
                }
                (Captured, None)
            }
            mouse::Event::ButtonReleased(mouse::Button::Left) => {
                let (Some(a), Some(b)) = (st.start.take(), st.now.take()) else { return (Ignored, None) };
                let r = fit(bounds.size(), self.size);
                if self.editable && a.distance(b) > 8.0 {
                    let bx = to_box(r, a, b);
                    if bx[2] - bx[0] > 5.0 && bx[3] - bx[1] > 5.0 {
                        return (Captured, Some((self.on_edit)(Edit::Add(bx))));
                    }
                    return (Captured, None);
                }
                let hit = self.boxes.iter().rposition(|bx| to_rect(r, *bx).contains(b));
                (Captured, Some((self.on_edit)(Edit::Select(hit))))
            }
            _ => (Ignored, None),
        }
    }

    fn draw(&self, st: &Drag, renderer: &Renderer, _: &Theme, bounds: Rectangle, _: mouse::Cursor) -> Vec<Geometry> {
        // shortcut: iced_tiny_skia 0.13.0 places canvas shapes at (canvas position, unscaled) + scale * shape, and
        // clips them to (0,0)-frame size. A frame reaching from the window corner keeps them visible, and shifting
        // by position * (scale - 1) / scale puts them where they belong. Drop both on an iced upgrade.
        let mut f = Frame::new(renderer, Size::new(bounds.x + bounds.width, bounds.y + bounds.height));
        let shift = iced::Vector::new(bounds.x, bounds.y) * ((self.scale - 1.0) / self.scale.max(0.1));
        f.translate(shift);
        // its repaint area uses the same unscaled position: this invisible rectangle makes it cover the canvas,
        // so selection and drag changes show up
        f.fill_rectangle(Point::ORIGIN - shift, bounds.size(), iced::Color::TRANSPARENT);
        let r = fit(bounds.size(), self.size);
        let (red, teal) = (color!(0xDC2626), color!(0x0D9488));
        for (i, b) in self.boxes.iter().enumerate() {
            let rr = to_rect(r, *b);
            let on = self.selected == Some(i);
            if on {
                f.fill_rectangle(rr.position(), rr.size(), iced::Color { a: 0.14, ..teal });
            }
            let ink = if on { teal } else { red };
            let path = canvas::Path::rectangle(rr.position(), rr.size());
            f.stroke(&path, Stroke::default().with_color(ink).with_width(if on { 2.5 } else { 1.5 }));
            // proof-mark corners, like a printer's crop marks: the app's signature for "this is a photo"
            let marks = canvas::Path::new(|p| {
                let (l, g) = (10.0_f32, 4.0_f32);
                for (x, y, dx, dy) in [(rr.x, rr.y, -1.0, -1.0), (rr.x + rr.width, rr.y, 1.0, -1.0),
                                       (rr.x, rr.y + rr.height, -1.0, 1.0), (rr.x + rr.width, rr.y + rr.height, 1.0, 1.0)] {
                    p.move_to(Point::new(x + dx * g, y));
                    p.line_to(Point::new(x + dx * (g + l), y));
                    p.move_to(Point::new(x, y + dy * g));
                    p.line_to(Point::new(x, y + dy * (g + l)));
                }
            });
            f.stroke(&marks, Stroke::default().with_color(ink).with_width(2.0));
        }
        if let (true, Some(a), Some(b)) = (self.editable, st.start, st.now) {
            let rr = to_rect(r, to_box(r, a, b));
            f.fill_rectangle(rr.position(), rr.size(), iced::Color { a: 0.12, ..teal });
            f.stroke(&canvas::Path::rectangle(rr.position(), rr.size()), Stroke::default().with_color(teal).with_width(2.0));
        }
        vec![f.into_geometry()]
    }

    fn mouse_interaction(&self, _: &Drag, bounds: Rectangle, cursor: mouse::Cursor) -> mouse::Interaction {
        match (self.editable, cursor.is_over(bounds)) {
            (true, true) => mouse::Interaction::Crosshair,
            (false, true) => mouse::Interaction::Pointer,
            _ => mouse::Interaction::default(),
        }
    }
}

// ── saving ───────────────────────────────────────────────────────────────────

/// The cache file whose photos the crop stage uses: Gemini's when it exists, else the offline one.
/// dirs = (page images, offline cache, Gemini cache)
fn photo_file(dirs: &[PathBuf; 3], stem: &str) -> PathBuf {
    let gemini = dirs[2].join(format!("{stem}.json"));
    if gemini.exists() { gemini } else { dirs[1].join(format!("{stem}.json")) }
}

fn edit_page(dirs: &[PathBuf; 3], stem: &str, change: impl FnOnce(&mut Value)) -> Result<(), String> {
    let file = photo_file(dirs, stem);
    let text = std::fs::read_to_string(&file).map_err(|e| format!("Cannot read {}: {e}", file.display()))?;
    let mut page: Value = serde_json::from_str(&text).map_err(|e| format!("{} is damaged: {e}", file.display()))?;
    change(&mut page);
    let out = serde_json::to_string_pretty(&page).map_err(|e| e.to_string())?;
    std::fs::write(&file, out).map_err(|e| format!("Cannot save {}: {e}", file.display()))?;
    drop_crops(&dirs[0], stem);
    Ok(())
}

pub fn add_box(dirs: &[PathBuf; 3], stem: &str, b: [f64; 4]) -> Result<(), String> {
    edit_page(dirs, stem, |p| {
        let b: Vec<f64> = b.iter().map(|v| (v * 10.0).round() / 10.0).collect();
        let photo = json!({"box_2d": b, "caption": "", "source": "manual"}); // "manual": never re-tidied
        match p["photos"].as_array_mut() {
            Some(list) => list.push(photo),
            None => p["photos"] = json!([photo]),
        }
        // no [PHOTO_n] mark in the text: the EPUB builder appends unmarked photos after the page text
    })
}

pub fn delete_box(dirs: &[PathBuf; 3], stem: &str, i: usize) -> Result<(), String> {
    edit_page(dirs, stem, |p| {
        if let Some(list) = p["photos"].as_array_mut().filter(|l| i < l.len()) {
            list.remove(i);
        }
        let md = p["content_markdown"].as_str().unwrap_or("").to_string();
        p["content_markdown"] = Value::from(renumber(&md, i));
    })
}

/// Photo `removed` is gone: drop its [PHOTO_n] mark and shift later marks down by one.
pub fn renumber(md: &str, removed: usize) -> String {
    let mut out = String::new();
    let mut rest = md;
    while let Some(i) = rest.find("[PHOTO_") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 7..];
        let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
        match (digits.parse::<usize>(), after[digits.len()..].starts_with(']')) {
            (Ok(n), true) => {
                if n != removed {
                    out.push_str(&format!("[PHOTO_{}]", if n > removed { n - 1 } else { n }));
                }
                rest = &after[digits.len() + 1..];
            }
            _ => {
                out.push_str("[PHOTO_");
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Crops of an edited page are stale: remove them so the crop stage cuts the page again.
fn drop_crops(pages_dir: &Path, stem: &str) {
    let name = pages_dir.file_name().unwrap_or_default().to_string_lossy();
    let Some(prefix) = name.strip_suffix("_pages") else { return };
    let figs = pages_dir.with_file_name(format!("{prefix}_figures"));
    let index = figs.join("figures_index.json");
    let Some(Value::Array(recs)) = std::fs::read_to_string(&index).ok().and_then(|s| serde_json::from_str(&s).ok()) else { return };
    let (gone, keep): (Vec<Value>, Vec<Value>) = recs.into_iter().partition(|r| r["page"] == stem);
    if gone.is_empty() {
        return;
    }
    for r in &gone {
        if let Some(f) = r["file"].as_str() {
            let _ = std::fs::remove_file(figs.join(f));
        }
    }
    let _ = std::fs::write(&index, serde_json::to_string_pretty(&keep).unwrap_or_default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renumber_drops_the_removed_mark_and_shifts_later_ones() {
        assert_eq!(renumber("a [PHOTO_0] b [PHOTO_1] c [PHOTO_2]", 1), "a [PHOTO_0] b  c [PHOTO_1]");
        assert_eq!(renumber("[PHOTO_0][PHOTO_x]", 0), "[PHOTO_x]");
    }

    #[test]
    fn boxes_map_to_screen_and_back() {
        let r = fit(Size::new(200.0, 200.0), (100, 200)); // tall page: 100x200 area, centred
        assert_eq!((r.x, r.width, r.height), (50.0, 100.0, 200.0));
        let b = to_box(r, Point::new(60.0, 20.0), Point::new(100.0, 100.0));
        assert_eq!(b, [100.0, 100.0, 500.0, 500.0]);
        let back = to_rect(r, b);
        assert_eq!((back.x, back.y, back.width, back.height), (60.0, 20.0, 40.0, 80.0));
    }

    #[test]
    fn edits_save_to_the_cache_and_clear_stale_crops() {
        let root = std::env::temp_dir().join(format!("bangla_editor_test_{}", std::process::id()));
        let dirs = [root.join("bk_pages"), root.join("bk_local_ocr_cache"), root.join("bk_ocr_cache")];
        let figs = root.join("bk_figures");
        for d in [&dirs[0], &dirs[1], &figs] {
            std::fs::create_dir_all(d).unwrap();
        }
        let page = json!({"content_markdown": "x [PHOTO_0] y [PHOTO_1]",
                          "photos": [{"box_2d": [0, 0, 10, 10]}, {"box_2d": [20, 20, 30, 30]}]});
        std::fs::write(dirs[1].join("page_0005.json"), page.to_string()).unwrap();
        std::fs::write(figs.join("page_0005_fig_000.jpg"), "x").unwrap();
        let idx = json!([{"page": "page_0005", "file": "page_0005_fig_000.jpg"}, {"page": "page_0006", "file": "b.jpg"}]);
        std::fs::write(figs.join("figures_index.json"), idx.to_string()).unwrap();

        delete_box(&dirs, "page_0005", 0).unwrap();
        add_box(&dirs, "page_0005", [100.0, 100.0, 400.0, 900.0]).unwrap();
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(dirs[1].join("page_0005.json")).unwrap()).unwrap();
        assert_eq!(saved["content_markdown"], "x  y [PHOTO_0]");
        assert_eq!(saved["photos"].as_array().unwrap().len(), 2);
        assert_eq!(saved["photos"][1]["source"], "manual");
        assert!(!figs.join("page_0005_fig_000.jpg").exists());
        let left: Value = serde_json::from_str(&std::fs::read_to_string(figs.join("figures_index.json")).unwrap()).unwrap();
        assert_eq!(left, json!([{"page": "page_0006", "file": "b.jpg"}]));
        let _ = std::fs::remove_dir_all(&root);
    }
}
