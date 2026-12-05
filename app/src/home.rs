//! The home screen's book list: each recent book with its cover and how far it got, read from the work
//! folders the engine keeps next to engine_sidecar.py.
use std::collections::HashSet;
use std::path::Path;

use iced::widget::image;

#[derive(Debug, Clone)]
pub struct Book {
    pub path: String,
    pub title: String,
    pub cover: Option<image::Handle>,
    pub status: String,
}

/// Same as bangla_pdf_to_epub.book_prefix: the work-folder name of a book.
pub fn book_prefix(pdf: &str) -> String {
    let stem = Path::new(pdf).file_stem().unwrap_or_default().to_string_lossy();
    let mut out = String::new();
    for c in stem.chars() {
        if c.is_whitespace() || "\\/:*?\"<>|।".contains(c) {
            if !out.ends_with('_') {
                out.push('_');
            }
        } else {
            out.push(c);
        }
    }
    let name: String = out.trim_matches('_').chars().take(60).collect();
    if name.is_empty() { "book".into() } else { name }
}

fn stems(dir: &Path, ext: &str) -> HashSet<String> {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.starts_with("page_") && n.ends_with(ext))
                .map(|n| n.trim_end_matches(ext).to_string())
                .collect()
        })
        .unwrap_or_default()
}

/// (pdf path, title) -> cards for the home screen. Reads small files only; runs off the UI thread.
pub fn load(books: Vec<(String, String)>, base: &Path) -> Vec<Book> {
    books
        .into_iter()
        .map(|(path, title)| {
            let prefix = book_prefix(&path);
            let pages_dir = base.join(format!("{prefix}_pages"));
            let pages = stems(&pages_dir, ".jpg").len();
            let mut read = stems(&base.join(format!("{prefix}_local_ocr_cache")), ".json");
            read.extend(stems(&base.join(format!("{prefix}_ocr_cache")), ".json"));
            let body = pages.saturating_sub(1); // page 1 is the cover, never read
            let status = if !Path::new(&path).exists() {
                "File moved or deleted".to_string()
            } else if Path::new(&path).with_extension("epub").exists() {
                format!("EPUB ready · {pages} pages")
            } else if !read.is_empty() {
                format!("{} / {body} pages read", read.len().min(body))
            } else {
                "Not started".to_string()
            };
            let cover = ::image::open(pages_dir.join("page_0000.jpg")).ok().map(|img| {
                let img = img.thumbnail(240, 340).to_rgba8();
                image::Handle::from_rgba(img.width(), img.height(), img.into_raw())
            });
            Book { path, title, cover, status }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_matches_the_engine() {
        assert_eq!(book_prefix(r"C:\b\মহাতীর্থের শেষ যাত্রী ।। বিমল দে.pdf"), "মহাতীর্থের_শেষ_যাত্রী_বিমল_দে");
        assert_eq!(book_prefix(r"C:\b\Bhalobasa-kare-koy-by-avijit-roy.pdf"), "Bhalobasa-kare-koy-by-avijit-roy");
        assert_eq!(book_prefix(r"C:\b\  .pdf"), "book");
        assert_eq!(book_prefix(&format!("{}.pdf", "ক".repeat(70))).chars().count(), 60);
    }
}
