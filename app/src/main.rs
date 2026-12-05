//! Bangla PDF -> EPUB desktop app: Rust (iced) UI, Python engine (engine_sidecar.py) for OCR and EPUB.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod editor;
mod engine;
mod home;
mod style;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use iced::widget::text::Shaping;
use iced::widget::text_editor::{Action, Content, Edit, Motion};
use iced::widget::{
    button, canvas, column, container, horizontal_space, image, pick_list, progress_bar, row, scrollable, slider, stack,
    text, text_editor, text_input, toggler, Text,
};
use iced::{keyboard, window, Alignment, ContentFit, Element, Font, Length, Subscription, Task, Theme};
use serde_json::{json, Value};

use engine::{BookInfo, Ev, Job};
use style::{Btn, Chip, Tone};

const APP: &str = "Bangla PDF to EPUB";
const BN: Font = Font::with_name("Nirmala UI"); // Windows font with Bangla and Latin glyphs
const BOLD: Font = Font { weight: iced::font::Weight::Semibold, ..BN };
const MONO: Font = Font::with_name("Consolas");
const STEPS: [&str; 3] = ["Pages", "Photos", "EPUB"];
const ENGINES: [(&str, &str); 2] = [("EasyOCR", "easyocr"), ("OCRia-nano (fast)", "ocria")];
const LOG_MAX_LINES: usize = 4000; // keep the log light on low-RAM PCs
const THEMES: [&str; 3] = ["System", "Light", "Dark"];

/// Logical height of a maximized window (taskbar excluded). Read before iced makes the process DPI-aware.
fn work_height() -> i32 {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn GetSystemMetrics(index: i32) -> i32;
        }
        unsafe { GetSystemMetrics(62) } // SM_CYMAXIMIZED
    }
    #[cfg(not(windows))]
    0
}

fn main() -> iced::Result {
    let small_screen = (1..860).contains(&work_height()); // the 780 px window would run off the bottom
    iced::application(App::title, App::update, App::view)
        .subscription(App::subscription)
        .theme(App::theme)
        .default_font(BN)
        .window(window::Settings {
            size: iced::Size::new(1200.0, 780.0),
            min_size: Some(iced::Size::new(960.0, 600.0)),
            position: window::Position::Centered, // the OS default can push the bottom off a 1080p@125% screen
            ..Default::default()
        })
        .exit_on_close_request(false)
        .run_with(move || App::new(small_screen))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Offline,
    Gemini,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Tab {
    Preview,
    Photos,
    Log,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Idle,
    Running,
    Paused,
    Stopping,
    /// All pages read; waiting for the user to check the photo boxes, then Build EPUB.
    Review,
    Done,
    Stopped,
    Failed,
}

#[derive(Debug, Clone, PartialEq)]
struct Recent {
    name: String,
    path: String,
}

impl std::fmt::Display for Recent {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.name)
    }
}

#[derive(Debug, Clone)]
enum Msg {
    BrowsePdf,
    BrowseEpub,
    PdfPicked(Option<PathBuf>),
    EpubPicked(Option<PathBuf>),
    Recent(Recent),
    Title(String),
    Author(String),
    Info(Result<BookInfo, String>),
    Mode(Mode),
    ApiKey(String),
    ToggleKey,
    Engine(usize),
    Threads(u8),
    Rest(f32),
    Theme(&'static str),
    Start,
    Pause,
    Stop,
    OpenEpub,
    RevealEpub,
    OpenPage,
    Tab(Tab),
    /// (book the scan was for, (photos found, pages read))
    Photos(String, (Vec<Photo>, usize)),
    GoPage(usize),
    Edit(editor::Edit),
    DeleteBox,
    Scale(f32),
    Home,
    HomeLoaded(Vec<home::Book>),
    Step(i64),
    Seek(f32),
    Follow(bool),
    PageText(Action),
    LogEdit(Action),
    Tick,
    Close(window::Id),
}

struct App {
    cfg: Value,
    pdf: String,
    epub: String,
    title: String,
    author: String,
    mode: Mode,
    api_key: String,
    show_key: bool,
    engine: usize,
    threads: u8,
    rest: f32,
    theme_name: &'static str,
    system_dark: bool,
    themes: (Theme, Theme),
    book: Option<BookInfo>,
    loading: bool,
    job: Option<Job>,
    state: State,
    stage: String,
    step: usize,
    done_k: usize,
    total_n: usize,
    run_t0: Instant,
    stage_t0: Instant,
    pause_t: Option<Instant>,
    elapsed: Duration,
    ticks: u64,
    log: Content,
    tab: Tab,
    pages: Vec<PathBuf>,
    page_idx: usize,
    follow: bool,
    preview: Option<image::Handle>,
    preview_key: String,
    page_info: String,
    page_text: Content,
    epub_done: Option<String>,
    photos: Vec<Photo>,
    pages_read: usize,
    scanning: bool,
    /// the previewed page: pixel size and photo boxes (drawn and edited on top of it)
    page_size: (u32, u32),
    boxes: Vec<[f64; 4]>,
    selected: Option<usize>,
    scale: f32,
    home_books: Vec<home::Book>,
}

// ── settings (same file and keys as the old Tk app, so recent books carry over) ──
fn settings_path() -> PathBuf {
    let base = std::env::var("APPDATA").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("."));
    base.join("BanglaPdfToEpub").join("settings.json")
}

fn load_settings() -> Value {
    std::fs::read_to_string(settings_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}))
}

fn t<'a>(s: impl ToString) -> Text<'a> {
    text(s.to_string()).shaping(Shaping::Advanced) // Bangla conjuncts need full shaping
}

fn fmt_time(d: Duration) -> String {
    let s = d.as_secs();
    if s >= 3600 { format!("{}h {:02}m", s / 3600, s % 3600 / 60) } else { format!("{}m {:02}s", s / 60, s % 60) }
}

/// Gemini box_2d -> [ymin, xmin, ymax, xmax] in 0-1000 (same rules as layout_model.norm_box).
fn norm_box(v: &Value) -> Option<[f64; 4]> {
    let mut b = v;
    while let Some([inner]) = b.as_array().map(Vec::as_slice) {
        if !inner.is_array() {
            break;
        }
        b = inner;
    }
    let a = b.as_array().filter(|a| a.len() == 4)?;
    let mut o = [0.0; 4];
    for (i, x) in a.iter().enumerate() {
        o[i] = x.as_f64().or_else(|| x.as_str()?.trim().parse().ok())?.clamp(0.0, 1000.0);
    }
    (o[2] > o[0] && o[3] > o[1]).then_some(o)
}

/// Page cache JSON -> readable text (mirrors the old app's page_text).
fn page_text(meta: &Value) -> String {
    let md = meta["content_markdown"].as_str().unwrap_or("");
    let md = md.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#x27;", "'");
    let md = md.replace("&#39;", "'").replace("&amp;", "&");
    let mut out = String::new();
    let mut rest = md.as_str();
    while let Some(i) = rest.find("[PHOTO_") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 7..];
        let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
        match (digits.parse::<usize>(), after[digits.len()..].starts_with(']')) {
            (Ok(n), true) => {
                out.push_str(&format!("[ photo {} ]", n + 1));
                rest = &after[digits.len() + 1..];
            }
            _ => {
                out.push_str("[PHOTO_");
                rest = after;
            }
        }
    }
    out.push_str(rest);
    let lines: Vec<&str> = out
        .lines()
        .map(|l| if l.starts_with('#') { l.trim_start_matches('#').trim_start() } else { l })
        .collect();
    let out = lines.join("\n").replace("**", "");
    if out.trim().is_empty() { "(no text on this page)".into() } else { out.trim().to_string() }
}

fn stage_of(line: &str) -> Option<char> {
    let i = line.find("[STAGE ")?;
    line[i + 7..].chars().next().filter(char::is_ascii_digit)
}

/// Merged page info: the Gemini cache wins for photos/heading; the offline cache adds page_format.
fn read_meta(dirs: &[PathBuf], stem: &str) -> Option<Value> {
    let mut merged = serde_json::Map::new();
    let mut found = false;
    for d in dirs {
        let f = std::fs::read_to_string(d.join(format!("{stem}.json"))).ok();
        if let Some(Value::Object(m)) = f.and_then(|s| serde_json::from_str(&s).ok()) {
            merged.extend(m); // a file being written right now just fails to parse
            found = true;
        }
    }
    found.then_some(Value::Object(merged))
}

fn photo_boxes(meta: &Value) -> Vec<[f64; 4]> {
    meta["photos"].as_array().map(|a| a.iter().filter_map(|p| norm_box(&p["box_2d"])).collect()).unwrap_or_default()
}

/// One photo found on a page, cut out as a small thumbnail.
#[derive(Debug, Clone)]
struct Photo {
    key: String,
    page: usize,
    thumb: image::Handle,
}

/// The box (0-1000, [ymin, xmin, ymax, xmax]) cut out of the page, at most 240 px a side.
fn crop_photo(img: &::image::DynamicImage, b: [f64; 4]) -> ::image::RgbaImage {
    let (w, h) = (img.width() as f64, img.height() as f64);
    let (x, y) = ((b[1] * w / 1000.0) as u32, (b[0] * h / 1000.0) as u32);
    let (cw, ch) = ((((b[3] - b[1]) * w / 1000.0) as u32).max(1), (((b[2] - b[0]) * h / 1000.0) as u32).max(1));
    let cut = img.crop_imm(x, y, cw, ch);
    if cut.width().max(cut.height()) > 240 { cut.thumbnail(240, 240).to_rgba8() } else { cut.to_rgba8() } // thumbnail() also enlarges
}

/// (every photo found so far in page order, pages read); photos already in `old` are reused, not cut again.
/// Runs off the UI thread.
fn scan_photos(pages: Vec<PathBuf>, dirs: Vec<PathBuf>, old: Vec<Photo>) -> (Vec<Photo>, usize) {
    let (mut out, mut read) = (vec![], 0);
    for (i, p) in pages.iter().enumerate().skip(1) {
        // page 1 is the cover
        let stem = p.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let Some(meta) = read_meta(&dirs, &stem) else { continue };
        read += 1;
        let mut page_img = None;
        for b in photo_boxes(&meta) {
            let key = format!("{stem}|{b:?}");
            if let Some(o) = old.iter().find(|o| o.key == key) {
                out.push(Photo { page: i, ..o.clone() });
                continue;
            }
            let Some(img) = page_img.get_or_insert_with(|| ::image::open(p).ok()) else { break };
            let t = crop_photo(img, b);
            out.push(Photo { key, page: i, thumb: image::Handle::from_rgba(t.width(), t.height(), t.into_raw()) });
        }
    }
    (out, read)
}

impl App {
    fn new(small_screen: bool) -> (Self, Task<Msg>) {
        let cfg = load_settings();
        let s = |k: &str| cfg[k].as_str().unwrap_or("").to_string();
        let app = App {
            mode: if s("mode") == "Gemini" { Mode::Gemini } else { Mode::Offline },
            engine: ENGINES.iter().position(|(l, _)| *l == s("engine")).unwrap_or(0),
            threads: cfg["threads"].as_u64().unwrap_or(2).clamp(1, 4) as u8,
            rest: cfg["rest"].as_f64().unwrap_or(0.5).clamp(0.0, 2.0) as f32,
            theme_name: THEMES.into_iter().find(|n| *n == s("theme")).unwrap_or("System"),
            api_key: engine::api_key(),
            system_dark: engine::system_dark(),
            themes: style::themes(),
            cfg,
            pdf: String::new(),
            epub: String::new(),
            title: String::new(),
            author: String::new(),
            show_key: false,
            book: None,
            loading: false,
            job: None,
            state: State::Idle,
            stage: "Ready".into(),
            step: 0,
            done_k: 0,
            total_n: 0,
            run_t0: Instant::now(),
            stage_t0: Instant::now(),
            pause_t: None,
            elapsed: Duration::ZERO,
            ticks: 0,
            log: Content::new(),
            tab: Tab::Preview,
            pages: vec![],
            page_idx: 0,
            follow: true,
            preview: None,
            preview_key: String::new(),
            page_info: "Choose a scanned PDF to begin.".into(),
            page_text: Content::with_text("The text read from each page appears here."),
            epub_done: None,
            photos: vec![],
            pages_read: 0,
            scanning: false,
            page_size: (1, 1),
            boxes: vec![],
            selected: None,
            scale: 1.0,
            home_books: vec![],
        };
        let mut app = app;
        // `bangla-epub.exe book.pdf` (or "Open with") opens that book right away
        let open = match std::env::args().nth(1) {
            Some(pdf) if Path::new(&pdf).is_file() => app.load_pdf(pdf),
            _ => app.load_home(),
        };
        let fit = if small_screen { window::get_latest().and_then(|id| window::maximize(id, true)) } else { Task::none() };
        let scale = window::get_latest().and_then(window::get_scale_factor).map(Msg::Scale);
        (app, Task::batch([open, fit, scale]))
    }

    fn running(&self) -> bool {
        matches!(self.state, State::Running | State::Paused | State::Stopping)
    }

    fn title(&self) -> String {
        let pct = 100 * self.done_k / self.total_n.max(1);
        match self.state {
            State::Running => format!("{pct}% · {} — {APP}", self.stage),
            State::Paused => format!("Paused — {APP}"),
            State::Review => format!("Check the photos — {APP}"),
            State::Done => format!("Done — {APP}"),
            _ => APP.into(),
        }
    }

    fn theme(&self) -> Theme {
        let dark = match self.theme_name {
            "Dark" => true,
            "Light" => false,
            _ => self.system_dark,
        };
        if dark { self.themes.1.clone() } else { self.themes.0.clone() }
    }

    fn subscription(&self) -> Subscription<Msg> {
        let mut subs = vec![keyboard::on_key_press(shortcut), window::close_requests().map(Msg::Close)];
        if self.job.is_some() {
            subs.push(iced::time::every(Duration::from_millis(250)).map(|_| Msg::Tick));
        }
        Subscription::batch(subs)
    }

    fn save_settings(&mut self) {
        let c = self.cfg.as_object_mut().expect("settings are an object");
        c.insert("mode".into(), json!(if self.mode == Mode::Gemini { "Gemini" } else { "Offline" }));
        c.insert("threads".into(), json!(self.threads));
        c.insert("rest".into(), json!((self.rest * 100.0).round() / 100.0));
        c.insert("theme".into(), json!(self.theme_name));
        c.insert("engine".into(), json!(ENGINES[self.engine].0));
        let p = settings_path();
        let _ = std::fs::create_dir_all(p.parent().unwrap_or(Path::new(".")));
        let _ = std::fs::write(p, serde_json::to_string_pretty(&self.cfg).unwrap_or_default()); // never blocks the app
    }

    /// Folder of the current book, else of the last recent book, else the project folder.
    fn start_dir(&self) -> PathBuf {
        let last = self.recents().into_iter().next().map(|r| r.path).unwrap_or_default();
        [self.pdf.as_str(), last.as_str()]
            .iter()
            .filter_map(|p| Path::new(p).parent())
            .find(|d| d.is_dir() && !d.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(engine::engine_dir)
    }

    /// Covers and progress of the recent books, read in the background.
    fn load_home(&self) -> Task<Msg> {
        let books: Vec<(String, String)> = self
            .recents()
            .into_iter()
            .map(|r| {
                let title = self.cfg["books"][&r.path]["title"].as_str().filter(|t| !t.is_empty()).map(String::from);
                let stem = Path::new(&r.path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                (r.path, title.unwrap_or(stem))
            })
            .collect();
        Task::perform(
            async move {
                let (tx, rx) = iced::futures::channel::oneshot::channel();
                std::thread::spawn(move || tx.send(home::load(books, &engine::engine_dir())));
                rx.await.unwrap_or_default()
            },
            Msg::HomeLoaded,
        )
    }

    fn recents(&self) -> Vec<Recent> {
        let list = self.cfg["recent"].as_array().cloned().unwrap_or_default();
        list.iter()
            .filter_map(Value::as_str)
            .map(|p| Recent {
                name: Path::new(p).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                path: p.into(),
            })
            .collect()
    }

    fn load_pdf(&mut self, path: String) -> Task<Msg> {
        if self.running() {
            warn("Conversion running", "Stop the current conversion before choosing another book.");
            return Task::none();
        }
        let p = Path::new(&path);
        self.epub = p.with_extension("epub").to_string_lossy().into_owned();
        let saved = &self.cfg["books"][&path];
        if saved.is_object() {
            self.title = saved["title"].as_str().unwrap_or("").into();
            self.author = saved["author"].as_str().unwrap_or("").into();
        } else {
            self.title = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            self.author.clear();
        }
        self.pdf = path.clone();
        self.state = State::Idle;
        self.stage = "Ready".into();
        (self.book, self.pages, self.page_idx, self.loading, self.preview) = (None, vec![], 0, true, None);
        (self.photos, self.pages_read) = (vec![], 0);
        self.preview_key.clear();
        self.page_info = "Opening the PDF…".into();
        Task::perform(engine::info(path), Msg::Info)
    }

    fn start(&mut self) {
        if self.running() || self.loading {
            return;
        }
        if self.pdf.trim().is_empty() || self.epub.trim().is_empty() {
            return warn("Missing fields", "Please choose the PDF and where to save the EPUB.");
        }
        if !Path::new(self.pdf.trim()).exists() {
            return error("File error", "The selected PDF file does not exist.");
        }
        let key = self.api_key.trim();
        if self.mode == Mode::Gemini && key.is_empty() {
            return warn("No API key", "Paste a Gemini API key, or switch to Offline.");
        }
        let pdf = self.pdf.trim().to_string();
        let job = json!({
            "pdf": pdf,
            "api_key": if self.mode == Mode::Gemini { Value::from(key) } else { Value::Null },
            "epub_out": self.epub.trim(),
            "title": if self.title.trim().is_empty() { Value::Null } else { Value::from(self.title.trim()) },
            "author": self.author.trim(),
            "threads": self.threads,
            "sleep": (self.rest * 100.0).round() / 100.0,
            "ocr": ENGINES[self.engine].1,
            // first pass stops for the photo review; "Build EPUB" (pressed in review) crops and builds
            "review": self.state != State::Review,
        });
        match Job::start(&job) {
            Ok(j) => self.job = Some(j),
            Err(e) => return error("Cannot start", &e),
        }
        let mut recent: Vec<Value> = vec![json!(pdf)];
        recent.extend(self.recents().into_iter().filter(|r| r.path != pdf).map(|r| json!(r.path)).take(5));
        let keep: Vec<String> = recent.iter().filter_map(|v| v.as_str().map(String::from)).collect();
        let mut books = self.cfg["books"].as_object().cloned().unwrap_or_default();
        books.retain(|k, _| keep.contains(k));
        books.insert(pdf, json!({"title": self.title.trim(), "author": self.author.trim()}));
        self.cfg["recent"] = Value::Array(recent);
        self.cfg["books"] = Value::Object(books);
        self.save_settings();
        let now = Instant::now();
        (self.run_t0, self.stage_t0, self.pause_t, self.elapsed) = (now, now, None, Duration::ZERO);
        (self.state, self.step, self.done_k, self.total_n) = (State::Running, 0, 0, 0);
        self.stage = "Starting…".into();
        (self.follow, self.epub_done) = (true, None);
        self.log = Content::new();
    }

    fn on_event(&mut self, ev: Ev) {
        match ev {
            Ev::Log(line) => {
                if let Some(n) = stage_of(&line) {
                    self.stage = match n {
                        '0' => "Reading PDF pages",
                        '1' => "Reading text with Gemini",
                        '2' => "Reading text and finding photos",
                        '3' => "Cropping photos",
                        '6' => "Building the EPUB",
                        _ => "Working…",
                    }
                    .into();
                    self.step = match n {
                        '0' | '1' | '2' => 0,
                        '3' => 1,
                        _ => 2,
                    };
                    (self.stage_t0, self.done_k, self.total_n) = (Instant::now(), 0, 0);
                }
                self.log.perform(Action::Move(Motion::DocumentEnd));
                self.log.perform(Action::Edit(Edit::Paste(Arc::new(line + "\n"))));
                if self.log.line_count() > LOG_MAX_LINES {
                    let all = self.log.text();
                    let keep: Vec<&str> = all.lines().skip(LOG_MAX_LINES / 4).collect();
                    self.log = Content::with_text(&keep.join("\n"));
                    self.log.perform(Action::Move(Motion::DocumentEnd));
                }
            }
            Ev::Progress(k, n) => (self.done_k, self.total_n) = (k, n),
            Ev::Done(path) => {
                self.state = State::Done;
                self.step = STEPS.len();
                self.refresh_pages();
                let n = self.pages.len().max(1); // whole book; the last stage (EPUB) reports no page count
                (self.done_k, self.total_n) = (n, n);
                self.stage = "Done: the EPUB is saved".into();
                self.epub_done = Some(path);
            }
            Ev::Review => {
                (self.state, self.step) = (State::Review, 1);
                self.stage = "Photos found: check them, then press Next".into();
                self.tab = Tab::Photos;
            }
            Ev::Stopped => {
                self.state = State::Stopped;
                self.stage = "Stopped. Finished pages are saved; press Resume to continue.".into();
            }
            Ev::Error(msg) => {
                self.state = State::Failed;
                self.stage = "Stopped with an error (see the Log tab)".into();
                error("Conversion failed", &msg);
            }
            Ev::Exited => {
                self.job = None;
                if self.running() {
                    self.state = State::Failed;
                    self.stage = "The reading engine stopped unexpectedly (see the Log tab)".into();
                    error(
                        "The reading engine stopped",
                        "The reading engine closed without finishing, most often because the PC ran out of memory.\n\nClose other programs (browsers use a lot), set CPU threads to 1 or 2, then press Resume conversion. Finished pages are kept.",
                    );
                }
                self.elapsed = self.pause_t.unwrap_or_else(Instant::now) - self.run_t0;
                self.pause_t = None;
            }
        }
    }

    fn refresh_pages(&mut self) {
        let Some(book) = &self.book else { return };
        let mut pages: Vec<PathBuf> = std::fs::read_dir(&book.dirs[0])
            .map(|rd| {
                rd.filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        let n = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                        n.starts_with("page_") && n.ends_with(".jpg")
                    })
                    .collect()
            })
            .unwrap_or_default();
        pages.sort();
        self.pages = pages;
    }

    fn page_done(&self, p: &Path) -> bool {
        let stem = p.file_stem().unwrap_or_default().to_string_lossy();
        self.book.as_ref().is_some_and(|b| b.dirs[1..].iter().any(|d| d.join(format!("{stem}.json")).exists()))
    }

    fn meta(&self, p: &Path) -> Option<Value> {
        read_meta(&self.book.as_ref()?.dirs[1..], &p.file_stem()?.to_string_lossy())
    }

    /// Boxes can be fixed by hand while no run is going (the engine is not writing the page files).
    fn editable(&self) -> bool {
        !self.running() && self.book.is_some() && self.page_idx > 0 && self.page_idx < self.pages.len()
    }

    /// Save a hand edit of the current page's photo boxes, then redraw the page and the gallery.
    fn change_boxes(&mut self, save: impl FnOnce(&[PathBuf; 3], &str) -> Result<(), String>) -> Task<Msg> {
        if !self.editable() {
            return Task::none();
        }
        let (Some(book), Some(page)) = (&self.book, self.pages.get(self.page_idx)) else { return Task::none() };
        let stem = page.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        if let Err(e) = save(&book.dirs, &stem) {
            error("Could not save the photo box", &e);
        }
        self.render();
        self.scan()
    }

    /// Refresh the Photos gallery in the background (one scan at a time).
    fn scan(&mut self) -> Task<Msg> {
        let Some(book) = &self.book else { return Task::none() };
        if self.scanning {
            return Task::none();
        }
        self.scanning = true;
        let (pdf, pages, dirs, old) = (self.pdf.clone(), self.pages.clone(), book.dirs[1..].to_vec(), self.photos.clone());
        Task::perform(
            async move {
                let (tx, rx) = iced::futures::channel::oneshot::channel();
                std::thread::spawn(move || tx.send(scan_photos(pages, dirs, old)));
                rx.await.unwrap_or_default()
            },
            move |found| Msg::Photos(pdf.clone(), found),
        )
    }

    fn render(&mut self) {
        let Some(book) = &self.book else { return };
        if self.pages.is_empty() {
            if self.preview_key != "cover" {
                self.preview_key = "cover".into();
                self.preview = Some(book.cover.clone());
                self.page_info = format!("{} pages. Page 1, shown here, will be the cover.", book.pages);
                let hint = if book.resumable { "Some pages were read before: Start resumes." } else { "Press Start to read this book." };
                self.page_text = Content::with_text(hint);
            }
            return;
        }
        self.page_idx = self.page_idx.min(self.pages.len() - 1);
        let path = self.pages[self.page_idx].clone();
        let meta = if self.page_idx > 0 { self.meta(&path) } else { None };
        let key = format!("{}|{}", path.display(), meta.as_ref().map(Value::to_string).unwrap_or_default());
        if key == self.preview_key {
            return;
        }
        if !self.preview_key.starts_with(&format!("{}|", path.display())) {
            self.selected = None; // another page
        }
        self.preview_key = key;
        let photos = meta.as_ref().map(photo_boxes).unwrap_or_default();
        self.preview = ::image::open(&path).ok().map(|img| {
            let img = img.thumbnail(1100, 1500).to_rgba8(); // enough for the panel, light on RAM
            self.page_size = (img.width(), img.height());
            image::Handle::from_rgba(img.width(), img.height(), img.into_raw())
        });
        self.boxes = photos.clone(); // drawn on top of the page by the editor
        self.selected = self.selected.filter(|&i| i < photos.len());
        let n = format!("Page {} / {}", self.page_idx + 1, self.pages.len());
        (self.page_info, self.page_text) = match (&meta, self.page_idx) {
            (_, 0) => (
                format!("{n}  ·  Cover (used whole as the EPUB cover)"),
                Content::with_text("Cover page: used whole as the EPUB cover, so no text is read."),
            ),
            (None, _) => (format!("{n}  ·  not read yet"), Content::with_text("Not read yet.")),
            (Some(m), _) => {
                let fmt = m["page_format"].as_str().unwrap_or(if photos.is_empty() { "text" } else { "text+photo" });
                let mut info = format!("{n}  ·  {fmt}  ·  {} photo(s)", photos.len());
                if let Some(h) = m["heading"].as_str().filter(|h| !h.is_empty()) {
                    info += &format!("  ·  chapter: {h}");
                }
                (info, Content::with_text(&page_text(m)))
            }
        };
    }

    fn update(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            // async dialogs run on their own thread: on the UI thread the Windows dialog hangs on "Working on it…"
            Msg::BrowsePdf => {
                if !self.running() {
                    let d = rfd::AsyncFileDialog::new().add_filter("PDF files", &["pdf"]).set_directory(self.start_dir());
                    return Task::perform(d.pick_file(), |f| Msg::PdfPicked(f.map(|f| f.path().to_path_buf())));
                }
            }
            Msg::BrowseEpub => {
                let d = rfd::AsyncFileDialog::new().add_filter("EPUB files", &["epub"]).set_directory(self.start_dir());
                return Task::perform(d.save_file(), |f| Msg::EpubPicked(f.map(|f| f.path().to_path_buf())));
            }
            Msg::PdfPicked(Some(f)) => return self.load_pdf(f.to_string_lossy().into_owned()),
            Msg::EpubPicked(Some(f)) => self.epub = f.with_extension("epub").to_string_lossy().into_owned(),
            Msg::PdfPicked(None) | Msg::EpubPicked(None) => {}
            Msg::Recent(r) => {
                if Path::new(&r.path).exists() {
                    return self.load_pdf(r.path);
                }
                warn("Not found", &format!("This PDF was moved or deleted:\n{}", r.path));
            }
            Msg::Title(s) => self.title = s,
            Msg::Author(s) => self.author = s,
            Msg::Info(res) => {
                self.loading = false;
                match res {
                    Ok(b) => {
                        self.book = Some(b);
                        self.refresh_pages();
                        self.render();
                        return self.scan(); // photos from an earlier run show right away
                    }
                    Err(e) => self.page_info = format!("Could not open this PDF: {e}"),
                }
            }
            Msg::Mode(m) => self.mode = m,
            Msg::ApiKey(k) => self.api_key = k,
            Msg::ToggleKey => self.show_key = !self.show_key,
            Msg::Engine(i) => self.engine = i,
            Msg::Threads(n) => self.threads = n,
            Msg::Rest(r) => self.rest = r,
            Msg::Theme(name) => {
                self.theme_name = name;
                self.save_settings();
            }
            Msg::Start => self.start(),
            Msg::Pause => match (self.state, self.job.as_mut()) {
                (State::Running, Some(j)) => {
                    j.send("pause");
                    self.pause_t = Some(Instant::now());
                    self.state = State::Paused;
                }
                (State::Paused, Some(j)) => {
                    j.send("resume");
                    let d = self.pause_t.take().map(|p| p.elapsed()).unwrap_or_default();
                    self.run_t0 += d; // paused time does not count toward elapsed time or speed
                    self.stage_t0 += d;
                    self.state = State::Running;
                }
                _ => {}
            },
            Msg::Stop => {
                if let (true, Some(j)) = (self.running(), self.job.as_mut()) {
                    j.send("stop");
                    self.state = State::Stopping;
                }
            }
            Msg::OpenEpub => {
                if let Some(p) = &self.epub_done {
                    if engine::can_open_epub() {
                        engine::open(p);
                    } else {
                        warn(
                            "No e-book reader on this PC",
                            "The EPUB is saved, but Windows has no working app for .epub files, so it cannot open it.\n\nInstall a free reader such as Thorium Reader (Microsoft Store) or Calibre, then press Open EPUB again. You can also copy the file to your phone or e-reader.\n\nThe file is shown in its folder now.",
                        );
                        engine::reveal(p);
                    }
                }
            }
            Msg::RevealEpub => self.epub_done.iter().for_each(|p| engine::reveal(p)),
            Msg::OpenPage => {
                if let Some(p) = self.pages.get(self.page_idx) {
                    engine::open(&p.to_string_lossy());
                }
            }
            Msg::Tab(tab) => {
                self.tab = tab;
                if tab == Tab::Photos {
                    return self.scan();
                }
            }
            Msg::Photos(pdf, found) => {
                self.scanning = false;
                if pdf == self.pdf {
                    (self.photos, self.pages_read) = found;
                }
            }
            Msg::GoPage(i) => {
                (self.tab, self.follow, self.page_idx) = (Tab::Preview, false, i);
                self.render();
            }
            Msg::Scale(s) => self.scale = s,
            Msg::HomeLoaded(books) => self.home_books = books,
            Msg::Home => {
                if !self.running() {
                    (self.pdf, self.epub, self.title, self.author) = (String::new(), String::new(), String::new(), String::new());
                    (self.book, self.pages, self.preview, self.epub_done) = (None, vec![], None, None);
                    (self.photos, self.boxes, self.selected, self.page_idx) = (vec![], vec![], None, 0);
                    (self.state, self.stage, self.tab) = (State::Idle, "Ready".into(), Tab::Preview);
                    self.preview_key.clear();
                    return self.load_home();
                }
            }
            Msg::Edit(editor::Edit::Select(i)) => self.selected = i,
            Msg::Edit(editor::Edit::Add(b)) => return self.change_boxes(|dirs, stem| editor::add_box(dirs, stem, b)),
            Msg::DeleteBox => {
                if let Some(i) = self.selected.take() {
                    return self.change_boxes(|dirs, stem| editor::delete_box(dirs, stem, i));
                }
            }
            Msg::Step(d) => {
                self.follow = false;
                self.page_idx = (self.page_idx as i64 + d).max(0) as usize;
                self.render();
            }
            Msg::Seek(v) => {
                self.follow = false;
                self.page_idx = v.round() as usize;
                self.render();
            }
            Msg::Follow(on) => self.follow = on,
            Msg::PageText(a) | Msg::LogEdit(a) if a.is_edit() => {} // read-only, but text can be selected and copied
            Msg::PageText(a) => self.page_text.perform(a),
            Msg::LogEdit(a) => self.log.perform(a),
            Msg::Tick => {
                let events: Vec<Ev> = self.job.as_ref().map(|j| j.rx.try_iter().collect()).unwrap_or_default();
                let finished = events.iter().any(|e| matches!(e, Ev::Exited));
                for ev in events {
                    self.on_event(ev);
                }
                self.ticks += 1;
                if self.ticks % 4 == 0 {
                    self.refresh_pages(); // once a second: new page images and cache files
                    if self.running() && self.follow && !self.pages.is_empty() {
                        let last = self.pages.len() - 1;
                        self.page_idx = (1..=last).rev().find(|&i| self.page_done(&self.pages[i])).unwrap_or(last);
                    }
                }
                self.render();
                if finished || self.ticks % 20 == 0 {
                    return self.scan(); // new photos every 5 s, and the final set when the run ends
                }
            }
            Msg::Close(id) => {
                if self.running()
                    && rfd::MessageDialog::new()
                        .set_title("Conversion running")
                        .set_description(
                            "A conversion is still running. Close anyway?\nFinished pages are saved and the next run resumes.",
                        )
                        .set_buttons(rfd::MessageButtons::YesNo)
                        .show()
                        != rfd::MessageDialogResult::Yes
                {
                    return Task::none();
                }
                self.job = None; // dropping the job stops the engine
                self.save_settings();
                return window::close(id);
            }
        }
        Task::none()
    }

    // ── view ─────────────────────────────────────────────────────────────────
    fn view(&self) -> Element<'_, Msg> {
        let body = row![self.sidebar(), self.main()].height(Length::Fill);
        container(body).style(style::page).width(Length::Fill).height(Length::Fill).into()
    }

    fn sidebar(&self) -> Element<'_, Msg> {
        let idle = !self.running();
        let recent = pick_list(self.recents(), None::<Recent>, Msg::Recent)
            .placeholder("Recent")
            .text_size(13)
            .padding([4, 8])
            .style(style::pick);
        let book = card("Book",
            Some(recent.into()),
            column![
                field(
                    "Scanned PDF",
                    row![file_box(&self.pdf, "No PDF chosen"), small_button("Browse", idle.then_some(Msg::BrowsePdf))]
                        .spacing(8)
                        .align_y(Alignment::Center)
                ),
                field(
                    "Save EPUB as",
                    row![file_box(&self.epub, "Chosen with the PDF"), small_button("Change", Some(Msg::BrowseEpub))]
                        .spacing(8)
                        .align_y(Alignment::Center)
                ),
                field("Title", text_input("Book title (optional)", &self.title).on_input(Msg::Title).padding(8).size(14)),
                field("Author", text_input("Author (optional)", &self.author).on_input(Msg::Author).padding(8).size(14)),
            ]
            .spacing(12)
            .into(),
        );

        let offline = self.mode == Mode::Offline;
        let mut reader = column![
            segmented(&[("Offline", Msg::Mode(Mode::Offline), offline), ("Gemini", Msg::Mode(Mode::Gemini), !offline)]),
            hint(if offline {
                "Runs on this PC with no internet. Uses the trained layout model and text corrector."
            } else {
                "Sends page images to Google Gemini. Faster, more accurate text. Needs an API key and internet."
            }),
        ]
        .spacing(8);
        if !offline {
            reader = reader.push(field(
                "Gemini API key",
                row![
                    text_input("Paste your key", &self.api_key).on_input(Msg::ApiKey).secure(!self.show_key).padding(8).size(13),
                    small_button(if self.show_key { "Hide" } else { "Show" }, Some(Msg::ToggleKey)),
                ]
                .spacing(8),
            ));
        }
        let engines: Vec<(&str, Msg, bool)> =
            ENGINES.iter().enumerate().map(|(i, (l, _))| (*l, Msg::Engine(i), self.engine == i)).collect();
        reader = reader.push(field("Offline text reader", segmented(&engines)));
        reader = reader.push(hint(if self.engine == 0 {
            "EasyOCR: about 1 minute per page; keeps joined letters (যুক্তাক্ষর) best."
        } else {
            "OCRia-nano-1: a few seconds per page; may drop some joined letters."
        }));
        let corrector = engine::engine_dir().join("bangla_ai_ocr").join("models").join("text_corrector.json").exists();
        reader = reader.push(hint(match (offline, corrector) {
            (true, true) => "Bangla text correction: spelling rules and learned word fixes run on every page.",
            (true, false) => "Bangla text correction: spelling rules run on every page (learned fixes not trained yet).",
            _ => "Bangla text correction: Gemini fixes spelling as it reads.",
        }));
        let reader = card("Text reader", None, reader.into());

        let load = card("PC load",
            None,
            column![
                labeled_slider("CPU threads", self.threads.to_string(), slider(1..=4, self.threads, Msg::Threads).into()),
                labeled_slider(
                    "Rest per page",
                    format!("{:.2} s", self.rest),
                    slider(0.0..=2.0, self.rest, Msg::Rest).step(0.25_f32).into()
                ),
                hint("Fewer threads and longer rests keep a laptop cool, but run slower."),
            ]
            .spacing(8)
            .into(),
        );

        let header = column![
            row![
                t("বাংলা PDF → EPUB").font(BOLD).size(22),
                horizontal_space(),
                small_button("Home", (self.book.is_some() && idle).then_some(Msg::Home)),
            ]
            .align_y(Alignment::Center),
            t("Scanned book in, e-book out. Page 1 becomes the cover.").size(13).style(style::muted),
        ]
        .spacing(4);
        let footer = column![
            hint("Finished pages are saved. Stop or close at any time; the next run resumes."),
            hint("Ctrl+O open · Ctrl+Enter start · Ctrl+P pause · ← → pages"),
            row![
                t("Theme").size(13).style(style::muted),
                pick_list(THEMES, Some(self.theme_name), Msg::Theme).text_size(13).padding([4, 8]).style(style::pick)
            ]
            .spacing(8)
            .align_y(Alignment::Center),
        ]
        .spacing(8);
        let pad = iced::Padding { top: 16.0, right: 20.0, bottom: 16.0, left: 16.0 }; // room for the scrollbar
        let bar = scrollable::Scrollbar::new().width(6).scroller_width(6).margin(3);
        let settings = scrollable(column![header, book, reader, load, footer].spacing(12).padding(pad))
            .direction(scrollable::Direction::Vertical(bar))
            .style(style::thin_scrollbar)
            .height(Length::Fill);

        let resume = self.book.as_ref().is_some_and(|b| b.resumable) || matches!(self.state, State::Stopped | State::Failed);
        let start_label = match self.state {
            State::Running | State::Paused | State::Stopping => "Converting…",
            State::Review => "Next: build EPUB",
            _ if resume => "Resume conversion",
            _ => "Start conversion",
        };
        let can_start = idle && !self.loading && !self.pdf.trim().is_empty();
        let start = button(t(start_label).font(BOLD).size(15).width(Length::Fill).center())
            .on_press_maybe(can_start.then_some(Msg::Start))
            .padding(12)
            .width(Length::Fill)
            .style(style::btn(Btn::Primary));
        let can_pause = matches!(self.state, State::Running | State::Paused);
        let finished = self.epub_done.is_some();
        let mut controls = column![start].spacing(8).padding(16); // buttons appear only when they can be used
        if can_pause {
            controls = controls.push(
                row![
                    wide_button(if self.state == State::Paused { "Resume" } else { "Pause" }, Btn::Outline(Tone::Warn), Some(Msg::Pause)),
                    wide_button("Stop", Btn::Outline(Tone::Danger), Some(Msg::Stop)),
                ]
                .spacing(8),
            );
        }
        if finished {
            controls = controls.push(
                row![
                    wide_button("Open EPUB", Btn::Secondary, Some(Msg::OpenEpub)),
                    wide_button("Show in folder", Btn::Secondary, Some(Msg::RevealEpub)),
                ]
                .spacing(8),
            );
        }
        container(column![settings, controls]).width(350).height(Length::Fill).style(style::sidebar).into()
    }

    fn main(&self) -> Element<'_, Msg> {
        if self.book.is_none() && !self.loading && !self.running() {
            return self.home();
        }
        let tone = match self.state {
            State::Done => Tone::Success,
            State::Paused | State::Stopped | State::Stopping => Tone::Warn,
            State::Failed => Tone::Danger,
            _ => Tone::Primary,
        };
        let frac = if self.state == State::Done { 1.0 } else { self.done_k as f32 / self.total_n.max(1) as f32 };
        let stage = match self.state {
            State::Paused => "Paused (the current page finishes first)".to_string(),
            State::Stopping => "Stopping after the current page…".to_string(),
            _ => self.stage.clone(),
        };
        let active = self.state != State::Idle;
        // each step opens what it made: pages -> Preview, photos -> Photos, EPUB -> the book
        let n_photos = self.photos.len();
        let steps = row(STEPS.iter().enumerate().map(|(i, name)| {
            let kind = if i < self.step {
                Chip::Done
            } else if i == self.step && active {
                Chip::Current
            } else {
                Chip::Pending
            };
            let (status, tone) = match kind {
                Chip::Done => ("✓ Done", style::tone_text(Tone::Success)),
                Chip::Current => ("In progress", style::tone_text(Tone::Primary)),
                Chip::Pending => ("Waiting", style::tone_text(Tone::Muted)),
            };
            let body = self.book.as_ref().map_or(0, |b| b.pages.saturating_sub(1)); // the cover is not read
            let (detail, msg) = match i {
                0 if kind == Chip::Current && self.pages_read > 0 => {
                    (Some(format!("{} / {body} read", self.pages_read)), Some(Msg::Tab(Tab::Preview)))
                }
                0 => (self.book.as_ref().map(|b| format!("{} pages", b.pages)), Some(Msg::Tab(Tab::Preview))),
                1 if self.state == State::Review => (Some(format!("{n_photos} found · check them")), Some(Msg::Tab(Tab::Photos))),
                1 => ((n_photos > 0).then(|| format!("{n_photos} found")), Some(Msg::Tab(Tab::Photos))),
                _ => (self.epub_done.as_ref().map(|_| "open".to_string()), self.epub_done.as_ref().map(|_| Msg::OpenEpub)),
            };
            let sub = detail.map_or(status.to_string(), |d| format!("{status} · {d}"));
            button(column![t(*name).font(BOLD).size(13), t(sub).size(11).style(tone)].spacing(1))
                .on_press_maybe(msg)
                .padding([8, 12])
                .width(Length::Fill)
                .style(style::step(kind))
                .into()
        }))
        .spacing(8);
        let now = self.pause_t.unwrap_or_else(Instant::now);
        let per_page = (now - self.stage_t0).as_secs_f64() / self.done_k.max(1) as f64;
        let has_rate = self.running() && self.done_k > 0;
        let elapsed = if self.job.is_some() { now - self.run_t0 } else { self.elapsed };
        let dash = || "—".to_string();
        let tiles = row![
            tile("Pages done", if self.total_n > 0 { format!("{} / {}", self.done_k, self.total_n) } else { dash() }),
            tile("Elapsed", if active { fmt_time(elapsed) } else { dash() }),
            tile(
                "Time left",
                if has_rate { fmt_time(Duration::from_secs_f64(per_page * (self.total_n - self.done_k) as f64)) } else { dash() }
            ),
            tile("Speed", if has_rate { format!("{per_page:.1} s/page") } else { dash() }),
        ]
        .spacing(12);
        let pct = if active { format!("{}%", (frac * 100.0) as u32) } else { String::new() };
        let status = container(
            column![
                row![t(stage).font(BOLD).size(19), horizontal_space(), t(pct).font(BOLD).size(24).style(style::tone_text(if tone == Tone::Primary { Tone::Text } else { tone }))]
                    .align_y(Alignment::Center),
                steps,
                progress_bar(0.0..=1.0, frac).height(8).style(style::bar(tone)),
            ]
            .push_maybe(active.then_some(tiles)) // the numbers mean nothing before a run starts
            .spacing(16),
        )
        .padding(20)
        .width(Length::Fill)
        .style(style::card);

        let tabs = row![
            container(segmented(&[
                ("Preview", Msg::Tab(Tab::Preview), self.tab == Tab::Preview),
                ("Log", Msg::Tab(Tab::Log), self.tab == Tab::Log)
            ]))
            .width(240), // the Photos view opens from its step card in the header
            horizontal_space(),
        ];
        let content: Element<Msg> = match self.tab {
            Tab::Log => text_editor(&self.log).on_action(Msg::LogEdit).font(MONO).size(12).height(Length::Fill).padding(12).into(),
            Tab::Preview => self.preview_tab(),
            Tab::Photos => self.photos_tab(),
        };
        let panel = container(column![tabs, content].spacing(12))
            .padding(16)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(style::card);
        let banner = (self.state == State::Review).then(|| {
            container(
                row![
                    column![
                        t("Photos found. Check them before the book is made").font(BOLD).size(15),
                        hint("Wrong box? Click it, then Delete. Missed photo? Drag a box around it. Then press Next."),
                    ]
                    .spacing(4)
                    .width(Length::Fill),
                    small_button("Check photos", Some(Msg::Tab(Tab::Photos))),
                    button(t("Next: build EPUB").font(BOLD).size(14))
                        .on_press(Msg::Start)
                        .padding([12, 20])
                        .style(style::btn(Btn::Primary)),
                ]
                .spacing(12)
                .align_y(Alignment::Center),
            )
            .padding(16)
            .width(Length::Fill)
            .style(style::notice)
        });
        column![status].push_maybe(banner).push(panel).spacing(16).padding(20).width(Length::Fill).into()
    }

    fn home(&self) -> Element<'_, Msg> {
        let hero = container(
            column![
                t("বাংলা বই, স্ক্যান থেকে ই-বুক").font(BOLD).size(28),
                t("Choose a scanned Bangla PDF. The app reads every page on this PC, stops so you can check the photos it found, then builds the EPUB with corrected text, photos in place, chapters and linked footnotes.")
                    .size(15)
                    .style(style::muted),
                row![
                    button(t("Choose a PDF").font(BOLD).size(15)).on_press(Msg::BrowsePdf).padding([12, 24]).style(style::btn(Btn::Primary)),
                    hint("or press Ctrl+O"),
                ]
                .spacing(16)
                .align_y(Alignment::Center),
                row![
                    hint("Pages: read on this PC"),
                    hint("·"),
                    hint("Photos: you check them"),
                    hint("·"),
                    hint("EPUB: built when you press Next"),
                ]
                .spacing(8),
            ]
            .spacing(16)
            .max_width(720),
        )
        .padding(32)
        .width(Length::Fill)
        .style(style::card);

        const COLS: usize = 4;
        let shelf: Element<Msg> = if self.home_books.is_empty() {
            container(hint("Books you convert appear here, so you can reopen them in one click."))
                .padding(24)
                .width(Length::Fill)
                .style(style::tile)
                .into()
        } else {
            let card = |b: &home::Book| -> Element<Msg> {
                let cover: Element<Msg> = match &b.cover {
                    Some(h) => image(h.clone()).content_fit(ContentFit::Contain).width(Length::Fill).height(200).into(),
                    None => container(hint("No cover yet")).center_x(Length::Fill).center_y(200).style(style::tile).into(),
                };
                let name = Path::new(&b.path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                button(
                    column![
                        cover,
                        t(&b.title).font(BOLD).size(14).wrapping(iced::widget::text::Wrapping::WordOrGlyph),
                        t(name).size(12).style(style::muted).wrapping(iced::widget::text::Wrapping::Glyph),
                        t(&b.status).size(12).style(style::tone_text(if b.status.starts_with("EPUB") { Tone::Success } else { Tone::Muted })),
                    ]
                    .spacing(4),
                )
                .on_press(Msg::Recent(Recent { name: b.title.clone(), path: b.path.clone() }))
                .padding(12)
                .width(Length::Fill)
                .style(style::btn(Btn::Secondary))
                .into()
            };
            column(self.home_books.chunks(COLS).map(|chunk| {
                let mut r = row(chunk.iter().map(card)).spacing(16);
                for _ in chunk.len()..COLS {
                    r = r.push(horizontal_space());
                }
                r.into()
            }))
            .spacing(16)
            .into()
        };
        let body = column![hero, t("Recent books").font(BOLD).size(16), shelf].spacing(16).padding(20);
        scrollable(body).style(style::thin_scrollbar).height(Length::Fill).width(Length::Fill).into()
    }

    fn photos_tab(&self) -> Element<'_, Msg> {
        if self.photos.is_empty() {
            let msg = match (&self.book, self.scanning) {
                (None, _) => "Choose a scanned PDF to begin.",
                (_, true) => "Looking for photos…",
                _ => "No photos found yet. They appear here as pages are read.",
            };
            return container(t(msg).style(style::muted)).center(Length::Fill).into();
        }
        const COLS: usize = 5; // fixed grid: iced 0.13's wrapping row stretches tiles to the panel height
        let tile = |p: &Photo| -> Element<Msg> {
            let thumb = image(p.thumb.clone()).content_fit(ContentFit::Contain).width(Length::Fill).height(140);
            button(column![thumb, t(format!("Page {}", p.page + 1)).size(12).style(style::muted)].spacing(8).align_x(Alignment::Center))
                .on_press(Msg::GoPage(p.page))
                .padding(8)
                .width(Length::Fill)
                .style(style::btn(Btn::Secondary))
                .into()
        };
        let grid = column(self.photos.chunks(COLS).map(|chunk| {
            let mut r = row(chunk.iter().map(tile)).spacing(12);
            for _ in chunk.len()..COLS {
                r = r.push(horizontal_space()); // keeps the last row's tiles the same size
            }
            r.into()
        }))
        .spacing(12)
        .padding(iced::Padding { right: 12.0, ..Default::default() }); // room for the scrollbar
        column![
            t(format!("{} photos found", self.photos.len())).font(BOLD).size(14),
            scrollable(grid).style(style::thin_scrollbar).height(Length::Fill),
            hint("Click a photo to see it on its page."),
        ]
        .spacing(12)
        .into()
    }

    fn preview_tab(&self) -> Element<'_, Msg> {
        let editable = self.editable();
        let picture: Element<Msg> = match &self.preview {
            Some(h) => stack![
                image(h.clone()).content_fit(ContentFit::Contain).width(Length::Fill).height(Length::Fill),
                canvas(editor::Editor {
                size: self.page_size,
                boxes: if self.page_idx > 0 { &self.boxes } else { &[] },
                selected: self.selected,
                editable,
                scale: self.scale,
                on_edit: Msg::Edit,
                })
                .width(Length::Fill)
                .height(Length::Fill)
            ]
            .into(),
            None => container(t(if self.loading { "Opening…" } else { "No page to show yet." }).style(style::muted))
                .center(Length::Fill)
                .into(),
        };
        let body = row![
            container(picture).padding(12).width(Length::FillPortion(3)).height(Length::Fill).style(style::tile), // page on a canvas, not lost in the white card
            container(text_editor(&self.page_text).on_action(Msg::PageText).size(15).height(Length::Fill).padding(12))
                .width(Length::FillPortion(2))
                .height(Length::Fill),
        ]
        .spacing(16)
        .height(Length::Fill);
        let max = self.pages.len().saturating_sub(1).max(1) as f32;
        let nav = row![
            small_button("‹  Prev", Some(Msg::Step(-1))),
            slider(0.0..=max, self.page_idx as f32, Msg::Seek).step(1.0_f32),
            small_button("Next  ›", Some(Msg::Step(1))),
            toggler(self.follow).label("Follow live").on_toggle(Msg::Follow).text_size(13).size(18),
        ]
        .spacing(12)
        .align_y(Alignment::Center);
        let tools = row![
            small_button("Delete photo", (editable && self.selected.is_some()).then_some(Msg::DeleteBox)),
            small_button("Open full size", self.pages.get(self.page_idx).map(|_| Msg::OpenPage)),
        ]
        .spacing(8);
        let help = if editable {
            "Red boxes are the photos. Wrong box? Click it, then Delete. Missed photo? Drag a box around it. Changes save at once."
        } else {
            "Red boxes are the photos found on a page; its text is on the right. You can fix boxes when the run stops for the photo check."
        };
        let help = container(hint(help)).width(Length::Fill);
        column![t(&self.page_info).font(BOLD).size(14), body, nav, row![tools, help].spacing(16).align_y(Alignment::Center)]
        .spacing(12)
        .into()
    }
}

// ── small view helpers ───────────────────────────────────────────────────────
fn card<'a>(title: &'a str, extra: Option<Element<'a, Msg>>, body: Element<'a, Msg>) -> Element<'a, Msg> {
    let mut head = row![t(title).font(BOLD).size(15), horizontal_space()]
    .spacing(8)
    .align_y(Alignment::Center);
    if let Some(e) = extra {
        head = head.push(e);
    }
    container(column![head, body].spacing(12)).padding(16).width(Length::Fill).style(style::card).into()
}

/// Read-only file field: the file name, clipped to one line (long paths never spill over the button).
fn file_box<'a>(path: &str, empty: &'a str) -> Element<'a, Msg> {
    let name = Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned());
    let label = match name {
        Some(n) => t(n).size(13),
        None => t(empty).size(13).style(style::muted),
    };
    container(label.wrapping(iced::widget::text::Wrapping::None)).clip(true).padding(8).width(Length::Fill).style(style::field).into()
}

fn field<'a>(label: &'a str, input: impl Into<Element<'a, Msg>>) -> Element<'a, Msg> {
    column![t(label).size(12).style(style::muted), input.into()].spacing(4).into()
}

fn hint<'a>(s: &'a str) -> Element<'a, Msg> {
    t(s).size(12).style(style::muted).into()
}

fn tile<'a>(caption: &'a str, value: String) -> Element<'a, Msg> {
    container(column![t(caption).size(12).style(style::muted), t(value).font(BOLD).size(17)].spacing(4))
        .padding([8, 12])
        .width(Length::Fill)
        .style(style::tile)
        .into()
}

fn labeled_slider<'a>(label: &'a str, value: String, s: Element<'a, Msg>) -> Element<'a, Msg> {
    row![t(label).size(13).width(100), s, t(value).size(13).width(48).style(style::muted)]
        .spacing(12)
        .align_y(Alignment::Center)
        .into()
}

fn small_button<'a>(label: &'a str, msg: Option<Msg>) -> Element<'a, Msg> {
    button(t(label).size(13)).on_press_maybe(msg).padding([8, 12]).style(style::btn(Btn::Secondary)).into()
}

fn wide_button<'a>(label: &'a str, kind: Btn, msg: Option<Msg>) -> Element<'a, Msg> {
    button(t(label).size(13).font(BOLD).width(Length::Fill).center())
        .on_press_maybe(msg)
        .padding(8)
        .width(Length::Fill)
        .style(style::btn(kind))
        .into()
}

fn segmented<'a>(items: &[(&'a str, Msg, bool)]) -> Element<'a, Msg> {
    let buttons = items.iter().map(|(label, msg, on)| {
        button(t(*label).size(13).font(if *on { BOLD } else { BN }).width(Length::Fill).center())
            .on_press(msg.clone())
            .padding([8, 12])
            .width(Length::Fill)
            .style(style::btn(Btn::Segment(*on)))
            .into()
    });
    container(row(buttons).spacing(4)).padding(3).width(Length::Fill).style(style::track).into()
}

fn shortcut(key: keyboard::Key, m: keyboard::Modifiers) -> Option<Msg> {
    use keyboard::key::{Key, Named};
    match key.as_ref() {
        Key::Character("o") if m.command() => Some(Msg::BrowsePdf),
        Key::Character("p") if m.command() => Some(Msg::Pause),
        Key::Named(Named::Enter) if m.command() => Some(Msg::Start),
        Key::Named(Named::ArrowLeft) => Some(Msg::Step(-1)), // only fires when no text field has focus
        Key::Named(Named::ArrowRight) => Some(Msg::Step(1)),
        Key::Named(Named::Delete) => Some(Msg::DeleteBox),
        _ => None,
    }
}

fn warn(title: &str, msg: &str) {
    rfd::MessageDialog::new().set_level(rfd::MessageLevel::Warning).set_title(title).set_description(msg).show();
}

fn error(title: &str, msg: &str) {
    rfd::MessageDialog::new().set_level(rfd::MessageLevel::Error).set_title(title).set_description(msg).show();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_box_matches_python_rules() {
        assert_eq!(norm_box(&json!([[10, 20, 300, 400]])), Some([10.0, 20.0, 300.0, 400.0]));
        assert_eq!(norm_box(&json!(["5", 0, 2000, 50])), Some([5.0, 0.0, 1000.0, 50.0]));
        assert_eq!(norm_box(&json!([300, 20, 10, 400])), None); // ymax < ymin
        assert_eq!(norm_box(&json!([1, 2, 3])), None);
        assert_eq!(norm_box(&json!("x")), None);
    }

    #[test]
    fn page_text_cleans_markdown_and_photo_tags() {
        let m = json!({"content_markdown": "## শিরোনাম\n**বাংলা** &amp; text\n\n[PHOTO_0]\n[PHOTO_x"});
        assert_eq!(page_text(&m), "শিরোনাম\nবাংলা & text\n\n[ photo 1 ]\n[PHOTO_x");
        assert_eq!(page_text(&json!({})), "(no text on this page)");
    }

    #[test]
    fn stage_lines_are_detected() {
        assert_eq!(stage_of("\n[STAGE 2] Local layout model"), Some('2'));
        assert_eq!(stage_of("[STAGE x]"), None);
        assert_eq!(stage_of("no stage"), None);
    }

    #[test]
    fn crop_photo_cuts_the_box_and_stays_small() {
        let img = ::image::DynamicImage::new_rgba8(1000, 2000);
        let c = crop_photo(&img, [100.0, 200.0, 150.0, 400.0]); // 200x100 px region
        assert_eq!((c.width(), c.height()), (200, 100));
        let big = crop_photo(&img, [0.0, 0.0, 1000.0, 1000.0]); // whole page, shrunk to fit 240
        assert!(big.width() <= 240 && big.height() <= 240);
        let edge = crop_photo(&img, [990.0, 990.0, 1000.0, 1000.0]); // last pixels: no panic
        assert!(edge.width() >= 1 && edge.height() >= 1);
    }

}
