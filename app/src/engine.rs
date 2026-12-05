//! The Python engine (engine_sidecar.py) as a child process: JSON lines on stdout, log on stderr.
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;

use iced::widget::image;
use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
pub enum Ev {
    Log(String),
    Progress(usize, usize),
    Done(String),
    Stopped,
    /// Every page is read: the run paused so the photo boxes can be checked before the EPUB is built.
    Review,
    Error(String),
    /// The engine process closed its output.
    Exited,
}

#[derive(Debug, Clone)]
pub struct BookInfo {
    pub pages: usize,
    /// (page images, offline cache, Gemini cache)
    pub dirs: [PathBuf; 3],
    pub resumable: bool,
    pub cover: image::Handle,
}

/// Folder holding engine_sidecar.py: $BANGLA_ENGINE_DIR, else the nearest parent of the exe, else the cwd.
pub fn engine_dir() -> PathBuf {
    if let Ok(d) = std::env::var("BANGLA_ENGINE_DIR") {
        return d.into();
    }
    let exe = std::env::current_exe().unwrap_or_default();
    exe.ancestors()
        .find(|a| a.join("engine_sidecar.py").exists())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
}

fn python() -> String {
    std::env::var("BANGLA_PYTHON").unwrap_or_else(|_| "python".into())
}

pub fn hidden(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console flashing up
    }
    cmd
}

fn sidecar(args: &[&str]) -> Command {
    let dir = engine_dir();
    let mut c = Command::new(python());
    c.arg("-u").arg(dir.join("engine_sidecar.py")).args(args).current_dir(&dir).env("PYTHONIOENCODING", "utf-8");
    hidden(&mut c);
    c
}

/// Same lookup as bangla_pdf_to_epub.get_api_key: env var, then .env next to the engine.
pub fn api_key() -> String {
    if let Ok(k) = std::env::var("GEMINI_API_KEY") {
        return k;
    }
    std::fs::read_to_string(engine_dir().join(".env"))
        .unwrap_or_default()
        .lines()
        .find_map(|l| l.strip_prefix("GEMINI_API_KEY=").map(|k| k.trim().to_string()))
        .unwrap_or_default()
}

pub fn parse(line: &str) -> Ev {
    let Ok(v) = serde_json::from_str::<Value>(line) else { return Ev::Log(line.to_string()) };
    let n = |k: &str| v[k].as_u64().unwrap_or(0) as usize;
    let s = |k: &str| v[k].as_str().unwrap_or("").to_string();
    match v["ev"].as_str() {
        Some("progress") => Ev::Progress(n("k"), n("n")),
        Some("done") => Ev::Done(s("epub")),
        Some("stopped") => Ev::Stopped,
        Some("review") => Ev::Review,
        Some("error") => Ev::Error(s("msg")),
        _ => Ev::Log(line.to_string()),
    }
}

/// Calls `f` per line; invalid UTF-8 never stops the reader (a full pipe would freeze the engine).
fn each_line(r: impl Read, mut f: impl FnMut(String)) {
    let mut r = BufReader::new(r);
    let mut buf = Vec::new();
    while r.read_until(b'\n', &mut buf).map_or(false, |n| n > 0) {
        f(String::from_utf8_lossy(&buf).trim_end_matches(['\r', '\n']).to_string());
        buf.clear();
    }
}

fn info_blocking(pdf: &str) -> Result<BookInfo, String> {
    let cover = std::env::temp_dir().join("bangla_epub_cover.png");
    let out = sidecar(&["info", pdf, &cover.to_string_lossy()])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("Cannot start Python ({}): {e}", python()))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let v: Value = stdout.lines().rev().find_map(|l| serde_json::from_str(l).ok()).ok_or_else(|| {
        let err = String::from_utf8_lossy(&out.stderr);
        format!("The engine gave no answer.\n{}", err.lines().rev().take(6).collect::<Vec<_>>().join("\n"))
    })?;
    if v["ev"] == "error" {
        return Err(v["msg"].as_str().unwrap_or("unknown error").to_string());
    }
    let dir = |i: usize| PathBuf::from(v["dirs"][i].as_str().unwrap_or_default());
    let img = ::image::open(&cover).map_err(|e| format!("Cannot read the cover preview: {e}"))?.to_rgba8();
    Ok(BookInfo {
        pages: v["pages"].as_u64().unwrap_or(0) as usize,
        dirs: [dir(0), dir(1), dir(2)],
        resumable: v["resumable"].as_bool().unwrap_or(false),
        cover: image::Handle::from_rgba(img.width(), img.height(), img.into_raw()),
    })
}

/// Page count, work folders and cover of a PDF, without blocking the UI.
pub async fn info(pdf: String) -> Result<BookInfo, String> {
    let (tx, rx) = iced::futures::channel::oneshot::channel();
    thread::spawn(move || tx.send(info_blocking(&pdf)));
    rx.await.unwrap_or_else(|_| Err("The engine crashed.".into()))
}

pub struct Job {
    child: Child,
    /// "run" | "pause" | "stop", read by the engine before each page.
    control: PathBuf,
    pub rx: Receiver<Ev>,
}

impl Job {
    pub fn start(job: &Value) -> Result<Job, String> {
        let control = std::env::temp_dir().join(format!("bangla_epub_control_{}.txt", std::process::id()));
        std::fs::write(&control, "run").map_err(|e| format!("Cannot write {}: {e}", control.display()))?;
        let mut job = job.clone();
        job["control"] = Value::from(control.to_string_lossy());
        let mut child = sidecar(&["run"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Cannot start Python ({}): {e}", python()))?;
        // one line, then closed: a stdin kept open for commands deadlocks the engine's subprocesses on Windows
        let mut stdin: ChildStdin = child.stdin.take().expect("piped");
        writeln!(stdin, "{job}").and_then(|_| stdin.flush()).map_err(|e| format!("Cannot talk to the engine: {e}"))?;
        drop(stdin);
        let (tx, rx) = mpsc::channel();
        let (out, err, tx_log) = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"), tx.clone());
        thread::spawn(move || {
            each_line(err, |l| {
                if !l.contains('\r') {
                    tx_log.send(Ev::Log(l)).ok(); // inner \r = tqdm redraw, skipped
                }
            })
        });
        thread::spawn(move || {
            each_line(out, |l| {
                tx.send(parse(&l)).ok();
            });
            tx.send(Ev::Exited).ok();
        });
        Ok(Job { child, control, rx })
    }

    /// "pause" | "resume" | "stop"; takes effect before the engine's next page.
    pub fn send(&mut self, cmd: &str) {
        let _ = std::fs::write(&self.control, if cmd == "resume" { "run" } else { cmd });
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        let _ = self.child.kill(); // finished pages are already on disk
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.control);
    }
}

pub fn open(path: &str) {
    let _ = hidden(&mut Command::new("explorer")).arg(path).spawn();
}

pub fn reveal(path: &str) {
    let mut c = Command::new("explorer");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.raw_arg(format!("/select,\"{path}\""));
    }
    let _ = c.spawn();
}

/// Does Windows have a working app for .epub files? A choice that points at an uninstalled app (often the
/// removed Edge reader) makes opening fail with "Something went wrong".
pub fn can_open_epub() -> bool {
    let exists = |key: &str| hidden(&mut Command::new("reg")).args(["query", key]).output().is_ok_and(|o| o.status.success());
    let choice = hidden(&mut Command::new("reg"))
        .args(["query", r"HKCU\Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts\.epub\UserChoice", "/v", "ProgId"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).split_whitespace().last().map(String::from))
        .filter(|id| id != "ProgId");
    match choice {
        Some(id) => exists(&format!(r"HKCR\{id}")),
        None => exists(r"HKCR\.epub"),
    }
}

/// Windows "apps use dark theme" setting.
pub fn system_dark() -> bool {
    let out = hidden(&mut Command::new("reg"))
        .args(["query", r"HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize", "/v", "AppsUseLightTheme"])
        .output();
    out.map(|o| String::from_utf8_lossy(&o.stdout).contains("0x0")).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_protocol_and_passes_other_lines_as_log() {
        assert_eq!(parse(r#"{"ev": "progress", "k": 3, "n": 10}"#), Ev::Progress(3, 10));
        assert_eq!(parse(r#"{"ev": "done", "epub": "C:\\b.epub"}"#), Ev::Done("C:\\b.epub".into()));
        assert_eq!(parse(r#"{"ev": "error", "msg": "boom"}"#), Ev::Error("boom".into()));
        assert_eq!(parse(r#"{"ev": "stopped"}"#), Ev::Stopped);
        assert_eq!(parse(r#"{"ev": "review"}"#), Ev::Review);
        assert_eq!(parse("plain text"), Ev::Log("plain text".into()));
    }

    #[test]
    fn line_reader_survives_bad_utf8_and_crlf() {
        let mut got = vec![];
        each_line(&b"one\r\n\xff two\nthree"[..], |l| got.push(l));
        assert_eq!(got, ["one", "\u{fffd} two", "three"]);
    }
}
