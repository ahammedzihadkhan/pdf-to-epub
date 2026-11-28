"""JSON-lines bridge between the Rust desktop app (app/) and the Python pipeline.

  python engine_sidecar.py info <pdf> <cover.png>   one line: {"ev":"info","pages":n,"dirs":[pages,local,gemini],"resumable":b}
  python engine_sidecar.py run                      stdin:  one job JSON line (bangla_pdf_to_epub.run kwargs + "pdf",
                                                            + "control": a file holding "run" | "pause" | "stop")
                                                    stdout: {"ev": "progress"|"done"|"stopped"|"error", ...}
                                                    stderr: the pipeline's own prints = the app's log ("[STAGE n]" lines)
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

OUT = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
os.dup2(2, 1)  # every print (python, torch, onnxruntime) lands on stderr, never in the protocol
sys.stdout = sys.stderr
sys.stdin.reconfigure(encoding="utf-8")
_lock = threading.Lock()


def emit(**ev):
    with _lock:
        OUT.write(json.dumps(ev, ensure_ascii=False) + "\n")


class Stop(Exception):
    pass


def checkpoint_for(control):
    """Pipeline hook run before each page: wait while paused, end the run on stop.
    A control file, not stdin: a pending stdin read deadlocks subprocess launches on Windows."""
    def checkpoint():
        while True:
            try:
                cmd = control.read_text(encoding="utf-8").strip()
            except OSError:
                cmd = "run"
            if cmd == "stop":
                raise Stop
            if cmd != "pause":
                return
            time.sleep(0.3)
    return checkpoint


def info(pdf, cover):
    import fitz
    import bangla_pdf_to_epub as pipeline
    base = str(pipeline.BASE_DIR / pipeline.book_prefix(pdf))
    dirs = [base + s for s in ("_pages", "_local_ocr_cache", "_ocr_cache")]
    doc = fitz.open(pdf)
    doc[0].get_pixmap(dpi=72).save(cover)
    resumable = any(next(Path(d).glob("page_*.json"), None) for d in dirs[1:] if Path(d).exists())
    emit(ev="info", pages=len(doc), dirs=dirs, resumable=resumable)


def run():
    job = json.loads(sys.stdin.readline())
    checkpoint = checkpoint_for(Path(job.pop("control")))
    import bangla_pdf_to_epub as pipeline
    try:
        out = pipeline.run(job.pop("pdf"), progress_callback=lambda k, n: emit(ev="progress", k=k, n=n),
                           checkpoint=checkpoint, **job)
        emit(ev="review") if out is None else emit(ev="done", epub=str(out))  # None: stopped for the photo review
    except Stop:
        emit(ev="stopped")


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["info"] and len(sys.argv) == 4:
            info(sys.argv[2], sys.argv[3])
        elif sys.argv[1:] == ["run"]:
            run()
        else:
            sys.exit(__doc__)
    except Exception as e:
        emit(ev="error", msg=f"{type(e).__name__}: {e}")
