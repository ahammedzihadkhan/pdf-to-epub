"""Self-check for EPUB footnote linking.  Run:  python test_footnotes.py"""
from bangla_pdf_to_epub import link_footnotes, _render_notes


def check():
    # offline page: the note is the last paragraph and starts with the mark used after a word
    body, notes = link_footnotes("ডারউইনের তত্ত্ব১ নিয়ে কথা।\n\nআরও লেখা।\n\n১ অরিজিন অব স্পিসিস, ১৮৫৯।", None, "p7")
    assert '<a class="noteref" epub:type="noteref" href="#fn-p7-1" id="ref-p7-1"><sup>১</sup></a>' in body, body
    assert "১৮৫৯" not in body and notes == [("fn-p7-1", "ref-p7-1", "১", "অরিজিন অব স্পিসিস, ১৮৫৯।")]
    html = _render_notes(notes)
    assert 'epub:type="footnote" id="fn-p7-1"' in html and 'href="#ref-p7-1"' in html

    # Gemini page: notes in the footnotes field, the mark in another digit system, and a * mark
    body, notes = link_footnotes("প্রথম কথা2 আর দ্বিতীয়*।", "২ প্রথম টীকা\n* দ্বিতীয় টীকা", "p8")
    assert body.count('class="noteref"') == 2 and "<sup>&#42;</sup>" in body, body
    assert [n[2] for n in notes] == ["২", "&#42;"]

    # no false notes: a year after a space or a numbered last paragraph without a matching mark stays text
    text = "১৯৭১ সালে যুদ্ধ হয়।\n\n২ নম্বর অধ্যায় শেষ।"
    body, notes = link_footnotes(text, None, "p9")
    assert body == text and notes == []

    # a footnote field without marks is kept as one plain note
    body, notes = link_footnotes("লেখা।", "শুধু একটি টীকা", "p10")
    assert notes == [("fn-p10-1", None, "", "শুধু একটি টীকা")]
    print("footnote self-check OK")


if __name__ == "__main__":
    check()
