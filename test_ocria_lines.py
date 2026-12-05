"""Self-check for the OCRia-nano -> EasyOCR line adapter.  Run:  python test_ocria_lines.py"""
from types import SimpleNamespace as NS
import numpy as np
from bangla_pdf_to_epub import _ocria_lines


def test_points_scaled_to_pixels_and_blank_lines_dropped():
    item = lambda t, x, y: NS(text=t, x=x, y=y, width=100, height=10, confidence=0.9)
    page = NS(width=400, text_items=[item("প্রথম", 50, 20), item("  ", 0, 0)])
    lp = NS(parse=lambda data: NS(pages=[page]))
    lines = _ocria_lines(lp, np.zeros((1600, 800), np.uint8))  # image is 2x the page width in points
    assert lines == [([[100, 40], [300, 40], [300, 60], [100, 60]], "প্রথম", 0.9)]


if __name__ == "__main__":
    test_points_scaled_to_pixels_and_blank_lines_dropped()
    print("ocria adapter self-check OK")
