"""Self-check for layout_model.py.  Run:  python -m pytest bangla_ai_ocr/test_layout_model.py  (or python -m bangla_ai_ocr.test_layout_model)"""
import numpy as np
import cv2

from bangla_ai_ocr.layout_model import (
    GRID_W, GRID_H, page_features, norm_box, cell_labels, boxes_from_prob, page_f1, page_format, refine_boxes,
    tidy_boxes,
)


def test_tidy_reaches_photo_edges_and_joins_panels():
    gray = np.full((1000, 1000), 250, np.uint8)
    rng = np.random.default_rng(0)
    gray[200:500, 100:480] = rng.integers(40, 200, (300, 380))   # left panel
    gray[200:500, 520:900] = rng.integers(40, 200, (300, 380))   # right panel, 40px gap: one figure
    out, idx = tidy_boxes(gray, [[250, 150, 450, 430], [250, 570, 450, 850]])  # grid boxes stop short
    assert len(out) == 1 and idx == [0, 0]
    assert np.allclose(out[0], [200, 100, 500, 900], atol=2)
    # photos far apart (each with room for its own caption) stay separate
    gray2 = np.full((1000, 1000), 250, np.uint8)
    gray2[200:500, 50:350] = rng.integers(40, 200, (300, 300))
    gray2[200:500, 650:950] = rng.integers(40, 200, (300, 300))
    out2, idx2 = tidy_boxes(gray2, [[220, 70, 480, 330], [220, 670, 480, 930]])
    assert len(out2) == 2 and idx2 == [0, 1]
    assert tidy_boxes(gray2, []) == ([], [])


def test_norm_box_handles_gemini_quirks():
    assert norm_box([[100, 200, 300, 400]]) == [100, 200, 300, 400]
    assert norm_box([0, 0, 1200, 500]) == [0, 0, 1000, 500]
    assert norm_box([300, 0, 100, 500]) is None
    assert norm_box("x") is None and norm_box(None) is None


def test_labels_round_trip_to_boxes():
    box = [250, 250, 750, 750]
    prob = cell_labels([box]).astype(float)
    pred = boxes_from_prob(prob, 0.5, 4, 1)
    assert len(pred) == 1 and page_f1(pred, [box]) == 1.0


def test_page_f1_and_format():
    assert page_f1([], []) == 1.0
    assert page_f1([[0, 0, 100, 100]], []) == 0.0
    assert page_format([], 0.0) == "blank"
    assert page_format([], 0.05) == "text"
    assert page_format([[0, 0, 900, 900]], 0.05) == "photo"
    assert page_format([[0, 0, 300, 300]], 0.05) == "text+photo"


def test_features_shape():
    img = np.full((1300, 836, 3), 255, np.uint8)
    cv2.rectangle(img, (100, 100), (700, 500), (90, 90, 90), -1)
    X = page_features(img)
    assert X.shape[0] == GRID_W * GRID_H and np.isfinite(X).all()


def test_gutter_split_separates_touching_photos():
    gray = np.full((1000, 1000), 250, np.uint8)
    rng = np.random.default_rng(0)
    gray[100:400, 100:900] = rng.integers(40, 200, (300, 800))   # photo A
    gray[430:800, 100:900] = rng.integers(40, 200, (370, 800))   # photo B, 30px white gutter
    merged = [[100, 100, 800, 900]]
    prob = cell_labels(merged).astype(float)
    out = refine_boxes(gray, prob, merged, 0.5)
    assert page_f1(out, [[100, 100, 400, 900], [430, 100, 800, 900]]) == 1.0
    # a box fully inside a bigger one is dropped
    assert len(refine_boxes(gray, prob, [[100, 100, 400, 900], [150, 150, 300, 500]], 0.5)) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("layout_model self-check OK")
