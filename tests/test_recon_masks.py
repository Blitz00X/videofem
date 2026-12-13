"""Tests for the videoFEM masking stage (`recon/masks.py`, PLAN.md §5/A2).

The fast suite never downloads a model and never needs a GPU: the two neural
predictors are replaced by stubs and everything else (mask composition, PNG
writing, work-folder driver, CLI) is exercised on synthetic arrays.

Real-model tests are marked ``slow`` and only run when ``RECON_TEST_MODELS=1``::

    .venv/bin/python -m pytest tests/test_recon_masks.py -q
    RECON_TEST_MODELS=1 .venv/bin/python -m pytest tests/test_recon_masks.py -q -m slow
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recon.masks import (  # noqa: E402
    ADE20K_BUILDING_CLASSES,
    ADE20K_KILL_CLASSES,
    ADE20K_REFLECTIVE_CLASSES,
    COCO_DYNAMIC_CLASSES,
    DEFAULT_SEGFORMER_MODEL,
    DEFAULT_YOLO_MODEL,
    FrameMasks,
    MaskConfig,
    MaskError,
    ModelUnavailableError,
    UnknownClassError,
    build_parser,
    compose_masks,
    config_from_args,
    dilate_binary,
    frame_image_names,
    main,
    mask_filename,
    normalize_class_name,
    process_work,
    read_mask,
    resize_labels,
    resolve_class_ids,
    resolve_models_dir,
    write_mask,
    write_overlay,
)

# Captured from the ``id2label`` mapping of
# ``nvidia/segformer-b0-finetuned-ade-512-512`` (150 ADE20K classes). Kept here as
# data so a typo in the module's class lists fails a fast test instead of silently
# disabling part of the mask (the resolvers use ``allow_missing=True``).
ADE20K_150 = (
    "wall", "building", "sky", "floor", "tree", "ceiling", "road", "bed ", "windowpane",
    "grass", "cabinet", "sidewalk", "person", "earth", "door", "table", "mountain", "plant",
    "curtain", "chair", "car", "water", "painting", "sofa", "shelf", "house", "sea", "mirror",
    "rug", "field", "armchair", "seat", "fence", "desk", "rock", "wardrobe", "lamp", "bathtub",
    "railing", "cushion", "base", "box", "column", "signboard", "chest of drawers", "counter",
    "sand", "sink", "skyscraper", "fireplace", "refrigerator", "grandstand", "path", "stairs",
    "runway", "case", "pool table", "pillow", "screen door", "stairway", "river", "bridge",
    "bookcase", "blind", "coffee table", "toilet", "flower", "book", "hill", "bench",
    "countertop", "stove", "palm", "kitchen island", "computer", "swivel chair", "boat", "bar",
    "arcade machine", "hovel", "bus", "towel", "light", "truck", "tower", "chandelier",
    "awning", "streetlight", "booth", "television receiver", "airplane", "dirt track", "apparel",
    "pole", "land", "bannister", "escalator", "ottoman", "bottle", "buffet", "poster", "stage",
    "van", "ship", "fountain", "conveyer belt", "canopy", "washer", "plaything", "swimming pool",
    "stool", "barrel", "basket", "waterfall", "tent", "bag", "minibike", "cradle", "oven",
    "ball", "food", "step", "tank", "trade name", "microwave", "pot", "animal", "bicycle",
    "lake", "dishwasher", "screen", "blanket", "sculpture", "hood", "sconce", "vase",
    "traffic light", "tray", "ashcan", "fan", "pier", "crt screen", "plate", "monitor",
    "bulletin board", "shower", "radiator", "glass", "clock", "flag",
)

# COCO-80 class names shipped with every ``*-seg`` ultralytics checkpoint.
COCO_80 = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

RUN_MODEL_TESTS = os.environ.get("RECON_TEST_MODELS", "").strip().lower() in {"1", "true", "yes"}
needs_models = pytest.mark.skipif(
    not RUN_MODEL_TESTS,
    reason="downloads/loads a segmentation model; set RECON_TEST_MODELS=1 to enable",
)

ADE_ID2LABEL = {i: name for i, name in enumerate(ADE20K_150)}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _write_frame(path: Path, height: int = 24, width: int = 32, color: tuple[int, int, int] = (10, 20, 30)) -> None:
    """Write a small valid JPEG/PNG frame filled with one colour."""
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = color
    assert cv2.imwrite(str(path), image)


def _stub_seg(labels: np.ndarray):
    """Semantic stub: ignores the image, always returns ``labels``."""

    def _predict(_image_rgb: np.ndarray) -> np.ndarray:
        return labels

    return _predict


def _stub_inst(instances: list[tuple[str, np.ndarray]]):
    """Instance stub: ignores the image, always returns ``instances``."""

    def _predict(_image_bgr: np.ndarray):
        return instances

    return _predict


def _make_work(root: Path, count: int = 3, height: int = 24, width: int = 32) -> Path:
    work = root / "work"
    for index in range(1, count + 1):
        _write_frame(work / "frames" / f"{index:06d}.jpg", height, width)
    return work


# --------------------------------------------------------------------------- #
# class-name bookkeeping
# --------------------------------------------------------------------------- #
def test_normalize_class_name_strips_and_folds():
    assert normalize_class_name("bed ") == "bed"
    assert normalize_class_name("  Sky ") == "sky"
    assert normalize_class_name("swimming_pool") == "swimming pool"
    assert normalize_class_name("Swimming  Pool") == "swimming pool"


def test_default_kill_classes_all_exist_in_ade20k():
    available = {normalize_class_name(name) for name in ADE20K_150}
    missing = [name for name in ADE20K_KILL_CLASSES if name not in available]
    assert missing == [], f"kill classes not in ADE20K-150: {missing}"


def test_default_building_and_reflective_classes_exist_in_ade20k():
    available = {normalize_class_name(name) for name in ADE20K_150}
    for group in (ADE20K_BUILDING_CLASSES, ADE20K_REFLECTIVE_CLASSES):
        missing = [name for name in group if name not in available]
        assert missing == [], f"classes not in ADE20K-150: {missing}"


def test_grass_is_not_masked_by_default():
    # PLAN.md §2/§5-A2: "çim sabittir" - ground vegetation must stay usable.
    assert "grass" not in ADE20K_KILL_CLASSES
    assert "earth" not in ADE20K_KILL_CLASSES
    assert "sidewalk" not in ADE20K_KILL_CLASSES


def test_dynamic_coco_classes_exist_in_coco80():
    available = {normalize_class_name(name) for name in COCO_80}
    missing = [name for name in COCO_DYNAMIC_CLASSES if name not in available]
    assert missing == [], f"dynamic classes not in COCO-80: {missing}"


def test_resolve_class_ids_uses_normalized_labels():
    resolved = resolve_class_ids(ADE_ID2LABEL, ["sky", "bed", "wall"])
    assert resolved == {"sky": 2, "bed": 7, "wall": 0}


def test_resolve_class_ids_unknown_raises_with_readable_message():
    with pytest.raises(UnknownClassError) as excinfo:
        resolve_class_ids(ADE_ID2LABEL, ["sky", "gokyuzu"])
    message = str(excinfo.value)
    assert "gokyuzu" in message
    assert "sky" in message  # lists what is available
    assert not message.startswith("'")


def test_resolve_class_ids_allow_missing_skips_unknown():
    resolved = resolve_class_ids(ADE_ID2LABEL, ["sky", "gokyuzu"], allow_missing=True)
    assert resolved == {"sky": 2}


def test_resolve_class_ids_empty_mapping_raises_model_error():
    with pytest.raises(ModelUnavailableError):
        from recon.masks import id2label_from_model

        id2label_from_model(object())


# --------------------------------------------------------------------------- #
# naming / discovery
# --------------------------------------------------------------------------- #
def test_mask_filename_follows_colmap_convention():
    assert mask_filename("000001.jpg") == "000001.jpg.png"
    assert mask_filename("frame_07.png") == "frame_07.png.png"
    with pytest.raises(MaskError):
        mask_filename("   ")


def test_frame_image_names_sorted_and_filtered(tmp_path: Path):
    for name in ("000002.jpg", "000001.jpg", "000003.JPG", "notes.txt", "frames.json"):
        (tmp_path / name).write_bytes(b"x")
    assert frame_image_names(tmp_path) == ["000001.jpg", "000002.jpg", "000003.JPG"]


def test_frame_image_names_missing_dir_returns_empty(tmp_path: Path):
    assert frame_image_names(tmp_path / "nope") == []


# --------------------------------------------------------------------------- #
# raster helpers
# --------------------------------------------------------------------------- #
def test_resize_labels_uses_nearest_neighbour():
    labels = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    out = resize_labels(labels, (4, 4))
    assert out.shape == (4, 4)
    # OpenCV nearest upsampling is a block mapping: each source pixel fills a 2x2 block.
    assert np.all(out[0:2, 0:2] == 1)
    assert np.all(out[0:2, 2:4] == 2)
    assert np.all(out[2:4, 0:2] == 3)
    assert np.all(out[2:4, 2:4] == 4)


def test_resize_labels_rejects_non_2d():
    with pytest.raises(MaskError):
        resize_labels(np.zeros((3, 4, 5), dtype=np.uint8), (5, 5))


def test_dilate_binary_zero_is_noop():
    mask = np.zeros((7, 7), dtype=bool)
    mask[3, 3] = True
    out = dilate_binary(mask, 0)
    assert np.array_equal(out, mask)
    assert out is not mask  # always a copy


def test_dilate_binary_grows_a_single_pixel():
    mask = np.zeros((9, 9), dtype=bool)
    mask[4, 4] = True
    out = dilate_binary(mask, 1)
    assert out[4, 4]
    assert out[3, 4] and out[5, 4] and out[4, 3] and out[4, 5]
    assert np.count_nonzero(out) == 5  # elliptic 3x3 kernel = plus shape
    assert not out[0, 0]


def test_dilate_binary_saturates_at_image_border():
    mask = np.zeros((5, 5), dtype=bool)
    mask[0, 0] = True
    out = dilate_binary(mask, 3)
    assert out.dtype == bool
    assert out.shape == (5, 5)


# --------------------------------------------------------------------------- #
# compose_masks
# --------------------------------------------------------------------------- #
def _labels_with_sky(height: int = 8, width: int = 10, sky_rows: int = 2) -> np.ndarray:
    labels = np.zeros((height, width), dtype=np.uint8)  # 0 = wall (building)
    labels[:sky_rows, :] = 2  # sky
    return labels


def test_compose_masks_kills_sky_rows():
    labels = _labels_with_sky()
    result = compose_masks(
        (8, 10),
        labels,
        ade_kill={"sky": 2},
        ade_building={"wall": 0},
        dilate_px=0,
    )
    assert isinstance(result, FrameMasks)
    assert result.keep[:2].max() == 0
    assert result.keep[2:].min() == 255
    assert np.array_equal(np.unique(result.keep), np.array([0, 255], dtype=np.uint8))
    assert result.keep_pct == pytest.approx(75.0, abs=1e-6)
    assert result.building is not None and result.building[:2].max() == 0
    assert result.stats["killed_by_ade20k_pct"]["sky"] == pytest.approx(25.0, abs=1e-6)


def test_compose_masks_dilation_eats_the_class_boundary():
    labels = _labels_with_sky()
    result = compose_masks((8, 10), labels, ade_kill={"sky": 2}, dilate_px=1)
    assert result.keep[2].max() == 0  # first kept row is eroded
    assert result.keep[3].min() == 255


def test_compose_masks_dynamic_instance_outranks_static_object():
    keep_person = np.zeros((8, 10), dtype=bool)
    keep_person[4:6, 2:5] = True
    keep_bench = np.zeros((8, 10), dtype=bool)
    keep_bench[6:8, 0:3] = True
    result = compose_masks(
        (8, 10),
        np.zeros((8, 10), dtype=np.uint8),
        [("person", keep_person), ("bench", keep_bench)],
        dilate_px=0,
    )
    assert result.keep[5, 3] == 0  # person killed
    assert result.keep[7, 1] == 255  # bench kept (it is static furniture)
    assert result.stats["instances"] == {"person": 1, "bench": 1}
    assert result.stats["dynamic_instances"] == 1


def test_compose_masks_upsamples_low_res_instance_masks():
    instance = np.zeros((2, 2), dtype=np.float32)
    instance[0, 0] = 1.0
    result = compose_masks((8, 10), None, [("car", instance)], dilate_px=0)
    assert result.keep[-1, -1] == 255
    assert result.keep[0, 0] == 0


def test_compose_masks_ignores_an_oversized_dynamic_instance():
    # A single spurious large detection must not erase the facade.
    big = np.zeros((10, 10), dtype=bool)
    big[:5] = True  # 50 % of the frame
    result = compose_masks((10, 10), None, [("train", big)], dilate_px=0, max_instance_pct=0.40)
    assert result.keep_pct == pytest.approx(100.0, abs=1e-6)
    assert result.stats["skipped_large_instances"] == [{"class": "train", "area_pct": 50.0}]
    assert result.stats["instances"] == {"train": 1}


def test_compose_masks_size_guard_can_be_disabled():
    big = np.zeros((10, 10), dtype=bool)
    big[:5] = True
    result = compose_masks((10, 10), None, [("train", big)], dilate_px=0, max_instance_pct=0.0)
    assert result.keep[:5].max() == 0
    assert result.stats["skipped_large_instances"] == []


def test_compose_masks_small_dynamic_instance_still_killed():
    small = np.zeros((10, 10), dtype=bool)
    small[0, 0] = True
    result = compose_masks((10, 10), None, [("person", small)], dilate_px=0, max_instance_pct=0.40)
    assert result.keep[0, 0] == 0
    assert result.stats["skipped_large_instances"] == []


def test_compose_masks_records_instance_confidence():
    person = np.zeros((4, 4), dtype=bool)
    person[0, 0] = True
    result = compose_masks((4, 4), None, [("person", person, 0.87)], dilate_px=0)
    assert result.stats["instance_conf"] == {"person": [0.87]}


def test_compose_masks_without_semantics_keeps_everything():
    result = compose_masks((16, 16), None, [], dilate_px=5)
    assert result.keep_pct == pytest.approx(100.0, abs=1e-6)
    assert result.building is None
    assert result.stats["building_pct"] is None


def test_compose_masks_building_mask_and_dilation():
    labels = np.zeros((10, 10), dtype=np.uint8)
    labels[4:6, 4:6] = 1  # building
    plain = compose_masks((10, 10), labels, ade_building={"building": 1})
    grown = compose_masks((10, 10), labels, ade_building={"building": 1}, building_dilate_px=1)
    assert plain.building_pct == pytest.approx(4.0, abs=1e-6)
    assert grown.building_pct > plain.building_pct
    assert grown.stats["building_px"] == 12  # 4x4 block minus the 4 corners (elliptic kernel)


def test_compose_masks_respects_write_building_flag():
    labels = _labels_with_sky()
    result = compose_masks((8, 10), labels, ade_building={"wall": 0}, write_building=False)
    assert result.building is None
    assert result.stats["building_pct"] is None


def test_compose_masks_all_killed_keeps_zero_and_reports_zero():
    labels = np.full((4, 4), 2, dtype=np.uint8)  # all sky
    result = compose_masks((4, 4), labels, ade_kill={"sky": 2}, dilate_px=0)
    assert result.keep_pct == 0.0
    assert np.count_nonzero(result.keep) == 0


def test_compose_masks_rejects_bad_frame_size():
    with pytest.raises(MaskError):
        compose_masks((0, 5), None, [])


# --------------------------------------------------------------------------- #
# PNG I/O
# --------------------------------------------------------------------------- #
def test_write_and_read_mask_roundtrip(tmp_path: Path):
    mask = np.zeros((12, 9), dtype=np.uint8)
    mask[:4] = 255
    target = write_mask(tmp_path / "masks" / "000001.jpg.png", mask)
    assert target.is_file()
    back = read_mask(target)
    assert back.shape == (12, 9)
    assert back.dtype == np.uint8
    assert np.array_equal(back, mask)


def test_write_mask_accepts_boolean_masks(tmp_path: Path):
    mask = np.zeros((6, 6), dtype=bool)
    mask[2:4, 2:4] = True
    target = write_mask(tmp_path / "m.png", mask)
    assert read_mask(target).sum() == 4 * 255


def test_write_mask_rejects_ambiguous_values(tmp_path: Path):
    with pytest.raises(MaskError):
        write_mask(tmp_path / "m.png", np.full((4, 4), 128, dtype=np.uint8))


def test_write_mask_rejects_colour_images(tmp_path: Path):
    with pytest.raises(MaskError):
        write_mask(tmp_path / "m.png", np.zeros((4, 4, 3), dtype=np.uint8))


def test_read_mask_missing_file_raises(tmp_path: Path):
    with pytest.raises(MaskError):
        read_mask(tmp_path / "nope.png")


def test_write_overlay_tints_killed_pixels(tmp_path: Path):
    import cv2

    image = np.full((8, 8, 3), 200, dtype=np.uint8)
    keep = np.full((8, 8), 255, dtype=np.uint8)
    keep[:4] = 0
    target = write_overlay(tmp_path / "ov" / "f.png", image, keep)
    overlay = cv2.imread(str(target))
    assert overlay is not None and overlay.shape == (8, 8, 3)
    # killed half: red tint (BGR blue and green drop, red stays high); kept half: untouched
    assert overlay[0, 0, 2] > overlay[0, 0, 1]
    assert overlay[0, 0, 1] < 120
    assert np.all(overlay[6, 6] == 200)


def test_write_overlay_draws_building_contour(tmp_path: Path):
    import cv2

    image = np.full((10, 10, 3), 60, dtype=np.uint8)
    keep = np.full((10, 10), 255, dtype=np.uint8)
    building = np.zeros((10, 10), dtype=np.uint8)
    building[2:8, 2:8] = 255
    target = write_overlay(tmp_path / "ov.png", image, keep, building)
    overlay = cv2.imread(str(target))
    assert overlay is not None
    # contour pixel on the building edge is green in BGR
    assert overlay[2, 2, 1] > 100


# --------------------------------------------------------------------------- #
# work-folder driver with stub predictors
# --------------------------------------------------------------------------- #
def test_process_work_writes_masks_and_report(tmp_path: Path):
    work = _make_work(tmp_path, count=3)

    report = process_work(
        work,
        MaskConfig(use_yolo=False, dilate_px=0, models_dir=tmp_path / "models"),
        seg_predictor=_stub_seg(_labels_with_sky()),
        ade_kill_ids={"sky": 2},
        ade_building_ids={"wall": 0},
        log=lambda _m: None,
    )

    assert report["requested"] == 3
    assert report["written_masks"] == 3
    assert report["failed"] == 0
    assert (work / "masks" / "000001.jpg.png").is_file()
    assert (work / "building_masks" / "000003.jpg.png").is_file()
    counts = sorted(p.name for p in (work / "masks").iterdir())
    assert counts == ["000001.jpg.png", "000002.jpg.png", "000003.jpg.png"]
    for name in counts:
        assert read_mask(work / "masks" / name).shape == (24, 32)
    stored = json.loads((work / "masks_report.json").read_text(encoding="utf-8"))
    assert stored["written_masks"] == 3
    assert stored["ade_kill_ids"] == {"sky": 2}
    assert stored["config"]["dilate_px"] == 0
    assert len(stored["per_frame"]) == 3
    assert stored["per_frame"][0]["mask"] == "000001.jpg.png"
    assert stored["totals"]["keep_pct_mean"] == pytest.approx(report["totals"]["keep_pct_mean"])
    assert report["totals"]["frames_with_building"] == 3


def test_process_work_dry_run_does_not_require_models(tmp_path: Path):
    work = _make_work(tmp_path, count=2)
    report = process_work(
        work,
        MaskConfig(use_segformer=False, use_yolo=False),
        log=lambda _m: None,
    )
    assert report["written_masks"] == 2
    assert report["written_building_masks"] == 0
    # no kill classes -> every pixel kept
    assert read_mask(work / "masks" / "000001.jpg.png").min() == 255


def test_process_work_records_unreadable_frame(tmp_path: Path):
    work = _make_work(tmp_path, count=2)
    (work / "frames" / "000003.jpg").write_bytes(b"not an image")
    report = process_work(
        work,
        MaskConfig(use_yolo=False),
        seg_predictor=_stub_seg(_labels_with_sky()),
        ade_kill_ids={"sky": 2},
        ade_building_ids={"wall": 0},
        log=lambda _m: None,
    )
    assert report["failed"] == 1
    assert report["written_masks"] == 2
    assert report["errors"][0]["name"] == "000003.jpg"
    assert not (work / "masks" / "000003.jpg.png").exists()


def test_process_work_limit_only_touches_first_frames(tmp_path: Path):
    work = _make_work(tmp_path, count=4)
    report = process_work(
        work,
        MaskConfig(use_yolo=False),
        seg_predictor=_stub_seg(_labels_with_sky()),
        ade_kill_ids={"sky": 2},
        ade_building_ids={"wall": 0},
        limit=2,
        log=lambda _m: None,
    )
    assert report["requested"] == 2
    assert report["written_masks"] == 2
    assert not (work / "masks" / "000003.jpg.png").exists()


def test_process_work_instance_only_kills_person(tmp_path: Path):
    work = _make_work(tmp_path, count=1, height=10, width=10)
    person = np.zeros((10, 10), dtype=bool)
    person[:2] = True  # 20 % of the frame, below the 25 % size guard
    report = process_work(
        work,
        MaskConfig(use_segformer=False, dilate_px=0),
        inst_predictor=_stub_inst([("person", person)]),
        log=lambda _m: None,
    )
    mask = read_mask(work / "masks" / "000001.jpg.png")
    assert mask[:2].max() == 0
    assert mask[2:].min() == 255
    assert report["per_frame"][0]["instances"] == {"person": 1}


def test_process_work_flags_low_keep_frames(tmp_path: Path):
    work = _make_work(tmp_path, count=1, height=8, width=10)
    all_sky = np.full((8, 10), 2, dtype=np.uint8)
    report = process_work(
        work,
        MaskConfig(use_yolo=False, dilate_px=0, min_keep_pct=0.02),
        seg_predictor=_stub_seg(all_sky),
        ade_kill_ids={"sky": 2},
        ade_building_ids={"wall": 0},
        log=lambda _m: None,
    )
    assert report["per_frame"][0]["keep_pct"] == 0.0
    assert "low_keep" in report["per_frame"][0]["flags"]
    assert report["totals"]["frames_low_keep"] == 1
    # the mask is still written; dropping frames is A1's job, not A2's
    assert (work / "masks" / "000001.jpg.png").is_file()


def test_process_work_flags_skipped_large_instance(tmp_path: Path):
    work = _make_work(tmp_path, count=1, height=10, width=10)
    facade_like_train = np.zeros((10, 10), dtype=bool)
    facade_like_train[:7] = True  # 70 % of the frame, above the 25 % default guard
    report = process_work(
        work,
        MaskConfig(use_segformer=False, dilate_px=0),
        inst_predictor=_stub_inst([("train", facade_like_train, 0.294)]),
        log=lambda _m: None,
    )
    frame = report["per_frame"][0]
    assert "large_instance_skipped" in frame["flags"]
    assert frame["skipped_large_instances"][0]["class"] == "train"
    assert read_mask(work / "masks" / "000001.jpg.png").min() == 255


def test_process_work_flags_frames_without_building(tmp_path: Path):
    work = _make_work(tmp_path, count=1, height=8, width=10)
    labels = np.full((8, 10), 2, dtype=np.uint8)  # sky only, no building class
    report = process_work(
        work,
        MaskConfig(use_yolo=False, dilate_px=0),
        seg_predictor=_stub_seg(labels),
        ade_kill_ids={"sky": 2},
        ade_building_ids={"wall": 0},
        log=lambda _m: None,
    )
    assert "no_building" in report["per_frame"][0]["flags"]
    assert report["totals"]["frames_without_building"] == 1


def test_process_work_writes_overlays(tmp_path: Path):
    work = _make_work(tmp_path, count=1)
    process_work(
        work,
        MaskConfig(use_yolo=False),
        seg_predictor=_stub_seg(_labels_with_sky()),
        ade_kill_ids={"sky": 2},
        ade_building_ids={"wall": 0},
        overlay_subdir="overlays",
        log=lambda _m: None,
    )
    assert (work / "overlays" / "000001.jpg.png").is_file()


def test_process_work_requires_frames_dir(tmp_path: Path):
    with pytest.raises(MaskError, match="does not exist"):
        process_work(tmp_path / "work", MaskConfig(), log=lambda _m: None)


def test_process_work_requires_non_empty_frames_dir(tmp_path: Path):
    (tmp_path / "work" / "frames").mkdir(parents=True)
    with pytest.raises(MaskError, match="no frame images"):
        process_work(tmp_path / "work", MaskConfig(), log=lambda _m: None)


def test_process_work_requires_class_ids_for_injected_semantics(tmp_path: Path):
    work = _make_work(tmp_path, count=1)
    with pytest.raises(MaskError, match="no ADE20K class ids"):
        process_work(
            work,
            MaskConfig(use_yolo=False),
            seg_predictor=_stub_seg(_labels_with_sky()),
            log=lambda _m: None,
        )


def test_process_work_survives_item_failures(tmp_path: Path):
    work = _make_work(tmp_path, count=2)

    def exploding(_image_rgb):
        raise MaskError("boom")

    report = process_work(
        work,
        MaskConfig(use_yolo=False),
        seg_predictor=exploding,
        ade_kill_ids={"sky": 2},
        ade_building_ids={"wall": 0},
        log=lambda _m: None,
    )
    assert report["failed"] == 2
    assert report["written_masks"] == 0
    assert "boom" in report["errors"][0]["error"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_parser_defaults_match_plan():
    args = build_parser().parse_args(["--work", "/tmp/w"])
    config = config_from_args(args)
    assert config.dilate_px == 5
    assert config.device == "cpu"
    # measured on 41 frames: genuine detections reach down to conf 0.267 (recall
    # matters), while the one false positive is separated by area, not confidence
    # (48.94 % of the frame vs 10.70 % for the largest genuine detection).
    assert config.conf == pytest.approx(0.25)
    assert config.max_instance_pct == pytest.approx(0.25)
    assert config.seg_model == DEFAULT_SEGFORMER_MODEL
    assert config.yolo_model == DEFAULT_YOLO_MODEL
    assert config.min_keep_pct == pytest.approx(0.02)
    assert config.threads is None or config.threads >= 1
    assert config.kill_classes == ADE20K_KILL_CLASSES
    assert config.building_classes == ADE20K_BUILDING_CLASSES


def test_parser_kill_extra_and_replace():
    args = build_parser().parse_args(
        ["--work", "/tmp/w", "--kill-extra", "flag, awning", "--building-classes", "building"]
    )
    config = config_from_args(args)
    assert config.kill_classes[-2:] == ("flag", "awning")
    assert config.kill_classes[: len(ADE20K_KILL_CLASSES)] == ADE20K_KILL_CLASSES
    assert config.building_classes == ("building",)
    replaced = config_from_args(
        build_parser().parse_args(["--work", "/tmp/w", "--kill-replace", "sky"])
    )
    assert replaced.kill_classes == ("sky",)


def test_parser_max_instance_pct_is_a_percentage():
    config = config_from_args(
        build_parser().parse_args(["--work", "/tmp/w", "--max-instance-pct", "65"])
    )
    assert config.max_instance_pct == pytest.approx(0.65)
    disabled = config_from_args(
        build_parser().parse_args(["--work", "/tmp/w", "--max-instance-pct", "100"])
    )
    assert disabled.max_instance_pct == pytest.approx(1.0)


def test_mask_config_window_option_appends_reflective_classes():
    base = MaskConfig()
    assert set(base.merged_kill_classes()) == set(ADE20K_KILL_CLASSES)
    with_windows = MaskConfig(mask_windows=True)
    assert set(ADE20K_REFLECTIVE_CLASSES) <= set(with_windows.merged_kill_classes())


def test_cli_requires_work_argument(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2


def test_cli_list_classes_exits_zero(capsys: pytest.CaptureFixture[str]):
    assert main(["--list-classes"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "sky" in payload["ade20k_kill"]
    assert "building" in payload["ade20k_building"]


def test_cli_dry_run_reports_plan_without_models(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    work = _make_work(tmp_path, count=2)
    code = main(["--work", str(work), "--dry-run", "--models-dir", str(tmp_path / "models")])
    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["frames_found"] == 2
    assert plan["cached_models"]["yolo"] is False
    assert not (work / "masks").exists()


def test_cli_dry_run_missing_frames_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    assert main(["--work", str(tmp_path / "nope"), "--dry-run"]) == 2
    capsys.readouterr()


def test_cli_full_run_without_models(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    work = _make_work(tmp_path, count=2)
    code = main(["--work", str(work), "--no-segformer", "--no-yolo", "--no-building"])
    assert code == 0
    capsys.readouterr()
    assert (work / "masks" / "000001.jpg.png").is_file()
    assert not (work / "building_masks").exists()


def test_resolve_models_dir_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VIDEOFEM_MODEL_DIR", str(tmp_path / "fromenv"))
    assert resolve_models_dir() == tmp_path / "fromenv"
    assert resolve_models_dir(tmp_path / "explicit") == tmp_path / "explicit"
    monkeypatch.delenv("VIDEOFEM_MODEL_DIR")
    assert str(resolve_models_dir()).endswith("recon-models")


# --------------------------------------------------------------------------- #
# slow: real models (network + ~20 MB of weights on first run)
# --------------------------------------------------------------------------- #
@pytest.mark.slow
@needs_models
def test_slow_segformer_predicts_sky_on_top(tmp_path: Path):
    from recon.masks import AdeSegformerPredictor

    predictor = AdeSegformerPredictor(threads=4)
    # synthetic "outdoor" frame: blue top half, grey bottom half
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[:120] = (135, 206, 235)  # sky blue, RGB
    image[120:] = (110, 110, 110)
    labels = predictor(image)
    assert labels.ndim == 2 and labels.shape[0] > 0
    sky_id = resolve_class_ids(predictor.id2label, ["sky"])["sky"]
    top = labels[: labels.shape[0] // 2]
    assert (top == sky_id).mean() > 0.3, "sky should dominate the upper half of the frame"


@pytest.mark.slow
@needs_models
def test_slow_yolo_loads_and_returns_no_instances_on_blank():
    from recon.masks import YoloInstancePredictor

    predictor = YoloInstancePredictor(conf=0.25)
    blank = np.full((240, 320, 3), 128, dtype=np.uint8)
    instances = predictor(blank)
    assert isinstance(instances, list)
    assert instances == []


@pytest.mark.slow
@needs_models
def test_slow_end_to_end_on_synthetic_work(tmp_path: Path):
    work = _make_work(tmp_path, count=1, height=240, width=320)
    report = process_work(work, MaskConfig(dilate_px=3), log=lambda _m: None)
    assert report["written_masks"] == 1
    mask = read_mask(work / "masks" / "000001.jpg.png")
    assert mask.shape == (240, 320)
    assert 0.0 <= report["totals"]["keep_pct_mean"] <= 100.0
