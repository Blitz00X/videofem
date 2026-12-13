"""Unit tests for `recon.frames` (A1 · kare seçimi).

Sentetik veriyle çalışır: ağ, model indirme veya gerçek video gerekmez.
Çalıştırma::

    .venv/bin/python -m pytest tests/test_recon_frames.py -q
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recon.frames import (  # noqa: E402
    REQUIRED_FRAME_KEYS,
    REQUIRED_META_KEYS,
    FrameSelectionError,
    SelectionParams,
    _local_sharpness_reference,
    laplace_sharpness,
    main,
    match_motion,
    select_frames,
    working_gray,
)

WIDTH, HEIGHT = 640, 360
FPS = 30


# --------------------------------------------------------------------------- #
# Sentetik sahne yardımcıları
# --------------------------------------------------------------------------- #
def textured_scene(seed: int = 3) -> np.ndarray:
    """ORB özellikleri barındıran, yumuşatılmış sentetik doku."""
    rng = np.random.RandomState(seed)
    base = cv2.resize(
        (rng.rand(HEIGHT // 8, WIDTH // 8) * 255).astype(np.uint8),
        (WIDTH, HEIGHT),
        interpolation=cv2.INTER_CUBIC,
    )
    base = cv2.GaussianBlur(base, (5, 5), 1.5)
    scene = np.dstack([base, base, base])
    for _ in range(40):
        center = (int(rng.randint(0, WIDTH)), int(rng.randint(0, HEIGHT)))
        color = tuple(int(v) for v in rng.randint(20, 255, 3))
        cv2.circle(scene, center, int(rng.randint(10, 45)), color, -1, lineType=cv2.LINE_AA)
    for _ in range(25):
        first = (int(rng.randint(0, WIDTH)), int(rng.randint(0, HEIGHT)))
        second = (int(rng.randint(0, WIDTH)), int(rng.randint(0, HEIGHT)))
        cv2.line(scene, first, second, (255, 255, 255), 3, lineType=cv2.LINE_AA)
    return scene


def translate(scene: np.ndarray, dx: float, dy: float = 0.0) -> np.ndarray:
    warp = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(scene, warp, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)


def rotate(scene: np.ndarray, degrees: float) -> np.ndarray:
    focal = 0.8 * WIDTH
    k_matrix = np.array([[focal, 0, WIDTH / 2], [0, focal, HEIGHT / 2], [0, 0, 1]], float)
    rotation = cv2.Rodrigues(np.array([0.0, np.deg2rad(degrees), 0.0]))[0]
    return cv2.warpPerspective(
        scene,
        k_matrix @ rotation @ np.linalg.inv(k_matrix),
        (WIDTH, HEIGHT),
        borderMode=cv2.BORDER_REPLICATE,
    )


def parallax_pair(scene: np.ndarray, shift: float) -> np.ndarray:
    """Ön düzlem 3 kat hızlı, arka düzlem 1 kat: derinlik farkı (gerçek parallax)."""
    near = translate(scene, shift * 3)
    far = translate(scene, shift)
    mask = np.zeros((HEIGHT, WIDTH, 1), np.float32)
    mask[:, : WIDTH // 2] = 1.0
    blended = near.astype(np.float32) * mask + far.astype(np.float32) * (1.0 - mask)
    return blended.astype(np.uint8)


def blur(image: np.ndarray, sigma: float = 9.0) -> np.ndarray:
    kernel = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(image, (kernel, kernel), 0)


def write_video(path: Path, frames: list[np.ndarray], fps: int = FPS) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise unittest.SkipTest("OpenCV video yazıcısı bu ortamda açılmadı")
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def write_images(folder: Path, frames: list[np.ndarray]) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, frame in enumerate(frames, start=1):
        target = folder / f"{index:06d}.jpg"
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        assert ok
        target.write_bytes(buffer.tobytes())
        paths.append(target)
    return paths


def sequence_with_stop_and_blur() -> list[np.ndarray]:
    """Yürüyüş (1,5 s) → kamera durdu (1,5 s) → ağır bulanıklık (0,5 s) → 3,5 s."""
    scene = textured_scene()
    frames: list[np.ndarray] = []
    frozen = None
    for index in range(105):
        if 45 <= index < 90:
            frame = frozen
        elif index >= 90:
            frame = blur(translate(scene, (index - 90) * 3))
        else:
            frame = translate(scene, index * 3)
        if index == 44:
            frozen = frame
        frames.append(frame)
    return frames


def sequence_with_rotation() -> list[np.ndarray]:
    """Yürüyüş (1 s) → aynı yerden yerinde dönme (2,5 s)."""
    scene = textured_scene()
    frames: list[np.ndarray] = []
    for index in range(105):
        if index < 30:
            frames.append(translate(scene, index * 3))
        else:
            frames.append(rotate(scene, (index - 29) * 0.25))
    return frames


# --------------------------------------------------------------------------- #
# Saf fonksiyonlar
# --------------------------------------------------------------------------- #
class WorkingGrayTests(unittest.TestCase):
    def test_long_side_is_640_and_single_channel(self):
        image = np.zeros((1080, 1920, 3), np.uint8)
        gray = working_gray(image)
        self.assertEqual(gray.ndim, 2)
        self.assertEqual(max(gray.shape), 640)
        self.assertEqual(gray.shape[0], 360)

    def test_portrait_image_is_bounded(self):
        gray = working_gray(np.zeros((1920, 1080, 3), np.uint8))
        self.assertEqual(max(gray.shape), 640)
        self.assertEqual(gray.shape[1], 360)

    def test_empty_image_is_rejected(self):
        with self.assertRaises(FrameSelectionError):
            working_gray(np.zeros((0, 0), np.uint8))


class SharpnessTests(unittest.TestCase):
    def test_blurred_frame_scores_lower(self):
        scene = textured_scene()
        sharp = laplace_sharpness(working_gray(scene))
        blurred = laplace_sharpness(working_gray(blur(scene, sigma=9.0)))
        self.assertGreater(sharp, 0.0)
        self.assertLess(blurred, 0.2 * sharp)

    def test_flat_image_is_zero(self):
        self.assertAlmostEqual(laplace_sharpness(np.zeros((100, 100), np.uint8)), 0.0)


class LocalReferenceTests(unittest.TestCase):
    def test_centred_window_uses_neighbours(self):
        reference = _local_sharpness_reference([100.0, 110.0, 105.0], 90.0, [95.0, 100.0], 9)
        self.assertAlmostEqual(reference, 100.0)

    def test_blurred_frame_alone_does_not_move_reference(self):
        reference = _local_sharpness_reference([1000.0] * 4, 5.0, [1000.0] * 4, 9)
        self.assertAlmostEqual(reference, 1000.0)

    def test_empty_window_is_zero(self):
        self.assertEqual(_local_sharpness_reference([], 0.0, [], 9), 0.0)


# --------------------------------------------------------------------------- #
# match_motion
# --------------------------------------------------------------------------- #
class MatchMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = textured_scene()
        cls.gray = working_gray(cls.scene)

    def test_nearly_identical_frames_report_no_motion(self):
        rng = np.random.RandomState(5)
        noisy = np.clip(
            self.scene.astype(np.int16) + rng.randint(-3, 4, self.scene.shape), 0, 255
        ).astype(np.uint8)
        estimate = match_motion(self.gray, working_gray(noisy))
        self.assertGreater(estimate.matches, 50)
        self.assertIsNotNone(estimate.motion_px)
        self.assertLess(estimate.motion_px, 2.0)
        self.assertFalse(estimate.rotation_like)
        self.assertAlmostEqual(estimate.inlier_ratio, 1.0, places=2)

    def test_pure_rotation_is_flagged(self):
        estimate = match_motion(self.gray, working_gray(rotate(self.scene, 2.0)))
        self.assertIsNotNone(estimate.motion_px)
        self.assertGreater(estimate.motion_px, 10.0)
        self.assertIsNotNone(estimate.rotation_px)
        self.assertLess(estimate.rotation_px, 1.5)
        self.assertTrue(estimate.rotation_like, "2 derecelik saf dönme işaretlenmeliydi")
        self.assertTrue(estimate.low_parallax)

    def test_planar_translation_is_not_flagged_as_rotation(self):
        estimate = match_motion(self.gray, working_gray(translate(self.scene, 10)))
        self.assertIsNotNone(estimate.motion_px)
        self.assertAlmostEqual(estimate.motion_px, 10.0, delta=0.5)
        self.assertFalse(
            estimate.rotation_like,
            "düz duvar önünde 10 px öteleme dönme sayılmamalı",
        )

    def test_parallax_is_not_flagged_as_rotation(self):
        estimate = match_motion(self.gray, working_gray(parallax_pair(self.scene, 6.0)))
        self.assertIsNotNone(estimate.homography_px)
        self.assertFalse(estimate.rotation_like)
        self.assertFalse(estimate.low_parallax)

    def test_big_rotation_is_flagged(self):
        estimate = match_motion(self.gray, working_gray(rotate(self.scene, 8.0)))
        self.assertTrue(estimate.rotation_like)

    def test_featureless_frames_do_not_crash(self):
        flat = np.full((HEIGHT, WIDTH), 127, np.uint8)
        estimate = match_motion(flat, flat)
        self.assertEqual(estimate.matches, 0)
        self.assertIsNone(estimate.motion_px)
        self.assertFalse(estimate.rotation_like)
        self.assertFalse(estimate.low_parallax)


# --------------------------------------------------------------------------- #
# Uçtan uca seçim
# --------------------------------------------------------------------------- #
class SelectionContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="recon_frames_test_"))
        self.work = self.tmp / "work"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    # -- sözleşme ---------------------------------------------------------- #
    def test_contract_files_and_keys(self):
        video = write_video(self.tmp / "clip.avi", sequence_with_stop_and_blur()[:45])
        select_frames([video], self.work, params=SelectionParams(fps=2.0))

        frames_dir = self.work / "frames"
        self.assertTrue(frames_dir.is_dir())
        records = json.loads((self.work / "frames.json").read_text(encoding="utf-8"))
        meta = json.loads((self.work / "meta.json").read_text(encoding="utf-8"))
        self.assertIsInstance(records, list)
        self.assertGreater(len(records), 0)
        for record in records:
            for key in REQUIRED_FRAME_KEYS:
                self.assertIn(key, record)
            self.assertIsInstance(record["kept"], bool)
            self.assertIn(record["reason"], {"ok", "rotation", "blurry", "duplicate"})
            self.assertGreater(record["width"], 0)
            self.assertGreater(record["height"], 0)
            if record["kept"]:
                self.assertTrue((frames_dir / record["name"]).is_file())
                self.assertEqual(record["path"], f"frames/{record['name']}")
            else:
                self.assertFalse((frames_dir / record["name"]).is_file())
                self.assertIsNone(record["path"])
        for key in REQUIRED_META_KEYS:
            self.assertIn(key, meta)
        self.assertEqual(meta["source"], "video")
        self.assertEqual(meta["fps"], 2.0)
        self.assertAlmostEqual(meta["duration"], 1.5, delta=0.1)
        self.assertEqual(meta["frames"], sum(1 for record in records if record["kept"]))
        self.assertEqual(meta["tool"], "recon.frames")
        self.assertEqual(len(list(frames_dir.glob("*.jpg"))), meta["frames"])

    def test_frame_names_are_six_digit_and_ordered_by_time(self):
        video = write_video(self.tmp / "clip.avi", sequence_with_stop_and_blur()[:45])
        result = select_frames([video], self.work, params=SelectionParams(fps=2.0))
        kept = [record for record in result["frames"] if record["kept"]]
        self.assertGreater(len(kept), 1)
        for record in kept:
            self.assertRegex(record["name"], r"^\d{6}\.jpg$")
        times = [record["t"] for record in kept]
        self.assertEqual(times, sorted(times))

    # -- eleme davranışı --------------------------------------------------- #
    def test_frozen_camera_is_deduplicated(self):
        video = write_video(self.tmp / "clip.avi", sequence_with_stop_and_blur())
        result = select_frames([video], self.work, params=SelectionParams(fps=2.0))
        frozen = [
            record
            for record in result["frames"]
            if record["t"] is not None and 1.5 <= record["t"] < 3.0
        ]
        self.assertGreaterEqual(len(frozen), 2)
        self.assertGreaterEqual(
            sum(1 for record in frozen if record["kept"]),
            1,
            "durmuş kameradan en az bir kare tutulmalı",
        )
        self.assertLessEqual(
            sum(1 for record in frozen if record["kept"]),
            1,
            "kamera durmuş bölümden yalnız bir kare tutulmalı",
        )
        duplicates = [record for record in frozen if record["reason"] == "duplicate"]
        self.assertGreaterEqual(len(duplicates), 1)
        for record in duplicates:
            self.assertLess(record["motion_px"], 2.0)

    def test_blurry_segment_is_rejected(self):
        video = write_video(self.tmp / "clip.avi", sequence_with_stop_and_blur())
        result = select_frames([video], self.work, params=SelectionParams(fps=2.0))
        blurry = [record for record in result["frames"] if record["t"] is not None and record["t"] >= 3.0]
        self.assertGreaterEqual(len(blurry), 1)
        for record in blurry:
            self.assertEqual(record["reason"], "blurry")
            self.assertFalse(record["kept"])
            self.assertLess(record["sharpness_ratio"], 0.55)

    def test_in_place_rotation_is_flagged_but_kept(self):
        video = write_video(self.tmp / "clip.avi", sequence_with_rotation())
        result = select_frames([video], self.work, params=SelectionParams(fps=2.0))
        rotations = [record for record in result["frames"] if record["reason"] == "rotation"]
        self.assertGreaterEqual(len(rotations), 1, "yerinde dönme işaretlenmeliydi")
        for record in rotations:
            self.assertTrue(record["kept"], "dönme işaretli kare atılmaz")
            self.assertTrue(record["rotation"])
            self.assertGreater(record["motion_px"], record["rotation_px"])

    def test_blur_ratio_zero_disables_blur_filter(self):
        video = write_video(self.tmp / "clip.avi", sequence_with_stop_and_blur())
        result = select_frames(
            [video], self.work, params=SelectionParams(fps=2.0, blur_ratio=0.0, dup_px=0.0)
        )
        self.assertEqual(result["meta"]["selection"]["blur_rejected"], 0)
        self.assertEqual(result["meta"]["selection"]["duplicate_rejected"], 0)

    # -- yeniden boyutlandırma / temizlik ---------------------------------- #
    def test_max_side_resizes_written_frames(self):
        video = write_video(self.tmp / "clip.avi", sequence_with_stop_and_blur()[:45])
        result = select_frames(
            [video], self.work, params=SelectionParams(fps=2.0, max_side=320)
        )
        kept = [record for record in result["frames"] if record["kept"]]
        self.assertGreater(len(kept), 0)
        for record in kept:
            self.assertLessEqual(max(record["width"], record["height"]), 320)
        saved = cv2.imdecode(
            np.fromfile(str(self.work / "frames" / kept[0]["name"]), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        self.assertLessEqual(max(saved.shape[:2]), 320)

    def test_stale_frames_are_cleared(self):
        video = write_video(self.tmp / "clip.avi", sequence_with_stop_and_blur()[:45])
        frames_dir = self.work / "frames"
        frames_dir.mkdir(parents=True)
        (frames_dir / "000001.jpg").write_bytes(b"stale")
        (frames_dir / "000002.jpg").write_bytes(b"stale")
        (frames_dir / "notlar.txt").write_text("silinmemeli", encoding="utf-8")
        result = select_frames([video], self.work, params=SelectionParams(fps=2.0))
        self.assertEqual(result["meta"]["selection"]["cleared_previous_frames"], 2)
        self.assertTrue((frames_dir / "notlar.txt").is_file())
        self.assertGreater(len(list(frames_dir.glob("*.jpg"))), 0)

    def test_keep_existing_raises(self):
        video = write_video(self.tmp / "clip.avi", sequence_with_stop_and_blur()[:10])
        frames_dir = self.work / "frames"
        frames_dir.mkdir(parents=True)
        (frames_dir / "000001.jpg").write_bytes(b"stale")
        with self.assertRaises(FrameSelectionError):
            select_frames(
                [video], self.work, params=SelectionParams(fps=2.0), clear_existing=False
            )

    # -- görüntü klasörü --------------------------------------------------- #
    def test_image_folder_without_times_keeps_time_null(self):
        scene = textured_scene()
        folder = self.tmp / "images"
        write_images(folder, [translate(scene, i * 8) for i in range(6)])
        result = select_frames([folder], self.work, params=SelectionParams(fps=2.0))
        self.assertEqual(result["meta"]["source"], "frames")
        self.assertEqual(result["meta"]["t_basis"], "none")
        self.assertIsNone(result["meta"]["duration"])
        for record in result["frames"]:
            self.assertIsNone(record["t"])
            self.assertEqual(record["t_basis"], "none")
        self.assertEqual(result["meta"]["sources"][0]["images"], 6)
        self.assertEqual(result["meta"]["sources"][0]["kind"], "images")

    def test_image_folder_uses_meta_fps_for_times(self):
        scene = textured_scene()
        folder = self.tmp / "images"
        write_images(folder, [translate(scene, i * 8) for i in range(4)])
        # 4 görüntü, video 1 kare/sn: t = 0, 1, 2, 3 s → her görüntü kendi penceresinde.
        (self.tmp / "meta.json").write_text(json.dumps({"fps": 1.0}), encoding="utf-8")
        result = select_frames([folder], self.work, params=SelectionParams(fps=2.0))
        self.assertEqual(result["meta"]["t_basis"], "meta_fps")
        times = [record["t"] for record in result["frames"]]
        self.assertEqual(times, [0.0, 1.0, 2.0, 3.0])

    def test_image_folder_windows_images_by_time(self):
        scene = textured_scene()
        folder = self.tmp / "images"
        write_images(folder, [translate(scene, i * 8) for i in range(4)])
        # 4 kare/sn verilirse 0,5 sn'lik pencereye iki görüntü düşer → 2 aday.
        (self.tmp / "meta.json").write_text(json.dumps({"fps": 4.0}), encoding="utf-8")
        result = select_frames([folder], self.work, params=SelectionParams(fps=2.0))
        self.assertEqual(result["meta"]["candidates"], 2)
        for record in result["frames"]:
            self.assertIn(record["t"], {0.0, 0.25, 0.5, 0.75})

    def test_partial_times_do_not_merge_unrelated_images(self):
        scene = textured_scene()
        folder = self.tmp / "images"
        write_images(folder, [translate(scene, i * 8) for i in range(4)])
        # frames.json yalnız iki dosyanın zamanını biliyor; diğer ikisi kendi penceresine düşmeli.
        (self.tmp / "frames.json").write_text(
            json.dumps([{"name": "000001.jpg", "t": 0.0}, {"name": "000002.jpg", "t": 5.0}]),
            encoding="utf-8",
        )
        result = select_frames([folder], self.work, params=SelectionParams(fps=2.0))
        self.assertEqual(result["meta"]["candidates"], 4)
        self.assertEqual([record["t"] for record in result["frames"]], [0.0, 5.0, None, None])

    def test_image_folder_duplicates_are_rejected(self):
        scene = textured_scene()
        folder = self.tmp / "images"
        frames = [translate(scene, 0), translate(scene, 12), translate(scene, 12), translate(scene, 24)]
        write_images(folder, frames)
        result = select_frames([folder], self.work, params=SelectionParams(fps=2.0))
        reasons = [record["reason"] for record in result["frames"]]
        self.assertEqual(reasons.count("duplicate"), 1)
        self.assertEqual(sum(1 for record in result["frames"] if record["kept"]), 3)

    def test_single_image_input(self):
        scene = textured_scene()
        folder = self.tmp / "images"
        write_images(folder, [scene, translate(scene, 20)])
        result = select_frames([folder / "000002.jpg"], self.work, params=SelectionParams(fps=2.0))
        self.assertEqual(result["meta"]["candidates"], 1)
        self.assertEqual(result["meta"]["sources"][0]["images"], 1)
        self.assertEqual(result["frames"][0]["src"], str(folder / "000002.jpg"))

    # -- çoklu girdi / meta ------------------------------------------------- #
    def test_multiple_inputs_get_unique_names(self):
        scene = textured_scene()
        video = write_video(self.tmp / "clip.avi", [translate(scene, i * 3) for i in range(30)])
        folder = self.tmp / "images"
        write_images(folder, [translate(scene, 200 + i * 8) for i in range(2)])
        result = select_frames([video, folder], self.work, params=SelectionParams(fps=2.0))
        names = [record["name"] for record in result["frames"]]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(result["meta"]["source"], "mixed")
        self.assertEqual(len(result["meta"]["sources"]), 2)
        self.assertEqual(len(list((self.work / "frames").glob("*.jpg"))), result["meta"]["frames"])

    def test_input_meta_and_gps_are_preserved(self):
        scene = textured_scene()
        folder = self.tmp / "images"
        write_images(folder, [translate(scene, i * 8) for i in range(3)])
        self.work.mkdir(parents=True)
        (self.work / "meta.json").write_text(
            json.dumps({"fps": 2.0, "duration": 1.5, "source": "frames", "webxr": True,
                        "gps": [38.4, 27.1], "note": "tarayıcı"}),
            encoding="utf-8",
        )
        result = select_frames([folder], self.work, params=SelectionParams(fps=2.0))
        meta = result["meta"]
        self.assertEqual(meta["gps"], [38.4, 27.1])
        self.assertTrue(meta["webxr"])
        self.assertEqual(meta["input_meta"]["note"], "tarayıcı")

    def test_webxr_flag_from_webxr_json(self):
        scene = textured_scene()
        folder = self.tmp / "images"
        write_images(folder, [translate(scene, i * 8) for i in range(3)])
        self.work.mkdir(parents=True)
        (self.work / "webxr.json").write_text("[]", encoding="utf-8")
        result = select_frames([folder], self.work, params=SelectionParams(fps=2.0))
        self.assertTrue(result["meta"]["webxr"])

    # -- hatalar ----------------------------------------------------------- #
    def test_missing_input_raises(self):
        with self.assertRaises(FrameSelectionError):
            select_frames([self.tmp / "yok.mp4"], self.work)

    def test_bad_fps_raises(self):
        scene = textured_scene()
        folder = self.tmp / "images"
        write_images(folder, [translate(scene, i * 8) for i in range(2)])
        with self.assertRaises(FrameSelectionError):
            select_frames([folder], self.work, params=SelectionParams(fps=0.0))

    def test_empty_folder_raises(self):
        folder = self.tmp / "bosh"
        folder.mkdir()
        with self.assertRaises(FrameSelectionError):
            select_frames([folder], self.work)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="recon_frames_cli_"))
        self.scene = textured_scene()
        self.folder = self.tmp / "images"
        write_images(self.folder, [translate(self.scene, i * 8) for i in range(4)])
        self.work = self.tmp / "work"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_main_writes_outputs(self):
        code = main(["--input", str(self.folder), "--work", str(self.work), "--fps", "2"])
        self.assertEqual(code, 0)
        self.assertTrue((self.work / "frames.json").is_file())
        self.assertTrue((self.work / "meta.json").is_file())

    def test_main_with_max_side_and_json(self):
        code = main(
            ["-i", str(self.folder), "-w", str(self.work), "--max-side", "200", "--json"]
        )
        self.assertEqual(code, 0)
        meta = json.loads((self.work / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["selection"]["params"]["max_side"], 200)
        self.assertLessEqual(max(record["width"] for record in json.loads(
            (self.work / "frames.json").read_text(encoding="utf-8")
        )), 200)

    def test_main_reports_missing_input_with_exit_code_2(self):
        code = main(["--input", str(self.tmp / "yok.mp4"), "--work", str(self.work)])
        self.assertEqual(code, 2)
        self.assertFalse((self.work / "frames.json").is_file())

    def test_parser_requires_input_and_work(self):
        with self.assertRaises(SystemExit):
            main([])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
