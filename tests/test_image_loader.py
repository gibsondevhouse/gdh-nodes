"""Unit tests for the GDH Image Loader core (decode, rotate, mask, resize)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.image_loader import (  # noqa: E402
    RESIZE_OFF,
    RESIZE_SDXL,
    display_stem,
    ensure_inside,
    file_fingerprint,
    load_image_file,
    read_upright,
    sdxl_target_size,
)


def _exif_with_orientation(value: int) -> Image.Exif:
    exif = Image.Exif()
    exif[0x0112] = value
    return exif


class _TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def save(self, img, name, **kwargs):
        path = self.dir / name
        img.save(path, **kwargs)
        return str(path)


class TestSdxlTargetSize(unittest.TestCase):
    def test_landscape_three_two(self):
        self.assertEqual(sdxl_target_size(3000, 2000), (1280, 832))

    def test_portrait_is_mirrored(self):
        self.assertEqual(sdxl_target_size(2000, 3000), (832, 1280))

    def test_already_one_megapixel_square(self):
        self.assertEqual(sdxl_target_size(1024, 1024), (1024, 1024))

    def test_tiny_image_is_scaled_up(self):
        w, h = sdxl_target_size(256, 256)
        self.assertEqual((w, h), (1024, 1024))

    def test_panorama_keeps_minimum_side(self):
        w, h = sdxl_target_size(20000, 100)
        self.assertGreaterEqual(h, 64)
        self.assertEqual((w % 64, h % 64), (0, 0))

    def test_multiple_of_options(self):
        for multiple in (8, 16, 32, 64):
            w, h = sdxl_target_size(3000, 2000, multiple)
            self.assertEqual((w % multiple, h % multiple), (0, 0))
            self.assertLess(abs(w * h - 1024 * 1024) / (1024 * 1024), 0.08)

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            sdxl_target_size(0, 10)


class TestHelpers(_TempDirCase):
    def test_display_stem(self):
        self.assertEqual(display_stem("beach_01.png"), "beach_01")
        self.assertEqual(display_stem("trips/beach_01.jpeg"), "beach_01")
        self.assertEqual(display_stem("clipspace/clipspace-painted-1.png [input]"), "clipspace-painted-1")
        self.assertEqual(display_stem("a\\b\\c.webp"), "c")

    def test_ensure_inside_accepts_and_rejects(self):
        inside = self.save(Image.new("RGB", (4, 4)), "ok.png")
        self.assertTrue(ensure_inside(inside, [str(self.dir)]))
        with self.assertRaises(ValueError):
            ensure_inside(str(self.dir / ".." / "x.png"), [str(self.dir)])
        with self.assertRaises(ValueError):
            ensure_inside(inside, [str(self.dir / "other")])

    def test_fingerprint_changes_with_content(self):
        path = self.save(Image.new("RGB", (4, 4), (1, 2, 3)), "a.png")
        first = file_fingerprint(path)
        self.assertEqual(first, file_fingerprint(path))
        self.save(Image.new("RGB", (4, 4), (9, 9, 9)), "a.png")
        self.assertNotEqual(first, file_fingerprint(path))


class TestReadUpright(_TempDirCase):
    def _marked(self):
        """6x4 image with one red pixel at the top-left corner."""
        img = Image.new("RGB", (6, 4), (0, 0, 255))
        img.putpixel((0, 0), (255, 0, 0))
        return img

    def test_exif_orientations_rotate_image_and_mask_together(self):
        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                rgba = self._marked().convert("RGBA")
                rgba.putpixel((0, 0), (255, 0, 0, 0))  # transparent marker pixel
                path = self.save(rgba, f"o{orientation}.png", exif=_exif_with_orientation(orientation))
                rgb, alpha = read_upright(path)
                self.assertEqual(rgb.size, alpha.size)
                if orientation in (5, 6, 7, 8):
                    self.assertEqual(rgb.size, (4, 6))
                else:
                    self.assertEqual(rgb.size, (6, 4))
                red = [
                    (x, y)
                    for y in range(rgb.size[1])
                    for x in range(rgb.size[0])
                    if rgb.getpixel((x, y)) == (255, 0, 0)
                ]
                clear = [
                    (x, y)
                    for y in range(alpha.size[1])
                    for x in range(alpha.size[0])
                    if alpha.getpixel((x, y)) == 0
                ]
                self.assertEqual(len(red), 1)
                self.assertEqual(red, clear)

    def test_rgb_has_opaque_alpha(self):
        path = self.save(self._marked(), "rgb.png")
        rgb, alpha = read_upright(path)
        self.assertEqual(rgb.mode, "RGB")
        self.assertEqual(alpha.getextrema(), (255, 255))

    def test_palette_with_transparency(self):
        img = Image.new("P", (4, 4), 0)
        img.putpalette([255, 0, 0, 0, 255, 0] + [0] * 250 * 3)
        img.info["transparency"] = 0
        path = self.save(img, "pal.png", transparency=0)
        rgb, alpha = read_upright(path)
        self.assertEqual(alpha.getextrema(), (0, 0))

    def test_grayscale_alpha(self):
        path = self.save(Image.new("LA", (4, 4), (100, 128)), "la.png")
        rgb, alpha = read_upright(path)
        self.assertEqual(rgb.getpixel((0, 0)), (100, 100, 100))
        self.assertEqual(alpha.getpixel((0, 0)), 128)

    def test_cmyk_jpeg_reads_as_rgb(self):
        path = self.save(Image.new("CMYK", (8, 8), (0, 0, 0, 0)), "cmyk.jpg")
        rgb, alpha = read_upright(path)
        self.assertEqual(rgb.mode, "RGB")
        self.assertEqual(alpha.getextrema(), (255, 255))

    def test_sixteen_bit_grayscale(self):
        data = np.full((4, 4), 32768, dtype=np.uint16)
        path = self.save(Image.fromarray(data), "g16.png")
        rgb, alpha = read_upright(path)
        value = rgb.getpixel((0, 0))[0]
        self.assertTrue(126 <= value <= 129, value)

    def test_animated_gif_uses_first_frame_only(self):
        red = Image.new("RGB", (8, 8), (255, 0, 0))
        blue = Image.new("RGB", (12, 12), (0, 0, 255))
        path = self.save(red, "anim.gif", save_all=True, append_images=[blue])
        rgb, _ = read_upright(path)
        self.assertEqual(rgb.size, (8, 8))

    def test_bad_file_names_the_file(self):
        path = self.dir / "broken.png"
        path.write_bytes(b"not an image")
        with self.assertRaises(ValueError) as ctx:
            read_upright(str(path))
        self.assertIn("broken.png", str(ctx.exception))


class TestLoadImageFile(_TempDirCase):
    def test_no_alpha_gives_zero_mask_at_image_size(self):
        path = self.save(Image.new("RGB", (30, 20), (10, 20, 30)), "rgb.png")
        out = load_image_file(path)
        self.assertEqual(out.image.shape, (1, 20, 30, 3))
        self.assertEqual(out.mask.shape, (1, 20, 30))
        self.assertEqual(float(out.mask.max()), 0.0)
        self.assertEqual((out.width, out.height), (30, 20))
        self.assertEqual(out.image.dtype, torch.float32)
        self.assertEqual(out.mask.dtype, torch.float32)

    def test_painted_alpha_is_the_mask_with_core_polarity(self):
        rgba = Image.new("RGBA", (10, 10), (200, 100, 50, 255))
        for x in range(2, 6):
            for y in range(2, 6):
                rgba.putpixel((x, y), (200, 100, 50, 0))
        path = self.save(rgba, "painted.png")
        out = load_image_file(path)
        self.assertEqual(float(out.mask[0, 3, 3]), 1.0)
        self.assertEqual(float(out.mask[0, 8, 8]), 0.0)
        # Colour under the transparent area is kept (straight alpha).
        self.assertAlmostEqual(float(out.image[0, 3, 3, 0]), 200 / 255, places=5)
        self.assertEqual(out.image.shape[-1], 3)

    def test_resize_off_returns_same_tensor_for_original(self):
        path = self.save(Image.new("RGB", (40, 30)), "a.png")
        out = load_image_file(path, RESIZE_OFF)
        self.assertIs(out.image, out.original_image)

    def test_resize_sdxl_keeps_original_and_aligns_mask(self):
        rgba = Image.new("RGBA", (300, 200), (10, 20, 30, 255))
        for x in range(100, 200):
            for y in range(50, 150):
                rgba.putpixel((x, y), (10, 20, 30, 0))
        path = self.save(rgba, "big.png")
        out = load_image_file(path, RESIZE_SDXL, "64")
        self.assertEqual((out.width, out.height), sdxl_target_size(300, 200, 64))
        self.assertEqual(out.image.shape, (1, out.height, out.width, 3))
        self.assertEqual(out.mask.shape, (1, out.height, out.width))
        self.assertEqual(out.original_image.shape, (1, 200, 300, 3))
        self.assertEqual(out.width % 64, 0)
        self.assertEqual(out.height % 64, 0)
        self.assertGreaterEqual(float(out.mask.min()), 0.0)
        self.assertLessEqual(float(out.mask.max()), 1.0)
        centre = out.mask[0, out.height // 2, out.width // 2]
        corner = out.mask[0, 2, 2]
        self.assertGreater(float(centre), 0.99)
        self.assertLess(float(corner), 0.01)

    def test_resize_keeps_original_values_untouched(self):
        path = self.save(Image.new("RGB", (300, 200), (255, 0, 0)), "red.png")
        first = load_image_file(path, RESIZE_SDXL)
        before = first.original_image.clone()
        load_image_file(path, RESIZE_SDXL)
        self.assertTrue(torch.equal(first.original_image, before))

    def test_returns_new_tensors_each_call(self):
        path = self.save(Image.new("RGB", (16, 16)), "a.png")
        a = load_image_file(path)
        b = load_image_file(path)
        self.assertIsNot(a.image, b.image)

    def test_path_outside_allowed_dirs_is_rejected(self):
        path = self.save(Image.new("RGB", (8, 8)), "a.png")
        with self.assertRaises(ValueError):
            load_image_file(path, allowed_dirs=[str(self.dir / "nope")])
        self.assertEqual(load_image_file(path, allowed_dirs=[str(self.dir)]).width, 8)

    def test_bad_options_name_the_input(self):
        path = self.save(Image.new("RGB", (8, 8)), "a.png")
        with self.assertRaises(ValueError) as ctx:
            load_image_file(path, "Huge")
        self.assertIn("resize", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            load_image_file(path, RESIZE_OFF, "7")
        self.assertIn("multiple_of", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
