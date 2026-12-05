"""Unit tests for the GDH SDXL Prompt core helpers."""

import unittest

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.sdxl_prompt import (  # noqa: E402
    DEFAULT_NEGATIVE_PRESET,
    DEFAULT_QUALITY_PRESET,
    NEGATIVE_PRESETS,
    NO_PRESET,
    PART_SEPARATOR,
    PRESET_ALIASES,
    QUALITY_PRESETS,
    ComposedPrompt,
    PromptPreset,
    canonical_preset_name,
    clean_part,
    compose_negative,
    compose_positive,
    CUSTOM_SIZE_FIELDS,
    SIZE_AUTO,
    SIZE_CUSTOM,
    SIZE_OPTIONS,
    build_size_cond,
    find_unbalanced_parens,
    resolve_preset,
    spill_report,
)
from gdh_nodes.core.sdxl_ksampler import MAX_RESOLUTION, MIN_RESOLUTION  # noqa: E402


class PresetTests(unittest.TestCase):
    def test_option_order_and_defaults(self):
        self.assertEqual(list(QUALITY_PRESETS), ["None", "Photo", "Pony", "Illustrious"])
        self.assertEqual(
            list(NEGATIVE_PRESETS), ["None", "Standard", "Photo", "Pony", "Illustrious"]
        )
        self.assertEqual(DEFAULT_QUALITY_PRESET, "None")
        self.assertEqual(DEFAULT_NEGATIVE_PRESET, "Standard")
        self.assertIn(DEFAULT_QUALITY_PRESET, QUALITY_PRESETS)
        self.assertIn(DEFAULT_NEGATIVE_PRESET, NEGATIVE_PRESETS)

    def test_every_option_resolves(self):
        for presets, input_name in (
            (QUALITY_PRESETS, "quality_preset"),
            (NEGATIVE_PRESETS, "negative_preset"),
        ):
            for name, preset in presets.items():
                with self.subTest(input=input_name, name=name):
                    self.assertIs(resolve_preset(name, presets, input_name=input_name), preset)

    def test_none_preset_is_empty(self):
        self.assertEqual(QUALITY_PRESETS[NO_PRESET].text, "")
        self.assertEqual(NEGATIVE_PRESETS[NO_PRESET].text, "")

    def test_positions(self):
        self.assertEqual(QUALITY_PRESETS["Photo"].position, "end")
        self.assertEqual(QUALITY_PRESETS["Pony"].position, "start")
        self.assertEqual(QUALITY_PRESETS["Illustrious"].position, "start")
        self.assertEqual(NEGATIVE_PRESETS["Standard"].position, "end")
        self.assertEqual(NEGATIVE_PRESETS["Photo"].position, "end")
        self.assertEqual(NEGATIVE_PRESETS["Pony"].position, "start")
        self.assertEqual(NEGATIVE_PRESETS["Illustrious"].position, "end")

    def test_preset_text_has_no_weight_syntax(self):
        for presets in (QUALITY_PRESETS, NEGATIVE_PRESETS):
            for name, preset in presets.items():
                with self.subTest(name=name):
                    for char in "()[]{}\\":
                        self.assertNotIn(char, preset.text)
                    self.assertEqual(preset.text, preset.text.strip(" ,"))

    def test_photo_negative_extends_standard(self):
        self.assertTrue(NEGATIVE_PRESETS["Photo"].text.startswith(NEGATIVE_PRESETS["Standard"].text))

    def test_alias_resolves_to_current_name(self):
        aliases = {"Old Standard": "Standard"}
        self.assertEqual(
            canonical_preset_name(
                "Old Standard", NEGATIVE_PRESETS, input_name="negative_preset", aliases=aliases
            ),
            "Standard",
        )
        self.assertIs(
            resolve_preset("Old Standard", NEGATIVE_PRESETS, input_name="negative_preset", aliases=aliases),
            NEGATIVE_PRESETS["Standard"],
        )

    def test_alias_to_other_combo_is_not_accepted(self):
        aliases = {"Old Standard": "Standard"}
        with self.assertRaises(ValueError):
            resolve_preset("Old Standard", QUALITY_PRESETS, input_name="quality_preset", aliases=aliases)

    def test_shipped_aliases_point_at_real_presets(self):
        for old, new in PRESET_ALIASES.items():
            with self.subTest(old=old):
                self.assertTrue(new in QUALITY_PRESETS or new in NEGATIVE_PRESETS)
                self.assertNotIn(old, QUALITY_PRESETS)
                self.assertNotIn(old, NEGATIVE_PRESETS)

    def test_unknown_name_names_input_and_options(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_preset("Gone", NEGATIVE_PRESETS, input_name="negative_preset")
        message = str(ctx.exception)
        self.assertIn("negative_preset", message)
        self.assertIn("'Gone'", message)
        self.assertIn("None, Standard, Photo, Pony, Illustrious", message)

    def test_non_string_name_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_preset(None, QUALITY_PRESETS, input_name="quality_preset")
        self.assertIn("quality_preset", str(ctx.exception))

    def test_preset_is_frozen(self):
        with self.assertRaises(Exception):
            QUALITY_PRESETS["Photo"].text = "x"  # type: ignore[misc]
        self.assertIsInstance(QUALITY_PRESETS["Photo"], PromptPreset)


class CleanPartTests(unittest.TestCase):
    def test_trims_whitespace_and_edge_commas(self):
        self.assertEqual(clean_part("  , red dress ,, \n"), "red dress")
        self.assertEqual(clean_part(",\t,"), "")
        self.assertEqual(clean_part(""), "")

    def test_interior_text_untouched(self):
        text = "(red dress:1.2),  \\(logo\\)\nembedding:foo ,, bar"
        self.assertEqual(clean_part(text), text)

    def test_non_string_names_field(self):
        with self.assertRaises(ValueError) as ctx:
            clean_part(["a"], "scene")
        self.assertEqual(str(ctx.exception), "scene: expected text, got list.")


class ComposeTests(unittest.TestCase):
    NONE = QUALITY_PRESETS["None"]

    def test_full_positive_order_end_preset(self):
        result = compose_positive("woman, ", " beach ", ",film photo", QUALITY_PRESETS["Photo"])
        self.assertIsInstance(result, ComposedPrompt)
        self.assertEqual(
            result.text,
            "woman, beach, film photo, " + QUALITY_PRESETS["Photo"].text,
        )
        self.assertEqual(
            [field for field, _ in result.parts],
            ["prompt", "scene", "style", "quality_preset"],
        )

    def test_start_preset_goes_first(self):
        result = compose_positive("woman", "", "", QUALITY_PRESETS["Pony"])
        self.assertEqual(result.text, QUALITY_PRESETS["Pony"].text + ", woman")
        self.assertEqual([f for f, _ in result.parts], ["quality_preset", "prompt"])

    def test_empty_parts_dropped_no_double_commas(self):
        result = compose_positive(" , ", "beach", "  ", self.NONE)
        self.assertEqual(result.text, "beach")
        self.assertEqual(result.parts, (("scene", "beach"),))
        self.assertNotIn(", ,", compose_positive("a,", ",", ",b", self.NONE).text)

    def test_everything_empty(self):
        result = compose_positive("", "", "", self.NONE)
        self.assertEqual(result.text, "")
        self.assertEqual(result.parts, ())

    def test_interior_syntax_preserved(self):
        prompt = "(red dress:1.2)\nembedding:goodhands, \\(text\\)"
        result = compose_positive(prompt, "", "", self.NONE)
        self.assertEqual(result.text, prompt)

    def test_no_dedup(self):
        result = compose_positive("photo", "photo", "photo", self.NONE)
        self.assertEqual(result.text, "photo, photo, photo")

    def test_negative_end_and_start(self):
        standard = NEGATIVE_PRESETS["Standard"]
        self.assertEqual(
            compose_negative("hats", standard).text, "hats" + PART_SEPARATOR + standard.text
        )
        pony = NEGATIVE_PRESETS["Pony"]
        result = compose_negative("hats", pony)
        self.assertEqual(result.text, pony.text + PART_SEPARATOR + "hats")
        self.assertEqual([f for f, _ in result.parts], ["negative_preset", "negative_prompt"])

    def test_negative_empty(self):
        result = compose_negative("  ", NEGATIVE_PRESETS["None"])
        self.assertEqual(result.text, "")
        self.assertEqual(result.parts, ())

    def test_non_string_part_names_field(self):
        with self.assertRaises(ValueError) as ctx:
            compose_positive("a", "b", 3, self.NONE)
        self.assertIn("style", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            compose_negative(None, NEGATIVE_PRESETS["None"])
        self.assertIn("negative_prompt", str(ctx.exception))


class ParenTests(unittest.TestCase):
    def test_balanced_and_plain(self):
        for text in ("", "red dress", "(red:1.2)", "((a) (b:0.8)) c", "a (b (c:1.3) d) e"):
            with self.subTest(text=text):
                self.assertIsNone(find_unbalanced_parens(text))

    def test_escaped_parens_ignored(self):
        self.assertIsNone(find_unbalanced_parens("logo \\(brand\\)"))
        self.assertIsNone(find_unbalanced_parens("smile \\)"))
        self.assertIsNone(find_unbalanced_parens("(a \\) b:1.1)"))

    def test_stray_close(self):
        self.assertEqual(find_unbalanced_parens("smile :) (red:1.2)"), "stray ')' at position 7")
        self.assertEqual(find_unbalanced_parens("(a)) b"), "stray ')' at position 3")

    def test_unclosed_open(self):
        self.assertEqual(find_unbalanced_parens("a (b (c) d"), "unclosed '(' at position 2")
        self.assertEqual(find_unbalanced_parens("tail \\)("), "unclosed '(' at position 7")

    def test_backslash_before_non_paren_is_not_escape(self):
        self.assertEqual(find_unbalanced_parens("a\\b )"), "stray ')' at position 4")


def _words_per_chunk(limit):
    """Fake chunk counter: ``limit`` comma/space-separated words per chunk."""

    def count(text):
        words = [w for w in text.replace(",", " ").split() if w]
        return max(1, -(-len(words) // limit))

    return count


class SpillReportTests(unittest.TestCase):
    def test_single_chunk_reports_nothing(self):
        parts = compose_positive("a b c", "d", "e", QUALITY_PRESETS["None"]).parts
        self.assertEqual(spill_report(parts, _words_per_chunk(10)), [])

    def test_reports_fields_starting_after_chunk_one(self):
        prompt = " ".join(f"w{i}" for i in range(9))  # 9 words
        parts = compose_positive(prompt, "beach sand", "film photo", QUALITY_PRESETS["Photo"]).parts
        # chunk 1 holds 10 words: prompt (9) + "beach"; scene starts in chunk 1.
        self.assertEqual(
            spill_report(parts, _words_per_chunk(10)), ["style", "quality_preset"]
        )

    def test_part_starting_exactly_at_boundary(self):
        prompt = " ".join(f"w{i}" for i in range(10))  # fills chunk 1 exactly
        parts = compose_positive(prompt, "beach", "", QUALITY_PRESETS["None"]).parts
        self.assertEqual(spill_report(parts, _words_per_chunk(10)), ["scene"])

    def test_first_part_never_reported(self):
        prompt = " ".join(f"w{i}" for i in range(30))
        parts = compose_positive(prompt, "", "", QUALITY_PRESETS["None"]).parts
        self.assertEqual(spill_report(parts, _words_per_chunk(10)), [])

    def test_probe_uses_first_word_without_weight_syntax(self):
        seen = []

        def count(text):
            seen.append(text)
            return 1

        parts = (("prompt", "a"), ("style", "(film photo:1.2), grain"))
        self.assertEqual(spill_report(parts, count), [])
        self.assertEqual(seen, ["a, film"])

    def test_start_preset_is_checked_like_any_part(self):
        prompt = " ".join(f"w{i}" for i in range(12))
        parts = compose_negative(prompt, NEGATIVE_PRESETS["Pony"]).parts
        # Pony negative goes first, so the user's text is the part that can spill.
        self.assertEqual(spill_report(parts, _words_per_chunk(10)), [])
        parts = compose_negative(prompt, NEGATIVE_PRESETS["Standard"]).parts
        self.assertEqual(spill_report(parts, _words_per_chunk(10)), ["negative_preset"])


def _custom(**overrides):
    payload = {
        "size_conditioning": SIZE_CUSTOM,
        "original_width": 1664,
        "original_height": 2432,
        "crop_left": 8,
        "crop_top": 16,
        "target_width": 832,
        "target_height": 1216,
    }
    payload.update(overrides)
    return payload


class BuildSizeCondTests(unittest.TestCase):
    def test_options(self):
        self.assertEqual(SIZE_OPTIONS, ("Auto (match latent)", "Custom"))
        self.assertEqual(
            [field[0] for field in CUSTOM_SIZE_FIELDS],
            ["original_width", "original_height", "crop_left", "crop_top", "target_width", "target_height"],
        )

    def test_auto_is_empty_and_new_each_call(self):
        first = build_size_cond({"size_conditioning": SIZE_AUTO})
        second = build_size_cond(SIZE_AUTO)
        self.assertEqual(first, {})
        self.assertEqual(second, {})
        self.assertIsNot(first, second)

    def test_custom_maps_to_core_keys(self):
        self.assertEqual(
            build_size_cond(_custom()),
            {
                "width": 1664,
                "height": 2432,
                "crop_w": 8,
                "crop_h": 16,
                "target_width": 832,
                "target_height": 1216,
            },
        )

    def test_custom_new_dict_each_call(self):
        payload = _custom()
        self.assertIsNot(build_size_cond(payload), build_size_cond(payload))

    def test_custom_string_uses_defaults(self):
        self.assertEqual(
            build_size_cond(SIZE_CUSTOM),
            {"width": 1024, "height": 1024, "crop_w": 0, "crop_h": 0, "target_width": 1024, "target_height": 1024},
        )

    def test_custom_range_edges(self):
        result = build_size_cond(
            _custom(original_width=MAX_RESOLUTION, original_height=MIN_RESOLUTION, crop_left=0, crop_top=0,
                    target_width=MIN_RESOLUTION, target_height=MAX_RESOLUTION)
        )
        self.assertEqual(result["width"], MAX_RESOLUTION)
        self.assertEqual(result["height"], MIN_RESOLUTION)

    def test_rejects_bad_values_naming_field(self):
        cases = {
            "original_width": True,
            "original_height": 1024.0,
            "crop_left": -8,
            "crop_top": "0",
            "target_width": MIN_RESOLUTION - 8,
            "target_height": MAX_RESOLUTION + 8,
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as ctx:
                    build_size_cond(_custom(**{field: value}))
                self.assertIn(field, str(ctx.exception))

    def test_crop_must_be_inside_original(self):
        with self.assertRaises(ValueError) as ctx:
            build_size_cond(_custom(original_width=1024, crop_left=1024))
        self.assertEqual(
            str(ctx.exception), "crop_left (1024) must be smaller than original_width (1024)."
        )
        with self.assertRaises(ValueError) as ctx:
            build_size_cond(_custom(original_height=512, crop_top=600))
        self.assertIn("crop_top", str(ctx.exception))

    def test_unknown_option(self):
        for value in ("Bias", {"size_conditioning": "Bias"}, {}):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as ctx:
                    build_size_cond(value)
                self.assertIn("Auto (match latent), Custom", str(ctx.exception))

    def test_wrong_type(self):
        with self.assertRaises(ValueError) as ctx:
            build_size_cond(None)
        self.assertIn("size_conditioning", str(ctx.exception))


class CorePurityTests(unittest.TestCase):
    def test_core_module_imports_no_comfyui(self):
        import ast
        from pathlib import Path

        source = Path(__file__).resolve().parent.parent / "core" / "sdxl_prompt.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add("." * node.level + (node.module or ""))
        self.assertEqual(
            imported, {"__future__", "re", "dataclasses", "typing", ".sdxl_ksampler"}
        )


if __name__ == "__main__":
    unittest.main()
