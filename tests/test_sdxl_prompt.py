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
    resolve_preset,
)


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


if __name__ == "__main__":
    unittest.main()
