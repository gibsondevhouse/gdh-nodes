"""Unit tests for the GDH SDXL Prompt core helpers."""

import unittest

from helpers import load_gdh_package

load_gdh_package()

from gdh_nodes.core.sdxl_prompt import (  # noqa: E402
    DEFAULT_NEGATIVE_PRESET,
    DEFAULT_QUALITY_PRESET,
    NEGATIVE_PRESETS,
    NO_PRESET,
    PRESET_ALIASES,
    QUALITY_PRESETS,
    PromptPreset,
    canonical_preset_name,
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


if __name__ == "__main__":
    unittest.main()
