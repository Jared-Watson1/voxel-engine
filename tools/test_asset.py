"""Tests of tools/asset and tools/asset_export.js on the drawing in tools/test_asset. What the engine
reads from it is tested in crates/vx_engine/src/ship/art/tests.rs.

Run: python3 -m unittest tools/test_asset.py
"""

import contextlib
import io
import json
import shutil
import sys
import tempfile
import time
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
KEPT = HERE / "test_asset"
sys.dont_write_bytecode = True
asset = SourceFileLoader("asset", str(HERE / "asset")).load_module()


class AssetTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.drawings, self.models = self.root / "drawings", self.root / "models"
        self.drawings.mkdir()
        shutil.copy(KEPT / "box.js", self.drawings)
        for name, value in (("MODELS", self.models), ("ROOT", self.root), ("VAULTS", [])):
            p = mock.patch.object(asset, name, value)
            p.start()
            self.addCleanup(p.stop)

    def run_asset(self, *args):
        """Exit code and what it printed."""
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["asset", "--mockups", str(self.drawings), *args]), \
                contextlib.redirect_stdout(out):
            code = asset.main()
        return code, out.getvalue()

    def new(self, name="box", make="BOX.build()", *more):
        return self.run_asset("new", name, "--files", "box.js", "--make", make, *more)

    def draw(self, text, make="MINE()", **more):
        """What the export of a drawing of these lines gives, or its error."""
        (self.drawings / "mine.js").write_text(text)
        return self.export({"files": ["box.js", "mine.js"], "make": make, **more})

    def export(self, recipe):
        try:
            return asset.export(json.dumps(recipe), self.drawings, self.root)
        except asset.Failed as e:
            return str(e)

    def test_new_gives_the_bytes_that_the_engine_is_tested_with(self):
        self.assertEqual(self.new()[0], 0)
        for f in ("recipe.json", "art.vxm"):
            self.assertEqual((self.models / "box" / f).read_bytes(), (KEPT / "box" / f).read_bytes(), f)

    def test_a_build_is_the_same_twice(self):
        self.new()
        art = self.models / "box/art.vxm"
        first = art.read_bytes()
        art.unlink()
        self.assertEqual(self.run_asset("build", "--all")[0], 0)
        self.assertEqual(art.read_bytes(), first)

    def test_list_tells_when_the_drawing_or_the_recipe_changed(self):
        self.new()
        self.assertIn("up to date", self.run_asset("list")[1])
        drawing = self.drawings / "box.js"
        drawing.write_text(drawing.read_text() + "\n")
        self.assertIn("drawing changed", self.run_asset("list")[1])
        self.run_asset("build", "box")
        self.assertIn("up to date", self.run_asset("list")[1])
        recipe = self.models / "box/recipe.json"
        recipe.write_text(recipe.read_text() + "\n")
        self.assertIn("drawing changed", self.run_asset("list")[1])

    def test_a_mistake_leaves_nothing_behind_and_the_old_art_alone(self):
        code, said = self.new("bad", "BOX.biuld()")
        self.assertEqual(code, 1)
        self.assertIn("BOX.biuld is not a function", said)
        self.assertFalse((self.models / "bad").exists())
        self.new()
        art = self.models / "box/art.vxm"
        before = art.read_bytes()
        (self.drawings / "box.js").write_text("const BOX = {")
        code, said = self.run_asset("build", "box")
        self.assertEqual(code, 1)
        self.assertIn("box.js, line 1", said)
        self.assertEqual(art.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in art.parent.iterdir()), ["art.vxm", "recipe.json"])

    def test_one_bad_asset_does_not_stop_the_others(self):
        self.new("a")
        self.new("b")
        (self.models / "a/recipe.json").write_text("{")
        art = self.models / "b/art.vxm"
        art.unlink()
        code, said = self.run_asset("build", "--all")
        self.assertEqual(code, 1)
        self.assertIn("recipe.json, line 1", said)
        self.assertTrue(art.exists())

    def test_errors_say_where_and_what_to_do(self):
        for text, words, *more in (
            ("const MINE = () => ELSEWHERE.x();", ["mine.js, line 1", "No file in"]),
            ("\nconst MINE = () => null.x;", ["mine.js, line 2"]),
            ("const MINE = () => 5;", ["It gave 5"]),
            ("const MINE = async () => THINGS.crate();", ["promise"]),
            ("const BOX = 1;", ["box.js and mine.js define the same name"]),
            ("const MINE = () => { const g = new Grid(300, 1, 1); for (let i = 0; i < 300; i++) "
             "g.a[i] = g.id('#' + (i * 7 + 4096).toString(16).padStart(6, '0')); return g; }", ["300 colours", "255"]),
            ("const MINE = () => ({ ...BOX.build(), props: [{ g: THINGS.crate(), name: 'lid', at: [0, NaN, 0] }] });",
             ['Part "lid"', "three numbers"]),
            ("const MINE = () => ({ ...BOX.build(), inner: new Uint8Array(3) });", ['"inner"', "one per cell"]),
            ("const MINE = () => ({ ...BOX.build(), lamps: [{ p: [0, 0, 0] }] });", ["lamps[0]"]),
            ("const MINE = () => ({ ...BOX.build(), out: { g: new Grid(1, 1, 1), lamps: [{ r: 1 }] } });", ["out.lamps[0]"]),
            ("const MINE = () => [{ g: THINGS.crate(), name: 'near' }, { g: THINGS.crate(), name: 'far', at: [700, 700, 700] }, "
             "{ g: THINGS.crate(), name: 'beside', at: [2, 0, 0] }];", ['Part "far" lies too far', "(700, 700, 700)", '"at"']),
            ("const MINE = () => ({ ...BOX.build(), props: [{ g: THINGS.crate(), name: 'lost', at: [3000, 3000, 3000] }] });",
             ['Part "lost" lies too far']),
            ("const MINE = () => [0, 700, 1400].map(v => ({ g: THINGS.crate(), at: [v, v, v] }));", ["too large", "Split it"]),
            ("const MINE = () => { const g = new Grid(1, 1, 1); g.a[0] = g.id('#112233', { g: 1, al: 'x' }); return g; };",
             ["The part", "al: x", "0 (clear) to 255"]),
            ("const MINE = () => ({ g: THINGS.crate(), s: 1e-5 });", ['Part "crate"', "0.002 to 4 m"]),
        ):
            got = self.draw(text, **(more[0] if more else {}))
            for word in words:
                self.assertIn(word, got, text)
        (self.drawings / "later.js").write_text("const ELSEWHERE = 1;")
        self.assertIn("later.js defines ELSEWHERE: add it", self.draw("const MINE = () => ELSEWHERE.x();"))
        self.assertIn("nope.js is not in", self.export({"files": ["nope.js"], "make": "1"}))
        self.assertIn('"mkae" is not known', self.export({"files": ["box.js"], "make": "1", "mkae": 1}))

    def test_a_drawing_may_touch_the_page_and_the_canvas(self):
        got = self.draw("const ctx = document.getElementById('c')?.getContext('2d');\n"
                        "const tex = document.createElement('canvas').getContext('2d'); tex.fillRect(0, 0, 1, 1);\n"
                        "requestAnimationFrame(() => {}); window.addEventListener('resize', () => {});\n"
                        "const MINE = () => THINGS.crate();")
        self.assertEqual([p["name"] for p in got["parts"]], ["crate"])

    def test_room_numbers_and_plain_arrays_mark_rooms(self):
        self.draw("const MINE = f => { const b = BOX.build(); return { ...b, inner: f(b.inner) }; };")
        arts = []
        for i, f in enumerate(("v => v", "v => v.map((c, i) => c * (1 + i % 2))", "v => Array.from(v)")):
            out = self.root / f"{i}.vxm"
            recipe = json.dumps({"files": ["box.js", "mine.js"], "make": f"MINE({f})"})
            asset.export(recipe, self.drawings, self.root, out)
            # Past the hash of the recipe, which differs.
            arts.append(out.read_bytes()[len(asset.MAGIC) + 33:])
        self.assertEqual(arts[0], arts[1])
        self.assertEqual(arts[0], arts[2])

    def test_names_that_look_numbered_do_not_clash(self):
        text = "const MINE = () => ['panel', 'panel', 'panel 2', 'panel'].map(name => ({ g: THINGS.crate(), name }));"
        self.assertEqual([p["name"] for p in self.draw(text)["parts"]], ["panel", "panel 2", "panel 2 2", "panel 3"])
        clash = self.export({"files": ["box.js"], "make": "BOX.build()",
                             "take": [{"name": "crate", "cells": [-4, 0, 1, -4, 1, 1]}]})
        self.assertIn('"take": there is a part "crate" already', clash)

    def test_a_key_that_does_nothing_is_told(self):
        notes = self.draw("const MINE = () => [{ g: THINGS.crate(), ry: 90, colour: 'red' }];")["notes"]
        self.assertIn('Part "crate": "ry" is not known', notes[0])
        self.assertIn("KIT.turn", notes[0])
        self.assertIn('"colour" is not known', notes[1])
        self.assertNotIn("KIT.turn", notes[1])

    def test_page_code_that_fails_later_does_no_harm(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            got = self.draw("Promise.reject(new Error('no picture')); const MINE = () => THINGS.crate();")
        self.assertEqual(len(got["parts"]), 1)
        self.assertIn("no picture", out.getvalue())
        self.assertNotIn("asset_export.js", out.getvalue())

    def test_a_broken_recipe_never_ends_in_a_traceback(self):
        self.new()
        recipe = self.models / "box/recipe.json"
        for data in (b'{"files": null, "make": "1"}', b'{"files": ["box.js", 5], "make": "1"}', b'{"files": ["b\xc3', b"[]"):
            recipe.write_bytes(data)
            code, said = self.run_asset("list")
            self.assertEqual(code, 0)
            self.assertIn("recipe.json", said)
            self.assertEqual(self.run_asset("build", "box")[0], 1)
            with mock.patch.object(time, "sleep", side_effect=[None, None, KeyboardInterrupt]), \
                    mock.patch.object(asset, "VIEWER", self.root / "none"):
                self.assertEqual(self.run_asset("show", "box", "--watch")[0], 130)

    def test_random_drawings_say_so_and_stay_the_same(self):
        text = "const MINE = () => { const g = THINGS.crate(); g.a[Math.floor(Math.random() * 64)] = 0; return g; };"
        self.assertIn("Math.random", self.draw(text)["notes"][0])
        (self.drawings / "box/").mkdir(exist_ok=True)
        recipe = json.dumps({"files": ["box.js", "mine.js"], "make": "MINE()"})
        arts = []
        for i in range(2):
            asset.export(recipe, self.drawings, self.root, self.root / f"{i}.vxm")
            arts.append((self.root / f"{i}.vxm").read_bytes())
        self.assertEqual(*arts)

    def test_recipes_take_drop_and_replace_parts(self):
        base = {"files": ["box.js"], "make": "BOX.build()"}
        names = lambda **more: [(p["name"], p["group"]) for p in self.export({**base, **more})["parts"]]
        lean = ("panel", "lean")
        self.assertEqual(names(), [("crate", ""), ("leaf", "door"), lean])
        self.assertEqual(names(drop=["door"]), [("crate", ""), lean])
        self.assertEqual(names(drop=["cr*"]), [("leaf", "door"), lean])
        self.assertEqual(names(states={"open": "BOX.build({open:true})"},
                               take=[{"name": "aside", "state": "open", "part": "door"}])[-1], ("aside", "aside"))
        self.assertEqual(names(take=[{"name": "pane", "cells": [-1, 2, 0, 0, 2, 0]}])[-1], ("pane", "pane"))
        smaller = self.export({**base, "replace": {"crate": "{g: THINGS.crate(), s: 0.125}"}})["parts"][0]
        self.assertEqual(smaller["size"], [1 / 16] * 3)
        for more, word in (({"drop": ["lid"]}, "There are: crate, leaf, door, panel, lean"),
                           ({"take": [{"name": "x", "cells": [0, 0, 5, 1, 1, 6]}]}, "empty there"),
                           ({"take": [{"name": "x", "state": "up", "part": "door"}]}, 'no state "up"')):
            self.assertIn(word, self.export({**base, **more}))

    def test_a_group_lies_as_its_matrix_says(self):
        text = ("const MINE = m => ({ ...BOX.build(), groups: { lean: m }, "
                "props: [{ g: THINGS.crate(), at: [1, 0, 0], grp: 'lean' }] });")
        # A quarter turn about y takes x to -z. The origin is the middle of the hull's floor, (4.5, 0, 5).
        got = self.draw(text, "MINE([0,0,-1,0, 0,1,0,0, 1,0,0,0, 4.5,1,5,1])")
        self.assertEqual((got["parts"][0]["at"], got["notes"]), ([0, 1, -1], []))
        for matrix, word in (("[1, 0]", "16 numbers"),
                             ("[2,0,0,0, 0,2,0,0, 0,0,2,0, 0,0,0,1]", "cannot be scaled"),
                             ("[-1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]", "mirrored")):
            self.assertIn(word, self.draw(text, f"MINE({matrix})"))
        idle = self.draw("const MINE = () => ({ ...BOX.build(), props: [] });")
        self.assertIn('groups["lean"] turns nothing', idle["notes"][0])

    def test_a_shell_is_only_seen_and_may_be_larger_than_the_ships_lattice(self):
        text = ("const MINE = (more = {}) => ({ ...BOX.build(), "
                "props: [{ g: THINGS.crate(), s: 4, at: [5000, 5000, 5000], ...more }] });")
        self.assertIn("cells", self.draw(text))
        got = self.draw(text, "MINE({ shell: true })")
        self.assertEqual(got["parts"][0]["solid"], False)
        self.assertIn("cannot move", self.draw(text, "MINE({ shell: true, grp: 'door' })"))

    def test_a_file_beside_the_recipe_counts_as_a_drawing(self):
        self.new()
        folder = self.models / "box"
        (folder / "plain.js").write_text("const PLAIN = { lid() { const g = new Grid(1, 1, 1); g.a[0] = g.id('#010203'); return g; } };")
        recipe = json.loads((folder / "recipe.json").read_text())
        recipe |= {"files": ["box.js", "./plain.js"], "replace": {"crate": "PLAIN.lid()"}}
        (folder / "recipe.json").write_text(json.dumps(recipe))
        self.assertEqual(self.run_asset("build", "box")[0], 0)
        self.assertIn("up to date", self.run_asset("list")[1])
        (folder / "plain.js").write_text("const PLAIN = {\n lid: () => null.x };")
        self.assertIn("drawing changed", self.run_asset("list")[1])
        self.assertIn("plain.js, line 2", self.run_asset("build", "box")[1])
        (folder / "plain.js").unlink()
        self.assertIn("./plain.js is not beside the recipe", self.run_asset("build", "box")[1])

    def test_calm_joins_colours_that_are_close(self):
        text = ("const MINE = () => { const g = new Grid(2, 1, 1); g.a[0] = g.id('#808080'); "
                "g.a[1] = g.id('#8a8080'); return g; };")
        self.draw(text)
        sizes = [self.export({"files": ["box.js", "mine.js"], "make": "MINE()", **more})["bytes"]
                 for more in ({}, {"calm": {"*": 5}}, {"calm": {"*": 11}})]
        self.assertEqual(sizes[0], sizes[1])
        self.assertLess(sizes[2], sizes[1])

    def test_watch_builds_on_a_save_and_outlives_a_mistake(self):
        self.new()
        art, drawing = self.models / "box/art.vxm", self.drawings / "box.js"
        good, text = art.read_bytes(), drawing.read_text()
        steps = iter([lambda: drawing.write_text("const BOX = {"),
                      lambda: drawing.write_text(text.replace("#7a5c33", "#7a5c34"))])
        looks = 0

        def sleep(_):
            nonlocal looks
            looks += 1
            if looks % 4 == 1:
                step = next(steps, None)
                if step is None:
                    raise KeyboardInterrupt
                step()

        with mock.patch.object(time, "sleep", sleep), \
                mock.patch.object(asset, "VIEWER", self.root / "none"):
            code, said = self.run_asset("show", "box", "--watch")
        self.assertEqual(code, 130)
        self.assertIn("the viewer is not there yet", said)
        self.assertIn("the last good one stays", said)
        self.assertNotEqual(art.read_bytes(), good)
        self.assertEqual(len(art.read_bytes()), len(good))


if __name__ == "__main__":
    unittest.main()
