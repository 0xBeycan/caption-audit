"""Every check is exercised against a synthetic fixture that deliberately
contains one of each defect. stdlib only - run with `python -m unittest`."""

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

from caption_audit.checks import check_distribution, check_redundancy
from caption_audit.cli import main
from caption_audit.constants import SEV_CRITICAL, SEV_EXPECTED, SEV_INTENDED
from caption_audit.loader import scan_dir
from caption_audit.text import levenshtein, ngrams_of, segments, tokenize

TRIGGER = "sksperson"

# 'soft paper texture' is in every non-empty caption -> fused adjective phrase
BROKEN = [
    "sksperson, standing in a doorway, soft paper texture, warm light",
    "sksperson, sitting on a stool, soft paper texture, cold light",
    "sksperson, walking down a street, soft paper texture, overcast",
    "sksperson, leaning on a wall, soft paper texture, neon light",
    "sksperson, holding a cup, soft paper texture, kitchen background",
    "sksperson, looking away, soft paper texture, forest background",
    "sksperson, close-up portrait, soft paper texture, studio background",
    "sksperson, full body shot, soft paper texture, beach background",
    "sksperson, seated at a table, soft paper texture, cafe background",  # duplicate pair
    "sksperson, seated at a table, soft paper texture, cafe background",
    "sksperson, riding a bicycle, soft paper texture, park background, sunny",  # near-dup
    "sksperson, riding a bicycle, soft paper texture, park background",
    "sksperso, crouching low, soft paper texture, garage background",  # trigger typo
    "   ",  # empty caption
]

CLEAN = [
    "sks1 in a garden, red coat, morning light",
    "sks1 on a boat, blue sweater, dusk",
    "sks1 near a wall, green jacket, harsh noon sun",
    "sks1 at a desk, yellow shirt, lamp glow",
    "sks1 by a lake, black raincoat, fog",
    "sks1 inside a train, white blouse, window light",
]

# trigger and class word declared and actually written, as a bigram in every
# caption: the shape a correctly declared run has
CLASSED = [
    "qvx7t woman, standing in a doorway, warm light",
    "qvx7t woman, sitting on a stool, cold light",
    "qvx7t woman, walking down a street, overcast sky",
    "qvx7t woman, holding a cup, kitchen background",
]

# the same set with the class word declared on the command line but never
# written into a caption - the case that used to report nothing at all
UNCLASSED = [c.replace("qvx7t woman", "qvx7t") for c in CLASSED]

# multi-token class word, present as a phrase in three captions of four
PHRASED = ([c.replace("qvx7t woman", "qvx7t young woman") for c in CLASSED[:3]]
           + [CLASSED[3]])

# every caption is the trigger and nothing else: a captioning style, not a defect
BARE = ["qvx7t"] * 5

# flowing prose rather than a tag list, the way a captioner writes them.
# 'wearing' is in 4 of 5 and 'toward' in 2 of 5, and neither names an attribute
# of its own - the garment behind 'wearing' is different every time
RELATIONAL = [
    "qvx7t woman leans into the window light wearing a linen blouse and looks "
    "past the camera.",
    "qvx7t woman walks toward the bridge wearing a heavy wool coat while the "
    "fog thins out.",
    "qvx7t woman sits at a cluttered desk wearing round glasses and reads "
    "without looking up.",
    "qvx7t woman leans toward the railing wearing a striped shirt as the "
    "harbour blurs behind her.",
    "qvx7t woman laughs at something off frame near a crowded market stall in "
    "bright noon sun.",
]

# the same set with one garment worn in every image: the connector is still not
# the finding, but the thing it introduces has become one
SAME_GARMENT = [c.replace("a linen blouse", "a red scarf")
                 .replace("a heavy wool coat", "a red scarf")
                 .replace("round glasses", "a red scarf")
                 .replace("a striped shirt", "a red scarf") for c in RELATIONAL]

PNG = b"\x89PNG\r\n\x1a\n"


def build(directory, captions, *, orphan_image=False, latin1=False):
    os.makedirs(directory, exist_ok=True)
    for i, text in enumerate(captions, 1):
        stem = "img_%03d" % i
        with open(os.path.join(directory, stem + ".txt"), "w", encoding="utf-8") as fh:
            fh.write(text)
        with open(os.path.join(directory, stem + ".png"), "wb") as fh:
            fh.write(PNG)
    if orphan_image:
        with open(os.path.join(directory, "img_099.png"), "wb") as fh:
            fh.write(PNG)
    if latin1:
        with open(os.path.join(directory, "img_100.txt"), "wb") as fh:
            fh.write("sksperson, wearing a caf\xe9 jacket, soft paper texture".encode("latin-1"))
        with open(os.path.join(directory, "img_100.png"), "wb") as fh:
            fh.write(PNG)
    return directory


def run_cli(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = main(list(argv))
    return code, buf.getvalue()


class TextTests(unittest.TestCase):
    def test_tokenize_strips_punctuation_and_case(self):
        self.assertEqual(tokenize("A Close-up, PORTRAIT."), ["a", "close-up", "portrait"])

    def test_segments_split_on_commas_and_sentences(self):
        self.assertEqual(
            segments("long straight hair, black top. Standing outside."),
            ["long straight hair", "black top", "standing outside"],
        )

    def test_ngrams_never_straddle_a_segment(self):
        segs = [["red", "scarf"], ["wearing", "a", "coat"]]
        self.assertNotIn("scarf wearing", ngrams_of(segs, 2))

    def test_levenshtein_cutoff(self):
        self.assertEqual(levenshtein("sksperso", "sksperson"), 1)
        self.assertGreater(levenshtein("banana", "sksperson"), 2)


class RecursivePairingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def put(self, name, text=None):
        path = os.path.join(self.tmp, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(PNG if text is None else text.encode("utf-8"))
        return path

    def test_reused_numbers_do_not_change_word_frequencies(self):
        for folder, color in [("a", "red"), ("b", "blue")]:
            self.put(folder + "/001.txt", "qvtls1, " + color)
            self.put(folder + "/001.png")
        code, out = run_cli(self.tmp, "--recursive", "--trigger", "qvtls1", "--format", "json")
        report = json.loads(out)
        self.assertEqual(report["pairing"]["captions"], 2)
        self.assertEqual(report["pairing"]["images"], 2)
        self.assertEqual(code, 0)
        self.assertEqual({r["term"]: r["df_ratio"] for r in report["df"]["primary"]},
                         {"red": 0.5, "blue": 0.5})

    def test_unmatched_files_are_identified_by_folder(self):
        self.put("a/001.txt", "qvtls1, red")
        self.put("b/001.PNG")
        self.put("a/002.txt", "qvtls1, yellow")
        self.put("a/002.png")
        self.put("b/003.txt", "qvtls1, green")
        self.put("b/003.png")
        args = [self.tmp, "--recursive", "--trigger", "qvtls1", "--format"]
        code, out = run_cli(*args, "json")
        self.assertEqual(code, 1)
        pairs = json.loads(out)["pairing"]
        self.assertEqual(pairs["images_without_caption"], [["b/001", "b/001.PNG"]])
        self.assertEqual(pairs["captions_without_image"], ["a/001"])
        for fmt in ("md", "term"):
            _, out = run_cli(*args, fmt)
            self.assertIn("b/001.PNG", out)
            self.assertIn("a/001", out)

    def test_separate_roots_and_local_image_priority(self):
        self.put("labels/a/001.txt", "qvtls1, red")
        self.put("labels/b/001.txt", "qvtls1, blue")
        local = self.put("labels/a/001.jpg")
        self.put("images/a/001.png")
        remote = self.put("images/b/001.webp")
        captions, images, orphans = scan_dir(
            os.path.join(self.tmp, "labels"), os.path.join(self.tmp, "images"), recursive=True)
        self.assertEqual(images, {"a/001": local, "b/001": remote})
        self.assertEqual([c.image_path for c in captions], [local, remote])
        self.assertFalse(orphans)

    def test_nested_image_root_is_only_scanned_once(self):
        self.put("set/001.txt", "qvtls1, red")
        image = self.put("images/set/001.png")
        captions, images, orphans = scan_dir(
            self.tmp, os.path.join(self.tmp, "images"), recursive=True)
        self.assertEqual(images, {"set/001": image})
        self.assertEqual(captions[0].image_path, image)
        self.assertFalse(orphans)

    def test_flat_names_and_hidden_files(self):
        self.put("001.txt", "qvtls1, red")
        image = self.put("001.png")
        self.put("set/002.txt", "qvtls1, blue")
        self.put("set/002.png")
        self.put("set/.hidden.jpg")
        self.put(".cache/003.png")
        captions, images, orphans = scan_dir(self.tmp)
        self.assertEqual([c.stem for c in captions], ["001"])
        self.assertEqual(images, {"001": image})
        self.assertFalse(orphans)
        captions, images, orphans = scan_dir(self.tmp, recursive=True)
        self.assertEqual([c.stem for c in captions], ["001", "set/002"])
        self.assertFalse(orphans)


class RedundancyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_exact_and_near_duplicates(self):
        build(os.path.join(self.tmp, "d"), BROKEN)
        captions, _, _ = scan_dir(os.path.join(self.tmp, "d"))
        rep = check_redundancy(captions, 0.9)
        self.assertEqual(len(rep["exact"]), 1)
        self.assertEqual(sorted(rep["exact"][0]["files"]), ["img_009", "img_010"])
        self.assertTrue(any(p["jaccard"] >= 0.9 for p in rep["near"]))

    def test_distribution_reports_diversity(self):
        build(os.path.join(self.tmp, "c"), CLEAN)
        captions, _, _ = scan_dir(os.path.join(self.tmp, "c"))
        stats = check_distribution(captions)
        self.assertGreater(stats["type_token_ratio"], 0.5)
        self.assertEqual(stats["unique_tokens"], len({t for c in captions for t in c.tokens}))


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.broken = build(
            os.path.join(self.tmp, "broken"), BROKEN, orphan_image=True, latin1=True
        )
        self.clean = build(os.path.join(self.tmp, "clean"), CLEAN)

    def test_every_check_fires_on_the_fixture(self):
        code, out = run_cli("--dir", self.broken, "--trigger", TRIGGER, "--no-color")
        self.assertEqual(code, 1)
        self.assertIn("image(s) have no caption file", out)  # pairing: orphan image
        self.assertIn("empty or whitespace-only", out)  # pairing: empty caption
        self.assertIn("encoding problems", out)  # pairing: non-UTF8
        self.assertIn("missing from 2/15 captions", out)  # trigger coverage
        self.assertIn("sksperso (edit distance 1", out)  # trigger typo
        self.assertIn("soft paper texture", out)  # document frequency
        self.assertIn("byte-identical captions", out)  # redundancy: exact
        self.assertIn("near-duplicate caption pair", out)  # redundancy: near
        self.assertIn("FAIL", out)

    def test_clean_set_passes_with_exit_zero(self):
        code, out = run_cli("--dir", self.clean, "--trigger", "sks1", "--no-color")
        self.assertEqual(code, 0)
        self.assertIn("PASS", out)

    def test_fuse_moves_a_finding_out_of_the_exit_code(self):
        before, _ = run_cli("--dir", self.broken, "--trigger", TRIGGER, "--no-color")
        _, out = run_cli(
            "--dir", self.broken, "--trigger", TRIGGER, "--fuse", "soft paper texture",
            "--no-color",
        )
        self.assertEqual(before, 1)
        self.assertIn(SEV_INTENDED, out)
        self.assertNotIn("%s  soft paper texture" % SEV_CRITICAL, out)

    def test_trigger_is_inferred_when_not_given(self):
        code, out = run_cli("--dir", self.clean, "--no-color")
        self.assertEqual(code, 0)
        self.assertIn("[INFERRED]", out)
        self.assertIn("sks1", out)

    def test_json_is_machine_readable(self):
        _, out = run_cli("--dir", self.broken, "--trigger", TRIGGER, "--format", "json")
        data = json.loads(out)
        self.assertEqual(data["meta"]["tool"], "caption-audit")
        self.assertTrue(data["df"]["primary"])
        self.assertTrue(data["df"]["primary"][0]["files"])

    def test_markdown_renders(self):
        _, out = run_cli("--dir", self.broken, "--trigger", TRIGGER, "--format", "md")
        self.assertIn("# Caption audit", out)
        self.assertIn("| Severity | Term |", out)

    def test_compare_puts_sets_side_by_side(self):
        code, out = run_cli(
            "--compare", self.broken, self.clean, "--trigger", TRIGGER, "--no-color"
        )
        self.assertEqual(code, 1)  # one set has CRITICAL findings
        self.assertIn("SET SUMMARY", out)
        self.assertIn("DOCUMENT FREQUENCY BY SET", out)

    def test_thresholds_are_respected(self):
        code, _ = run_cli(
            "--dir", self.broken, "--trigger", TRIGGER, "--no-color",
            "--critical-threshold", "0.99", "--warn-threshold", "0.5",
        )
        # pairing and trigger findings are still CRITICAL, so still 1
        self.assertEqual(code, 1)

    def test_caption_only_directory_is_handled(self):
        only = os.path.join(self.tmp, "captions_only")
        os.makedirs(only)
        for i, text in enumerate(CLEAN, 1):
            with open(os.path.join(only, "c%d.txt" % i), "w", encoding="utf-8") as fh:
                fh.write(text)
        code, out = run_cli("--dir", only, "--trigger", "sks1", "--no-color")
        self.assertEqual(code, 0)
        self.assertIn("caption-only mode", out)

    def test_missing_directory_exits_two(self):
        with self.assertRaises(SystemExit):
            run_cli("--dir", os.path.join(self.tmp, "nope"), "--trigger", "x")

    def test_empty_directory_exits_two(self):
        empty = os.path.join(self.tmp, "empty")
        os.makedirs(empty)
        code, _ = run_cli("--dir", empty, "--trigger", "x")
        self.assertEqual(code, 2)


class DeclaredTermTests(unittest.TestCase):
    """A declared term used to reach the table only when its document frequency
    cleared the info threshold. A --class-word that was never written into the
    captions therefore produced no row, no warning and a clean PASS."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.classed = build(os.path.join(self.tmp, "classed"), CLASSED)
        self.unclassed = build(os.path.join(self.tmp, "unclassed"), UNCLASSED)

    def test_class_word_at_zero_is_visible_and_warns(self):
        code, out = run_cli("--dir", self.unclassed, "--trigger", "qvx7t",
                            "--class-word", "woman", "--no-color")
        self.assertEqual(code, 0)  # a WARNING never moves the gate
        self.assertIn("class woman   : 0.0% (0/4)", out)
        self.assertRegex(out, r"EXPECTED\s+woman\s+declared\s+0\s+0\.0%")
        self.assertIn("declared class word 'woman' appears in 0/4 captions", out)
        self.assertIn("drop --class-word woman", out)
        self.assertIn("PASS WITH WARNINGS", out)

    def test_class_word_at_full_coverage_is_expected_and_silent(self):
        code, out = run_cli("--dir", self.classed, "--trigger", "qvx7t",
                            "--class-word", "woman", "--no-color")
        self.assertEqual(code, 0)
        self.assertIn("class woman   : 100.0% (4/4)", out)
        self.assertRegex(out, r"EXPECTED\s+woman\s+unigram\s+4\s+100\.0%")
        self.assertNotIn("declared class word", out)
        self.assertIn("no critical findings", out)

    def test_trigger_plus_class_bigram_stays_expected(self):
        """LOCK-IN. The trigger+class bigram at 100% is the declared identity,
        not a fusion finding, and its fragments belong under it. This is
        correct today and must stay that way."""
        code, out = run_cli("--dir", self.classed, "--trigger", "qvx7t",
                            "--class-word", "woman", "--no-color")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"EXPECTED\s+qvx7t woman\s+segment\+bigram\s+4\s+100\.0%")
        self.assertIn("(part of 'qvx7t woman')", out)  # fragments subsumed
        _, js = run_cli("--dir", self.classed, "--trigger", "qvx7t",
                        "--class-word", "woman", "--format", "json")
        data = json.loads(js)
        self.assertEqual(data["summary"]["critical"], 0)
        self.assertFalse([r for r in data["df"]["primary"] if r["severity"] == SEV_CRITICAL])

    def test_fuse_term_at_zero_is_visible_as_intended(self):
        code, out = run_cli("--dir", self.classed, "--trigger", "qvx7t",
                            "--class-word", "woman", "--fuse", "red scarf", "--no-color")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"INTENDED\s+red scarf\s+declared\s+0\s+0\.0%")

    def test_multi_token_class_word_matches_at_phrase_level(self):
        d = build(os.path.join(self.tmp, "phrased"), PHRASED)
        # declared with capitals against lowercase captions, like the trigger
        code, out = run_cli("--dir", d, "--trigger", "qvx7t",
                            "--class-word", "Young Woman", "--no-color")
        self.assertEqual(code, 0)
        self.assertIn("75.0% (3/4)", out)
        self.assertRegex(out, r"EXPECTED\s+young woman\s+bigram\s+3\s+75\.0%")
        self.assertIn("appears in 3/4 captions", out)

    def test_declared_row_survives_max_rows(self):
        code, out = run_cli("--dir", self.unclassed, "--trigger", "qvx7t",
                            "--class-word", "woman", "--max-rows", "1", "--no-color")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"EXPECTED\s+woman\s+declared")

    def test_declared_terms_reach_json_and_markdown(self):
        _, js = run_cli("--dir", self.unclassed, "--trigger", "qvx7t",
                        "--class-word", "woman", "--fuse", "red scarf",
                        "--format", "json")
        data = json.loads(js)
        cov = data["trigger"]["class_word_coverage"]
        self.assertEqual([c["word"] for c in cov], ["woman"])
        self.assertEqual(cov[0]["coverage"], 0.0)
        self.assertEqual(cov[0]["missing_files"],
                         ["img_001", "img_002", "img_003", "img_004"])
        declared = {r["term"]: r for r in data["df"]["rows"] if r["declared"]}
        self.assertEqual(declared["woman"]["severity"], SEV_EXPECTED)
        self.assertEqual(declared["woman"]["df"], 0)
        self.assertEqual(declared["red scarf"]["severity"], SEV_INTENDED)

        _, md = run_cli("--dir", self.unclassed, "--trigger", "qvx7t",
                        "--class-word", "woman", "--format", "md")
        self.assertIn("- class word `woman` coverage: 0.0% (0/4)", md)
        self.assertIn("| EXPECTED | `woman` | declared | 0 | 0.0% |", md)


class RelationalWordTests(unittest.TestCase):
    """'wearing' at 80% is not a bias: there is no other word for it, and the
    thing that can actually be biased is the garment it introduces, which is
    measured on its own. Flagging the connector sent the reader looking for a
    caption fix that does not exist."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.d = build(os.path.join(self.tmp, "rel"), RELATIONAL)

    def cli(self, *extra):
        return run_cli("--dir", self.d, "--trigger", "qvx7t",
                       "--class-word", "woman", "--no-color", *extra)

    def test_relational_word_is_not_flagged_but_is_reported(self):
        code, out = self.cli()
        self.assertEqual(code, 0)
        self.assertIn("PASS", out)
        # no interpretation block, no exit-code weight - but the number is stated
        self.assertNotRegex(out, r"WARNING\s+wearing")
        self.assertIn("relational, so the bias would be in what follows", out)
        self.assertIn("wearing 80%", out)

    def test_prepositions_are_function_words(self):
        _, js = run_cli("--dir", self.d, "--trigger", "qvx7t",
                        "--class-word", "woman", "--format", "json")
        rows = {r["term"]: r for r in json.loads(js)["df"]["rows"]}
        self.assertFalse(rows["toward"]["flagged"])
        self.assertEqual(rows["toward"]["suppressed_reason"], "function word")
        self.assertEqual(rows["wearing"]["suppressed_reason"], "relational word")

    def test_no_stopwords_brings_them_back(self):
        _, out = self.cli("--no-stopwords")
        self.assertRegex(out, r"WARNING\s+wearing")
        self.assertNotIn("relational, so the bias", out)

    def test_the_object_behind_the_connector_is_still_measured(self):
        """The suppression must not swallow a real finding: a garment worn in
        every image is flagged, connector or not."""
        d = build(os.path.join(self.tmp, "same"), SAME_GARMENT)
        code, out = run_cli("--dir", d, "--trigger", "qvx7t",
                            "--class-word", "woman", "--no-color")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"WARNING\s+a red scarf")
        self.assertRegex(out, r"WARNING\s+red scarf")
        self.assertRegex(out, r"WARNING\s+scarf\s+unigram")


class BareTriggerTests(unittest.TestCase):
    """Captions that are only the trigger are a captioning style, not a defect:
    identical captions and a near-zero type-token ratio are what that style is,
    so they must not fail the pre-training gate."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.d = build(os.path.join(self.tmp, "bare"), BARE)

    def test_bare_trigger_set_passes(self):
        code, out = run_cli("--dir", self.d, "--trigger", "qvx7t", "--no-color")
        self.assertEqual(code, 0)
        self.assertIn("mode     : bare-trigger set", out)
        self.assertIn("[INFO] 1 group(s) of byte-identical captions", out)
        self.assertIn("identical by construction", out)
        self.assertIn("bare-trigger set: type-token ratio", out)
        self.assertNotIn("[CRITICAL]", out)
        self.assertIn("PASS", out)

    def test_declared_class_word_still_warns_in_a_bare_set(self):
        """The style explains the duplicates. It does not excuse a --class-word
        that was never written into the captions."""
        code, out = run_cli("--dir", self.d, "--trigger", "qvx7t",
                            "--class-word", "woman", "--no-color")
        self.assertEqual(code, 0)
        self.assertIn("declared class word 'woman' appears in 0/5 captions", out)
        self.assertIn("PASS WITH WARNINGS", out)

    def test_one_descriptive_caption_ends_the_exemption(self):
        """Half bare, half described is not a style - it is an unfinished set,
        and the identical half is a real finding again."""
        mixed = BARE + ["qvx7t, red coat, harsh noon sun"]
        d = build(os.path.join(self.tmp, "mixed"), mixed)
        code, out = run_cli("--dir", d, "--trigger", "qvx7t", "--no-color")
        self.assertEqual(code, 1)
        self.assertNotIn("bare-trigger set", out)
        self.assertIn("[CRITICAL] 1 group(s) of byte-identical captions", out)

    def test_bare_trigger_is_visible_in_json(self):
        _, js = run_cli("--dir", self.d, "--trigger", "qvx7t", "--format", "json")
        data = json.loads(js)
        self.assertTrue(data["meta"]["bare_trigger"])
        self.assertTrue(data["redundancy"]["bare_trigger"])
        self.assertEqual(data["summary"]["critical"], 0)


if __name__ == "__main__":
    sys.exit(not unittest.main(exit=False).result.wasSuccessful())
