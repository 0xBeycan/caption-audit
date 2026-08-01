"""Argument parsing and the audit pipeline."""

import argparse
import os
import sys

from .checks import (
    check_distribution,
    check_document_frequency,
    check_pairing,
    check_redundancy,
    check_trigger,
    infer_trigger,
    is_bare_trigger_set,
)
from .constants import CAPTION_EXT, SEV_CRITICAL, SEV_WARNING, VERSION
from .interpret import interpretation_for
from .loader import scan_dir
from .report import (
    Palette,
    render_compare,
    render_markdown,
    render_term_report,
    to_json,
)

HELP_DESCRIPTION = """\
caption-audit - find the tokens that are fused with your trigger word.

A token that appears in nearly every caption stops being a describable
attribute. The model cannot tell it apart from the trigger, so it bakes the
concept into the style itself and you can no longer prompt it in or out.
Uniform color cast, forced background texture and locked lighting all look
like training bugs and are usually this instead.

caption-audit measures DOCUMENT FREQUENCY - in how many captions a term appears at
least once, not how often it occurs - across single words, phrases and whole
comma segments, and reports what is fused before you spend a training run.
"""

HELP_EPILOG = """\
severity
  CRITICAL   df >= 85%   fused with the trigger, unpromptable at inference
  WARNING    df 60-85%   strong bias, will bleed into unrelated prompts
  INFO       df 35-60%   worth watching
  INTENDED   you declared it with --fuse; excluded from the exit code
  EXPECTED   the trigger or a --class-word; supposed to be everywhere

what is never flagged
  function and relational words. 'wearing' in 60% of captions is not a bias:
  there is no other word for it and every clothed subject is wearing something.
  What can be biased is the object it introduces, and that is measured on its
  own ('wearing sunglasses', 'sunglasses'). Such terms are listed as a footnote
  under the table; --no-stopwords puts them back in the flag list.

  a bare-trigger set - every caption is the trigger, plus any --class-word, and
  nothing else - is recognised as a style rather than a defect. Identical
  captions and a near-zero type-token ratio are what that style is, so they are
  reported as INFO instead of failing the run.

two causes, opposite fixes
  caption-audit reads captions, not images, so it cannot tell these apart and will
  not guess. For every flagged term it prints the question you have to answer
  by looking at the pictures:
    (a) the concept varies across the images but every caption mentions it
        anyway  ->  delete the word where it is not the point
    (b) the concept really is in every image  ->  deleting the word changes
        nothing, the model still learns it from pixels; collect contrast data

examples
  caption-audit                                   audit the current directory
  caption-audit ./dataset --trigger sks1
  caption-audit --dir captions --images-dir images --trigger sks1
  caption-audit --trigger sks1 --class-word woman --fuse "red scarf"
  caption-audit --compare example_1 example_2 example_3 --trigger sks1
  caption-audit --trigger sks1 --format json --out audit.json

exit code
  1 if any CRITICAL finding, 0 otherwise, 2 on bad input - so it works as a
  pre-training gate:  caption-audit --trigger sks1 && ./train.sh
"""

def build_parser():
    ap = argparse.ArgumentParser(
        prog="caption-audit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=HELP_DESCRIPTION,
        epilog=HELP_EPILOG)

    g = ap.add_argument_group("input")
    g.add_argument("positional_dir", nargs="?", metavar="DIR",
                   help="directory to audit (default: current directory)")
    g.add_argument("--dir", dest="dir", default=None,
                   help="directory of captions, and images if they sit alongside")
    g.add_argument("--images-dir", default=None, metavar="DIR",
                   help="where the images live, when captions are kept in a "
                        "separate folder from them")
    g.add_argument("--recursive", action="store_true",
                   help="descend into subdirectories")
    g.add_argument("--compare", nargs="+", metavar="DIR",
                   help="two or more caption sets to put side by side. Use this "
                        "to A/B caption styles over the same images")

    g = ap.add_argument_group("what the trigger is supposed to own")
    g.add_argument("--trigger", default=None,
                   help="the trigger word. If omitted, caption-audit guesses one and "
                        "marks it [INFERRED] - always check that guess")
    g.add_argument("--class-word", action="append", default=[], metavar="WORD",
                   help="class word such as 'woman' or 'car'. Repeatable. Shown "
                        "in the table as EXPECTED, never flagged")
    g.add_argument("--fuse", action="append", default=[], metavar="TERM",
                   help="an attribute you have decided ON PURPOSE should belong "
                        "to the trigger rather than be separately promptable, "
                        "e.g. --fuse 'red scarf' for a character whose scarf "
                        "is part of their identity. Repeatable. Covers the "
                        "phrase and its fragments. Shown as INTENDED, excluded "
                        "from the exit code")

    g = ap.add_argument_group("thresholds")
    g.add_argument("--critical-threshold", type=float, default=0.85, metavar="F",
                   help="document frequency at or above which a term counts as "
                        "fused with the trigger (default 0.85)")
    g.add_argument("--warn-threshold", type=float, default=0.60, metavar="F",
                   help="strong bias (default 0.60)")
    g.add_argument("--info-threshold", type=float, default=0.35, metavar="F",
                   help="below this a term is not reported at all (default 0.35)")
    g.add_argument("--ngram-max", type=int, default=3, metavar="N",
                   help="longest phrase to analyse (default 3)")
    g.add_argument("--jaccard", type=float, default=0.9, metavar="F",
                   help="near-duplicate caption threshold (default 0.9)")
    g.add_argument("--no-stopwords", action="store_true",
                   help="stop filtering function words out of the flag list. "
                        "Also brings back relational words such as 'wearing' or "
                        "'holding', which name no visible attribute on their own")

    g = ap.add_argument_group("output")
    g.add_argument("--format", choices=("term", "md", "json"), default="term",
                   help="term (default), md, or json for diffing between runs")
    g.add_argument("--out", default=None, metavar="FILE",
                   help="write the report to this file instead of stdout")
    g.add_argument("--list-files", type=int, default=10, metavar="N",
                   help="name up to N caption files per flagged term so you can "
                        "go and look at those images. 0 to hide (default 10)")
    g.add_argument("--max-rows", type=int, default=60, metavar="N",
                   help="table rows to print (default 60)")
    g.add_argument("--max-interpret", type=int, default=12, metavar="N",
                   help="terms to expand with full interpretation (default 12)")
    g.add_argument("--no-color", action="store_true")
    g.add_argument("--version", action="version", version="caption-audit " + VERSION)
    return ap

def analyze(directory, args):
    """Run every check against one directory. Returns a report dict, or None
    if the directory holds nothing auditable."""
    captions, img_paths, orphan_images = scan_dir(directory, args.images_dir, args.recursive)
    if not captions:
        sys.stderr.write("caption-audit: no %s caption files in %s\n" % (CAPTION_EXT, directory))
        return None

    trigger_inferred = False
    trigger = args.trigger
    if not trigger:
        trigger = infer_trigger(captions)
        trigger_inferred = True
        if not trigger:
            sys.stderr.write(
                "caption-audit: could not infer a trigger word in %s. Pass --trigger.\n"
                % directory)
            return None

    caption_only = len(img_paths) == 0
    bare_trigger = is_bare_trigger_set(captions, trigger, args.class_word)
    pairing = check_pairing(captions, img_paths, orphan_images, caption_only)
    trig = check_trigger(captions, trigger, args.class_word)
    df = check_document_frequency(captions, trigger, args.class_word, args)
    redundancy = check_redundancy(captions, args.jaccard, bare_trigger)
    distribution = check_distribution(captions, bare_trigger)

    interpretation = {}
    for r in df["primary"]:
        if r["severity"] in (SEV_CRITICAL, SEV_WARNING):
            interpretation[r["view"] + "\t" + r["term"]] = interpretation_for(r)

    all_findings = (pairing["findings"] + trig["findings"] + redundancy["findings"]
                    + distribution["findings"])
    critical = sum(1 for f in all_findings if f[0] == SEV_CRITICAL)
    warning = sum(1 for f in all_findings if f[0] == SEV_WARNING)
    critical += sum(1 for r in df["primary"] if r["severity"] == SEV_CRITICAL)
    warning += sum(1 for r in df["primary"] if r["severity"] == SEV_WARNING)

    redundancy.pop("seen", None)
    rep = {
        "meta": {
            "tool": "caption-audit", "version": VERSION, "dir": directory,
            "label": os.path.basename(directory.rstrip(os.sep)) or directory,
            "images_dir": args.images_dir,
            "trigger_inferred": trigger_inferred,
            "bare_trigger": bare_trigger,
            "fuse": list(args.fuse or []),
            "thresholds": {
                "critical": args.critical_threshold,
                "warning": args.warn_threshold,
                "info": args.info_threshold,
                "jaccard": args.jaccard,
                "ngram_max": args.ngram_max,
                "stopword_filter": not args.no_stopwords,
            },
        },
        "pairing": pairing,
        "trigger": trig,
        "df": df,
        "redundancy": redundancy,
        "distribution": distribution,
        "interpretation": interpretation,
        "summary": {"critical": critical, "warning": warning},
    }
    return rep

def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.dir and args.positional_dir:
        sys.stderr.write("caption-audit: both DIR and --dir given; using --dir %s\n"
                         % args.dir)
    if not (0 < args.warn_threshold <= args.critical_threshold <= 1.0):
        ap.error("need 0 < --warn-threshold <= --critical-threshold <= 1.0")
    if not (0 < args.info_threshold <= args.warn_threshold):
        ap.error("need 0 < --info-threshold <= --warn-threshold")
    if args.images_dir:
        args.images_dir = os.path.abspath(os.path.expanduser(args.images_dir))
        if not os.path.isdir(args.images_dir):
            ap.error("not a directory: %s" % args.images_dir)

    def resolve(d):
        d = os.path.abspath(os.path.expanduser(d))
        if not os.path.isdir(d):
            ap.error("not a directory: %s" % d)
        return d

    color = (not args.no_color and sys.stdout.isatty()
             and os.environ.get("NO_COLOR") is None and args.format == "term"
             and not args.out)
    p = Palette(color)

    if args.compare:
        dirs = [resolve(d) for d in args.compare]
        if len(dirs) < 2:
            ap.error("--compare needs at least two directories")
        reps = []
        for d in dirs:
            rep = analyze(d, args)
            if rep is None:
                return 2
            reps.append(rep)
        text = (to_json({"compare": reps}) if args.format == "json"
                else render_compare(reps, p, args, markdown=args.format == "md"))
        emit(text, args)
        return 1 if any(r["summary"]["critical"] for r in reps) else 0

    directory = resolve(args.dir or args.positional_dir or os.getcwd())
    rep = analyze(directory, args)
    if rep is None:
        return 2

    if args.format == "json":
        text = to_json(rep)
    elif args.format == "md":
        text = render_markdown(rep, args)
    else:
        text = render_term_report(rep, p, args)
    emit(text, args)
    return 1 if rep["summary"]["critical"] else 0

def emit(text, args):
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        sys.stderr.write("caption-audit: wrote %s\n" % args.out)
    else:
        sys.stdout.write(text + "\n")


def run():
    """Console-script entry point."""
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
