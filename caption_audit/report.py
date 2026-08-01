"""Rendering: colourised terminal tables, markdown, JSON, and the compare view."""

import json

from .constants import (
    SEV_CRITICAL,
    SEV_EXPECTED,
    SEV_INFO,
    SEV_INTENDED,
    SEV_WARNING,
    VERSION,
)
from .interpret import INTERP_A, INTERP_B, INTERP_HEADER, INTERP_INTENDED
from .text import shorten, wrap


class Palette:
    def __init__(self, enabled):
        self.on = enabled

    def _w(self, code, s):
        return "\033[%sm%s\033[0m" % (code, s) if self.on else s

    def bold(self, s):    return self._w("1", s)
    def dim(self, s):     return self._w("2", s)
    def red(self, s):     return self._w("1;31", s)
    def yellow(self, s):  return self._w("33", s)
    def cyan(self, s):    return self._w("36", s)
    def green(self, s):   return self._w("32", s)
    def blue(self, s):    return self._w("34", s)
    def magenta(self, s): return self._w("35", s)

    def sev(self, severity, s=None):
        s = severity if s is None else s
        return {
            SEV_CRITICAL: self.red,
            SEV_WARNING: self.yellow,
            SEV_INFO: self.cyan,
            SEV_INTENDED: self.blue,
            SEV_EXPECTED: self.dim,
        }.get(severity, lambda x: x)(s)

def section(p, title):
    return p.bold(p.blue("== " + title + " " + "=" * max(0, 76 - len(title))))

def table_header(p):
    return (p.bold("   %-9s %-38s %-16s %5s %6s %8s"
                   % ("SEVERITY", "TERM", "VIEW", "DF", "DF%", "P(t|trg)")))

def table_row(p, r):
    mark = ""
    if not r["flagged"] and r["severity"] != SEV_EXPECTED:
        mark = " (%s)" % r["suppressed_reason"]
    elif r["subsumed_by"]:
        mark = " (part of '%s')" % shorten(r["subsumed_by"], 34)
    return ("   %s %-38s %-16s %5d %5.1f%% %8.2f%s"
            % (p.sev(r["severity"], "%-9s" % r["severity"]),
               shorten(r["term"], 38), r["view"], r["df"],
               100 * r["df_ratio"], r["p_given_trigger"], p.dim(mark)))

def clip_rows(rows, max_rows):
    """Trim the table to --max-rows, but never drop a declared term.

    EXPECTED and INTENDED sort last, so on a large set a class word sitting at
    0% would be exactly the row the cut removes.
    """
    shown = rows[:max_rows]
    kept = [r for r in rows[max_rows:] if r.get("declared")]
    return shown + kept, len(rows) - len(shown) - len(kept)

def suppressed_note(df, args, limit=8):
    """Footnote naming the terms the function-word filter kept out of the table.

    Hiding a term at 60% without saying so would be the same silent pass the
    declared-class-word row exists to prevent: the number is real, it is only
    the flag that is wrong.
    """
    rows = df.get("suppressed") or []
    if not rows or args.no_stopwords:
        return []
    # single words only: 'wearing a' is a fragment of the same fact and adds
    # nothing the count line does not already say
    rel = [r for r in rows
           if r["suppressed_reason"] == "relational word" and r["size"] == 1]
    out = ["   %d term(s) above the info threshold are not flagged: function and "
           "relational words (--no-stopwords to list them)" % len(rows)]
    if rel:
        out.append("   relational, so the bias would be in what follows, not in "
                   "the word itself: %s"
                   % ", ".join("%s %.0f%%" % (r["term"], 100 * r["df_ratio"])
                               for r in rel[:limit]))
    return out

def render_findings(add, p, findings, ok=None):
    if not findings:
        if ok:
            add("   " + p.green("OK") + " " + p.dim(ok))
        return
    for sev, title, details in findings:
        add("   %s %s" % (p.sev(sev, "[%s]" % sev), title))
        for d in details[:25]:
            add("        " + p.dim(shorten(d, 100)))
        if len(details) > 25:
            add("        " + p.dim("... %d more" % (len(details) - 25)))

def render_term_report(rep, p, args):
    L = []
    add = L.append

    add(p.bold("caption-audit %s" % VERSION))
    add(p.dim("dir      : %s" % rep["meta"]["dir"]))
    add(p.dim("captions : %d   images: %d%s"
              % (rep["pairing"]["captions"], rep["pairing"]["images"],
                 "   (caption-only mode)" if rep["pairing"]["caption_only_mode"] else "")))
    add(p.dim("trigger  : %s%s   class words: %s"
              % (rep["trigger"]["trigger"],
                 "  [INFERRED]" if rep["meta"]["trigger_inferred"] else "",
                 ", ".join(rep["trigger"]["class_words"]) or "-")))
    if rep["meta"]["fuse"]:
        add(p.dim("fused    : %s  (intentional, excluded from the exit code)"
                  % ", ".join(rep["meta"]["fuse"])))
    add(p.dim("thresholds: critical >=%.0f%%  warning >=%.0f%%  info >=%.0f%%"
              % (100 * args.critical_threshold, 100 * args.warn_threshold,
                 100 * args.info_threshold)))
    if rep["meta"].get("bare_trigger"):
        add(p.dim("mode     : bare-trigger set - every caption is the trigger "
                  "and nothing else. Duplicate and diversity checks report INFO."))
    add("")

    # 1 pairing
    add(section(p, "1. PAIRING INTEGRITY"))
    if rep["pairing"]["caption_only_mode"]:
        add(p.dim("   no image files in this directory - pairing checks limited to "
                  "the caption side. Use --images-dir to point at the image set."))
    render_findings(add, p, rep["pairing"]["findings"],
                    ok="all captions paired, non-empty, valid UTF-8")
    add("")

    # 2 trigger
    t = rep["trigger"]
    add(section(p, "2. TRIGGER CONSISTENCY"))
    cov = t["coverage"]
    covs = "%.1f%% (%d/%d)" % (100 * cov, t["present"], t["total"])
    add("   coverage      : %s" % (p.green(covs) if cov >= 1.0 else p.red(covs)))
    if t["positions"]:
        dist = "  ".join("idx %d: %d (%.0f%%)" % (k, v, 100.0 * v / max(t["total"], 1))
                         for k, v in t["positions"].items())
        add("   position      : %s" % dist)
        add("   first token   : %.0f%% of captions" % (100 * t["first_token_pct"]))
    for cw in t.get("class_word_coverage", []):
        covs = "%.1f%% (%d/%d)" % (100 * cw["coverage"], cw["present"], cw["total"])
        add("   %-14s: %s" % ("class %s" % shorten(cw["word"], 8),
                              p.green(covs) if cw["coverage"] >= 1.0 else p.yellow(covs)))
    render_findings(add, p, t["findings"],
                    ok="trigger present, consistently placed, no spelling variants")
    add("")

    # 3 document frequency
    df = rep["df"]
    add(section(p, "3. DOCUMENT FREQUENCY  (primary check)"))
    add(p.dim("   document frequency = in how many captions the term appears at "
              "least once. Not raw occurrences."))
    add("")
    rows = [r for r in df["rows"]
            if r["flagged"] or r["severity"] in (SEV_EXPECTED, SEV_INTENDED)]
    if args.no_stopwords:
        rows = df["rows"]
    if not rows:
        add(p.green("   no term above the info threshold. Distribution looks spread."))
    else:
        shown, hidden = clip_rows(rows, args.max_rows)
        add(table_header(p))
        for r in shown:
            add(table_row(p, r))
        if hidden:
            add(p.dim("   ... %d more rows (raise --max-rows)" % hidden))
    for line in suppressed_note(df, args):
        add(p.dim(line))
    add("")

    # 4 co-occurrence + interpretation
    flagged = [r for r in df["primary"] if r["severity"] in (SEV_CRITICAL, SEV_WARNING)]
    add(section(p, "4. TRIGGER CO-OCCURRENCE + INTERPRETATION"))
    if not flagged:
        add(p.green("   nothing at CRITICAL or WARNING%s."
                    % (" beyond what you declared" if df["intended"] else
                       ". Nothing fused")))
    else:
        add(p.dim("   " + wrap(INTERP_HEADER, 92, "   ")))
        add("")
        add("   " + p.dim(wrap(INTERP_A, 92, "   ")))
        add("   " + p.dim(wrap(INTERP_B, 92, "   ")))
        add("")
        for r in flagged[:args.max_interpret]:
            interp = rep["interpretation"][r["view"] + "\t" + r["term"]]
            add("   %s  %s  %s"
                % (p.sev(r["severity"], "%-8s" % r["severity"]),
                   p.bold("%-38s" % shorten(r["term"], 38)),
                   p.dim("df %.0f%%  P(t|trigger) %.2f  [%s]"
                         % (100 * r["df_ratio"], r["p_given_trigger"], r["view"]))))
            for note in interp["notes"]:
                add("       " + p.dim("- " + wrap(note, 88, "         ")))
            add("       " + p.magenta("? " + wrap(interp["question"], 88, "         ")))
            if args.list_files:
                shown = r["files"][:args.list_files]
                more = len(r["files"]) - len(shown)
                add("       " + p.dim("look at: " + wrap(
                    ", ".join(shown) + (" (+%d more)" % more if more > 0 else ""),
                    84, "         ")))
            add("")
        rest = len(flagged) - args.max_interpret
        if rest > 0:
            add(p.dim("   ... %d more flagged term(s) not expanded "
                      "(raise --max-interpret)" % rest))
            add("")

    if df["intended"]:
        add("   " + p.sev(SEV_INTENDED, "INTENDED") + p.dim(" (declared --fuse)"))
        add("   " + p.dim(wrap(INTERP_INTENDED, 92, "   ")))
        for r in df["intended"][:args.max_interpret]:
            add("       %s %s" % (p.blue("%-38s" % shorten(r["term"], 38)),
                                  p.dim("df %.0f%%  P(t|trigger) %.2f"
                                        % (100 * r["df_ratio"],
                                           r["p_given_trigger"]))))
        add("")

    # 5 redundancy
    add(section(p, "5. CAPTION REDUNDANCY"))
    render_findings(add, p, rep["redundancy"]["findings"],
                    ok="no exact duplicates, no near-duplicates above Jaccard %.2f"
                       % rep["redundancy"]["threshold"])
    if rep["redundancy"].get("bare_trigger") and rep["redundancy"]["exact"]:
        add("   " + p.dim(wrap(
            "This is the bare-trigger style: the captions carry the trigger and "
            "nothing else, so they are identical on purpose and the model reads "
            "every attribute off the pixels. Nothing here is promptable "
            "separately - that is the trade you made, not a defect.",
            92, "   ")))
    elif rep["redundancy"]["exact"] or rep["redundancy"]["near"]:
        add("   " + p.dim(wrap(
            "Identical or near-identical captions on visually different images "
            "give the model no signal to disambiguate them. It averages them.",
            92, "   ")))
    add("")

    # 6 distribution
    d = rep["distribution"]
    add(section(p, "6. DISTRIBUTION HEALTH"))
    add("   caption length: min %d / median %.0f / max %d  (mean %.1f, stdev %.1f)"
        % (d["min"], d["median"], d["max"], d["mean"], d["stdev"]))
    add("   vocabulary    : %d unique of %d tokens   type-token ratio %.3f"
        % (d["unique_tokens"], d["total_tokens"], d["type_token_ratio"]))
    add("   hapax         : %d token(s) appear exactly once (%.0f%% of vocabulary)"
        % (d["hapax"], 100 * d["hapax_ratio"]))
    render_findings(add, p, d["findings"], ok="length and diversity within normal range")
    add("")

    # verdict
    crit = rep["summary"]["critical"]
    warn = rep["summary"]["warning"]
    add(section(p, "VERDICT"))
    if crit:
        add("   %s  %d CRITICAL, %d WARNING"
            % (p.red("FAIL"), crit, warn))
        add("   " + wrap("Do not start training on this set until the CRITICAL "
                         "terms are resolved. Decide per term whether it is a "
                         "caption problem or a dataset problem - the fixes are "
                         "opposite and doing the wrong one wastes a run.", 92, "   "))
    elif warn:
        add("   %s  0 CRITICAL, %d WARNING" % (p.yellow("PASS WITH WARNINGS"), warn))
    else:
        add("   %s  no critical findings" % p.green("PASS"))
    add("")
    add(p.dim("   exit code %d" % (1 if crit else 0)))
    return "\n".join(L)

def render_markdown(rep, args):
    L = []
    add = L.append
    add("# Caption audit\n")
    add("- directory: `%s`" % rep["meta"]["dir"])
    add("- captions: %d, images: %d%s"
        % (rep["pairing"]["captions"], rep["pairing"]["images"],
           " _(caption-only mode)_" if rep["pairing"]["caption_only_mode"] else ""))
    add("- trigger: `%s`%s" % (rep["trigger"]["trigger"],
                               " **(inferred)**" if rep["meta"]["trigger_inferred"] else ""))
    add("- class words: %s"
        % (", ".join("`%s`" % c for c in rep["trigger"]["class_words"]) or "_none_"))
    if rep["meta"]["fuse"]:
        add("- intentionally fused (`--fuse`): %s"
            % ", ".join("`%s`" % f for f in rep["meta"]["fuse"]))
    add("- thresholds: critical >= %.0f%%, warning >= %.0f%%, info >= %.0f%%"
        % (100 * args.critical_threshold, 100 * args.warn_threshold, 100 * args.info_threshold))
    if rep["meta"].get("bare_trigger"):
        add("- mode: **bare-trigger set** - every caption is the trigger and "
            "nothing else, so duplicate and diversity checks report INFO")
    add("- verdict: **%s** (%d critical, %d warning)\n"
        % ("FAIL" if rep["summary"]["critical"] else "PASS",
           rep["summary"]["critical"], rep["summary"]["warning"]))

    add("## 1. Pairing integrity\n")
    md_findings(add, rep["pairing"]["findings"], "All captions paired, non-empty, valid UTF-8.")

    t = rep["trigger"]
    add("\n## 2. Trigger consistency\n")
    add("- coverage: %.1f%% (%d/%d)" % (100 * t["coverage"], t["present"], t["total"]))
    add("- first token in %.0f%% of captions" % (100 * t["first_token_pct"]))
    if t["positions"]:
        add("- position distribution: %s"
            % ", ".join("idx %d x%d" % (k, v) for k, v in t["positions"].items()))
    for cw in t.get("class_word_coverage", []):
        add("- class word `%s` coverage: %.1f%% (%d/%d)"
            % (cw["word"], 100 * cw["coverage"], cw["present"], cw["total"]))
    add("")
    md_findings(add, t["findings"], "Trigger present everywhere, no spelling variants.")

    add("\n## 3. Document frequency\n")
    add("Document frequency = number of captions containing the term at least "
        "once (not raw occurrences).\n")
    add("| Severity | Term | View | DF | DF% | P(term\\|trigger) |")
    add("|---|---|---|---:|---:|---:|")
    rows = [r for r in rep["df"]["rows"]
            if r["flagged"] or r["severity"] in (SEV_EXPECTED, SEV_INTENDED)]
    if args.no_stopwords:
        rows = rep["df"]["rows"]
    shown, _ = clip_rows(rows, args.max_rows)
    for r in shown:
        add("| %s | `%s` | %s | %d | %.1f%% | %.2f |"
            % (r["severity"], r["term"], r["view"], r["df"],
               100 * r["df_ratio"], r["p_given_trigger"]))
    note = suppressed_note(rep["df"], args)
    if note:
        add("")
        for line in note:
            add("_%s_" % line.strip())

    add("\n## 4. Trigger co-occurrence and interpretation\n")
    flagged = [r for r in rep["df"]["primary"]
               if r["severity"] in (SEV_CRITICAL, SEV_WARNING)]
    if not flagged:
        add("_Nothing at CRITICAL or WARNING._")
    else:
        add("> " + INTERP_HEADER + "\n")
        add("**%s**\n" % INTERP_A)
        add("**%s**\n" % INTERP_B)
        for r in flagged[:args.max_interpret]:
            interp = rep["interpretation"][r["view"] + "\t" + r["term"]]
            add("### `%s` - %s (%s, df %.0f%%)"
                % (r["term"], r["severity"], r["view"], 100 * r["df_ratio"]))
            for note in interp["notes"]:
                add("- " + note)
            add("- **%s**" % interp["question"])
            if args.list_files:
                shown = r["files"][:args.list_files]
                more = len(r["files"]) - len(shown)
                add("- look at: %s%s\n"
                    % (", ".join("`%s`" % s for s in shown),
                       " (+%d more)" % more if more > 0 else ""))
            else:
                add("")

    if rep["df"]["intended"]:
        add("\n### Intentionally fused (`--fuse`)\n")
        add("> " + INTERP_INTENDED + "\n")
        for r in rep["df"]["intended"][:args.max_interpret]:
            add("- `%s` - df %.0f%%, P(term|trigger) %.2f"
                % (r["term"], 100 * r["df_ratio"], r["p_given_trigger"]))

    add("\n## 5. Caption redundancy\n")
    md_findings(add, rep["redundancy"]["findings"], "No duplicates or near-duplicates.")

    d = rep["distribution"]
    add("\n## 6. Distribution health\n")
    add("| metric | value |")
    add("|---|---|")
    add("| caption length min/median/max | %d / %.0f / %d | " % (d["min"], d["median"], d["max"]))
    add("| mean / stdev | %.1f / %.1f |" % (d["mean"], d["stdev"]))
    add("| unique tokens | %d of %d |" % (d["unique_tokens"], d["total_tokens"]))
    add("| type-token ratio | %.3f |" % d["type_token_ratio"])
    add("| hapax | %d (%.0f%% of vocabulary) |" % (d["hapax"], 100 * d["hapax_ratio"]))
    add("")
    md_findings(add, d["findings"], "Length and diversity within normal range.")
    return "\n".join(L)

def md_findings(add, findings, ok):
    if not findings:
        add("_%s_" % ok)
        return
    for sev, title, details in findings:
        add("- **%s** %s" % (sev, title))
        for x in details[:50]:
            add("  - `%s`" % x)

def render_compare(reps, p, args, markdown=False):
    """Side-by-side document frequency across caption sets.

    This is the A/B view: same images, different captioning, so the only thing
    that moves between columns is the caption distribution itself.
    """
    labels = [r["meta"]["label"] for r in reps]
    w = max(12, max(len(x) for x in labels) + 2)
    L = []
    add = L.append

    def row(name, cells, bold=False):
        if markdown:
            add("| %s | %s |" % (name, " | ".join(cells)))
        else:
            line = ("   %-38s" % shorten(name, 38)
                    + "".join("%*s" % (w, shorten(c, w - 1)) for c in cells))
            add(p.bold(line) if bold else line)

    if markdown:
        add("# caption-audit compare\n")
        add("| metric | %s |" % " | ".join(labels))
        add("|---|%s" % ("---|" * len(labels)))
    else:
        add(p.bold("caption-audit %s  -  compare" % VERSION))
        add("")
        add(p.bold(section(p, "SET SUMMARY")))
        row("", labels, bold=True)

    row("captions", ["%d" % r["pairing"]["captions"] for r in reps])
    row("trigger", [r["trigger"]["trigger"] for r in reps])
    row("trigger coverage", ["%.0f%%" % (100 * r["trigger"]["coverage"]) for r in reps])
    row("trigger first token", ["%.0f%%" % (100 * r["trigger"]["first_token_pct"]) for r in reps])
    row("caption length (median)", ["%.0f" % r["distribution"]["median"] for r in reps])
    row("type-token ratio", ["%.3f" % r["distribution"]["type_token_ratio"] for r in reps])
    row("exact duplicates", ["%d" % len(r["redundancy"]["exact"]) for r in reps])
    row("CRITICAL / WARNING", ["%d / %d" % (r["summary"]["critical"], r["summary"]["warning"])
                               for r in reps])
    add("")

    # union of terms that are flagged in at least one set
    ranked = {}
    for rep in reps:
        for r in rep["df"]["primary"]:
            prev = ranked.get(r["term"], 0.0)
            ranked[r["term"]] = max(prev, r["df_ratio"])
    terms = sorted(ranked, key=lambda t: -ranked[t])[:args.max_rows]

    lookup = []
    for rep in reps:
        lookup.append({r["term"]: r for r in rep["df"]["rows"]})

    if not markdown:
        add(p.bold(section(p, "DOCUMENT FREQUENCY BY SET")))
        add(p.dim("   terms flagged in at least one set; '-' means below the "
                  "info threshold there"))
        add("")
        row("TERM", labels, bold=True)
    else:
        add("\n## Document frequency by set\n")
        add("| term | %s |" % " | ".join(labels))
        add("|---|%s" % ("---|" * len(labels)))

    if not terms:
        add("   " + (p.green("no set has a flagged term") if not markdown
                     else "_no set has a flagged term_"))
    for term in terms:
        cells = []
        for tbl in lookup:
            r = tbl.get(term)
            if r is None:
                cells.append("-")
            else:
                mark = {SEV_CRITICAL: "!", SEV_WARNING: "*"}.get(r["severity"], "")
                cell = "%.0f%%%s" % (100 * r["df_ratio"], mark)
                cells.append(cell if markdown else p.sev(r["severity"], cell))
        row(shorten(term, 38), cells)

    if not markdown:
        add("")
        add(p.dim("   ! = CRITICAL   * = WARNING"))
        add("")
        best = min(reps, key=lambda r: (r["summary"]["critical"], r["summary"]["warning"]))
        add(p.bold(section(p, "VERDICT")))
        add("   fewest findings: %s (%d CRITICAL, %d WARNING)"
            % (p.green(best["meta"]["label"]), best["summary"]["critical"],
               best["summary"]["warning"]))
        add("   " + p.dim(wrap(
            "Fewest findings is not automatically the best LoRA. It means the "
            "caption distribution is the most spread. If you intend an attribute "
            "to fuse with the trigger, declare it with --fuse and compare again.",
            92, "   ")))
    return "\n".join(L)

def to_json(rep):
    out = json.loads(json.dumps(rep, default=str))
    return json.dumps(out, indent=2, sort_keys=False)
