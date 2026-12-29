"""The six checks.

Everything here returns plain dicts so the renderers and the JSON output can
share one shape.
"""

import os
import re
import statistics
from collections import Counter, defaultdict

from .constants import (
    CONNECTORS,
    FUNCTION_WORDS,
    SEV_CRITICAL,
    SEV_EXPECTED,
    SEV_INFO,
    SEV_INTENDED,
    SEV_ORDER,
    SEV_WARNING,
    STOPWORDS,
)
from .text import (
    find_subsequence,
    is_contiguous_in,
    levenshtein,
    ngrams_of,
    normalize_text,
    shorten,
    tokenize,
)


def check_pairing(captions, img_paths, orphan_images, caption_only):
    missing_caption = [(s, s + os.path.splitext(img_paths[s])[1]) for s in orphan_images]
    missing_image = [c.stem for c in captions if not c.has_image]
    empty = [c.stem for c in captions if c.empty]
    encoding = [(c.stem, c.encoding_error) for c in captions if c.encoding_error]

    findings = []
    if missing_caption:
        findings.append((SEV_CRITICAL,
                         "%d image(s) have no caption file" % len(missing_caption),
                         [n for _, n in missing_caption]))
    if empty:
        findings.append((SEV_CRITICAL,
                         "%d caption file(s) empty or whitespace-only" % len(empty),
                         empty))
    if encoding:
        findings.append((SEV_CRITICAL,
                         "%d caption file(s) with encoding problems" % len(encoding),
                         ["%s (%s)" % (s, e) for s, e in encoding]))
    if missing_image and not caption_only:
        findings.append((SEV_WARNING,
                         "%d caption file(s) have no matching image" % len(missing_image),
                         missing_image))
    return {
        "captions": len(captions),
        "images": len(img_paths),
        "caption_only_mode": caption_only,
        "images_without_caption": missing_caption,
        "captions_without_image": missing_image,
        "empty_captions": empty,
        "encoding_problems": encoding,
        "findings": findings,
    }

def check_class_word_coverage(captions, class_words):
    """Trigger coverage, measured per declared class word.

    Matched exactly the way the trigger is: normalised tokens, contiguous, so
    case never matters and a multi-token class word ('young woman') is found as
    a phrase rather than as two loose words.
    """
    n = len(captions)
    out = []
    for word in class_words or []:
        toks = tokenize(word)
        if not toks:
            continue
        missing = [c.stem for c in captions
                   if find_subsequence(c.tokens, toks) is None]
        present = n - len(missing)
        out.append({
            "word": word,
            "tokens": toks,
            "present": present,
            "total": n,
            "coverage": (present / n) if n else 0.0,
            "missing_files": missing,
        })
    return out

def check_trigger(captions, trigger, class_words):
    trig = normalize_text(trigger)
    trig_tokens = tokenize(trig)
    n = len(captions)
    present, positions, missing = 0, Counter(), []

    for c in captions:
        idx = find_subsequence(c.tokens, trig_tokens)
        if idx is None:
            missing.append(c.stem)
        else:
            present += 1
            positions[idx] += 1

    vocab = Counter()
    for c in captions:
        vocab.update(set(c.tokens))
    # also consider whole segments, so 'sks 1' style splits get seen
    variants = []
    if len(trig) >= 4:
        joined = "".join(trig_tokens)
        for tok, dfc in vocab.items():
            if tok == trig or tok in trig_tokens:
                continue
            d = min(levenshtein(tok, trig), levenshtein(tok, joined))
            if 1 <= d <= 2:
                files = [c.stem for c in captions if tok in c.token_set]
                variants.append({"token": tok, "distance": d, "df": dfc, "files": files})
    variants.sort(key=lambda v: (v["distance"], -v["df"]))

    findings = []
    if present < n:
        findings.append((SEV_CRITICAL,
                         "trigger '%s' missing from %d/%d captions" % (trigger, n - present, n),
                         missing))
    if variants:
        findings.append((SEV_CRITICAL,
                         "%d near-miss spelling variant(s) of the trigger" % len(variants),
                         ["%s (edit distance %d, %d caption(s): %s)"
                          % (v["token"], v["distance"], v["df"], ", ".join(v["files"]))
                          for v in variants]))
    first_pct = positions.get(0, 0) / n if n else 0.0
    if present and first_pct < 1.0:
        sev = SEV_INFO if first_pct == 0.0 else SEV_WARNING
        note = ("trigger position is not constant across captions"
                if first_pct else
                "trigger is never the first token (consistent, but not leading)")
        findings.append((sev, note, [
            "position %d: %d caption(s) (%.0f%%)" % (p, ct, 100.0 * ct / n)
            for p, ct in sorted(positions.items())
        ]))

    # a class word you declared but never wrote into the captions is a silent
    # trap: nothing downstream misses it, so the run passes clean
    class_coverage = check_class_word_coverage(captions, class_words)
    for cw in class_coverage:
        if cw["coverage"] >= 1.0:
            continue
        findings.append((SEV_WARNING,
                         "declared class word '%s' appears in %d/%d captions - either "
                         "add it to the captions or drop --class-word %s"
                         % (cw["word"], cw["present"], cw["total"], cw["word"]),
                         cw["missing_files"] if cw["present"]
                         else ["not present in any caption in this set"]))

    return {
        "trigger": trigger,
        "present": present,
        "total": n,
        "coverage": (present / n) if n else 0.0,
        "missing_files": missing,
        "positions": dict(sorted(positions.items())),
        "first_token_pct": first_pct,
        "variants": variants,
        "class_words": class_words,
        "class_word_coverage": class_coverage,
        "findings": findings,
    }

def declared_terms(trigger, class_words, fuse):
    """The terms the user explicitly declared, normalised the way captions are.

    Registration order encodes the precedence used when classifying view rows:
    a term declared both as a class word and with --fuse stays EXPECTED.
    """
    out = {}
    for raw in [trigger] + list(class_words or []):
        term = " ".join(tokenize(raw))
        if term:
            out.setdefault(term, SEV_EXPECTED)
    for raw in fuse or []:
        term = " ".join(tokenize(raw))
        if term:
            out.setdefault(term, SEV_INTENDED)
    return out

def declared_rows(captions, declared, seen, trigger_stems, n, n_trig):
    """Rows for declared terms that no view produced - because the term is
    absent from the captions, or longer than --ngram-max.

    A declared term the table never mentions is the reporting gap this exists to
    close: a --class-word you forgot to write into the captions used to leave no
    trace at all, so the audit passed clean.
    """
    out = []
    for term, sev in declared.items():
        if term in seen:
            continue
        toks = term.split()
        # segment-bounded, same as the n-gram views, so the number never
        # contradicts a neighbouring row
        files = sorted(c.stem for c in captions
                       if any(is_contiguous_in(toks, st) for st in c.seg_tokens))
        count = len(files)
        with_trig = sum(1 for s in files if s in trigger_stems)
        out.append({
            "term": term,
            "view": "declared",
            "views": ["declared"],
            "n": len(toks),
            "size": len(toks),
            "df": count,
            "df_ratio": (count / n) if n else 0.0,
            "p_given_trigger": (with_trig / n_trig) if n_trig else 0.0,
            "severity": sev,
            "flagged": False,
            "suppressed_reason": ("declared trigger/class word"
                                  if sev == SEV_EXPECTED else "declared --fuse"),
            "subsumed_by": None,
            "declared": True,
            "files": files,
        })
    return out

def check_document_frequency(captions, trigger, class_words, args):
    """Document frequency: in how many captions does the term appear at least
    once. Raw occurrence count is misleading; a word repeated 5 times in one
    caption is not the same risk as a word present in every caption."""
    n = len(captions)
    trig_tokens = tokenize(trigger)
    expected_terms = set()
    expected_terms.update(trig_tokens)
    expected_terms.add(" ".join(trig_tokens))
    for cw in class_words:
        cwt = tokenize(cw)
        expected_terms.update(cwt)
        expected_terms.add(" ".join(cwt))

    trigger_docs = [c for c in captions
                    if find_subsequence(c.tokens, trig_tokens) is not None]
    n_trig = len(trigger_docs)

    # tokenised --fuse declarations: attributes the user has decided on purpose
    # to bake into the trigger (a character's fixed hair, a product's fixed logo)
    fuse_specs = [tokenize(f) for f in getattr(args, "fuse", []) or []]
    fuse_specs = [f for f in fuse_specs if f]

    # the exact terms the user declared - not their fragments, which --fuse also
    # covers. These are the ones that must reach the table at any frequency
    declared = declared_terms(trigger, class_words, getattr(args, "fuse", []) or [])

    trigger_stems = {c.stem for c in trigger_docs}

    views = {}
    for n_gram in range(1, args.ngram_max + 1):
        key = {1: "unigram", 2: "bigram", 3: "trigram"}.get(n_gram, "%d-gram" % n_gram)
        df = Counter()
        df_trig = Counter()
        files = defaultdict(list)
        for c in captions:
            grams = set(ngrams_of(c.seg_tokens, n_gram))
            df.update(grams)
            for g in grams:
                files[g].append(c.stem)
            if c.stem in trigger_stems:
                df_trig.update(grams)
        views[key] = (df, df_trig, files, n_gram)

    # comma-segment view: the untouched tag unit
    seg_df, seg_df_trig, seg_files = Counter(), Counter(), defaultdict(list)
    for c in captions:
        segs = set(c.segments)
        seg_df.update(segs)
        for s in segs:
            seg_files[s].append(c.stem)
        if c.stem in trigger_stems:
            seg_df_trig.update(segs)
    views["segment"] = (seg_df, seg_df_trig, seg_files, 0)

    rows = []
    for view, (df, df_trig, files, n_gram) in views.items():
        for term, count in df.items():
            ratio = count / n if n else 0.0
            is_declared = term in declared
            if ratio < args.info_threshold and not is_declared:
                continue
            toks = term.split()
            is_expected = (term in expected_terms
                           or any(t in expected_terms for t in toks)
                           or " ".join(toks) in expected_terms)
            # a term made only of function words, or ending in one, is a
            # fragment of a phrase rather than a describable attribute
            all_fn = all(t in FUNCTION_WORDS for t in toks)
            ends_fn = toks[-1] in FUNCTION_WORDS
            stopword_fragment = all_fn or (len(toks) > 1 and ends_fn)
            fragment_reason = ("relational word" if any(t in CONNECTORS for t in toks)
                               else "function word")

            if ratio >= args.critical_threshold:
                sev = SEV_CRITICAL
            elif ratio >= args.warn_threshold:
                sev = SEV_WARNING
            else:
                sev = SEV_INFO

            # a --fuse declaration covers the phrase itself and every fragment of
            # it, in both directions: --fuse "red scarf" also silences
            # 'red', 'scarf' and 'bright red silk scarf'
            is_fused = any(is_contiguous_in(spec, toks) or is_contiguous_in(toks, spec)
                           for spec in fuse_specs)

            flagged = True
            reason = None
            if is_expected:
                sev, flagged, reason = SEV_EXPECTED, False, "declared trigger/class word"
            elif is_fused:
                sev, flagged, reason = SEV_INTENDED, False, "declared --fuse"
            elif stopword_fragment and not args.no_stopwords:
                flagged, reason = False, fragment_reason

            p_given = (df_trig[term] / n_trig) if n_trig else 0.0
            rows.append({
                "term": term,
                "view": view,
                "views": [view],
                "n": n_gram,
                "size": len(toks),
                "df": count,
                "df_ratio": ratio,
                "p_given_trigger": p_given,
                "severity": sev,
                "flagged": flagged,
                "suppressed_reason": reason,
                "subsumed_by": None,
                "declared": is_declared,
                "files": sorted(files[term]),
            })

    rows = merge_views(rows)
    rows.extend(declared_rows(captions, declared, {r["term"] for r in rows},
                              trigger_stems, n, n_trig))
    mark_subsumed(rows)
    rows.sort(key=lambda r: (SEV_ORDER[r["severity"]], r["subsumed_by"] is not None,
                             -r["df_ratio"], -r["size"], r["term"]))
    return {
        "n_captions": n,
        "n_with_trigger": n_trig,
        "rows": rows,
        "flagged": [r for r in rows if r["flagged"]],
        "primary": [r for r in rows if r["flagged"] and not r["subsumed_by"]],
        # kept out of the flag list by the function-word filter: reported as a
        # one-line footnote so a hidden 60% term is never silently hidden
        "suppressed": [r for r in rows
                       if not r["flagged"] and not r["subsumed_by"]
                       and r["severity"] in (SEV_CRITICAL, SEV_WARNING, SEV_INFO)],
        "intended": [r for r in rows if r["severity"] == SEV_INTENDED
                     and not r["subsumed_by"]],
    }

def merge_views(rows):
    """The same term seen at the same document frequency in several views is one
    finding, not several. Collapse them and keep the view list."""
    merged = {}
    for r in rows:
        key = (r["term"], r["df"])
        if key in merged:
            merged[key]["views"].append(r["view"])
        else:
            merged[key] = r
    for r in merged.values():
        order = {"segment": 0, "trigram": 1, "bigram": 2, "unigram": 3}
        r["views"] = sorted(set(r["views"]), key=lambda v: order.get(v, 9))
        r["view"] = "+".join(r["views"])
    return list(merged.values())

def mark_subsumed(rows):
    """'soft' at 93% and 'soft paper texture' at 93% are the same finding seen at
    two resolutions. Attribute it to the longest phrase; the fragments stay in
    the table but do not get their own interpretation block."""
    by_size = sorted(rows, key=lambda r: -r["size"])
    for small in by_size:
        if small["size"] == 0:
            continue
        for big in by_size:
            if big is small or big["size"] <= small["size"] or big["df"] != small["df"]:
                continue
            # never roll a flagged term under a term that is itself excluded from
            # flagging: 'woman' must not disappear under an EXPECTED 'sks woman'
            if small["flagged"] and not big["flagged"]:
                continue
            if is_contiguous_in(small["term"].split(), big["term"].split()):
                small["subsumed_by"] = big["term"]
                break

def is_bare_trigger_set(captions, trigger, class_words):
    """True when every caption is the trigger (plus declared class words) and
    nothing else.

    That is a real captioning style, not a defect: you write only the trigger
    and let the images carry everything. It produces byte-identical captions and
    a type-token ratio near zero by construction, so the duplicate and diversity
    checks would otherwise fail a set that is exactly what its author intended.
    Detected rather than declared with a flag - there is no ambiguity to resolve
    once every caption is literally the same declared tokens.
    """
    declared = set(tokenize(trigger))
    for cw in class_words or []:
        declared.update(tokenize(cw))
    if not declared:
        return False
    usable = [c for c in captions if not c.empty]
    if not usable:
        return False
    return all(set(c.tokens) <= declared for c in usable)

def check_redundancy(captions, jaccard_threshold=0.9, bare_trigger=False):
    exact = defaultdict(list)
    for c in captions:
        key = " ".join(c.tokens)
        if key:
            exact[key].append(c.stem)
    dup_groups = [{"caption": k, "files": v} for k, v in exact.items() if len(v) > 1]
    dup_groups.sort(key=lambda g: -len(g["files"]))

    near = []
    usable = [c for c in captions if c.token_set]
    seen_exact = {frozenset(g["files"]) for g in dup_groups}
    for i in range(len(usable)):
        a = usable[i]
        for j in range(i + 1, len(usable)):
            b = usable[j]
            if " ".join(a.tokens) == " ".join(b.tokens):
                continue
            union = len(a.token_set | b.token_set)
            if not union:
                continue
            jac = len(a.token_set & b.token_set) / union
            if jac >= jaccard_threshold:
                near.append({"a": a.stem, "b": b.stem, "jaccard": jac})
    near.sort(key=lambda p: -p["jaccard"])

    findings = []
    if dup_groups and bare_trigger:
        findings.append((SEV_INFO,
                         "%d group(s) of byte-identical captions - bare-trigger set, "
                         "identical by construction" % len(dup_groups),
                         ["%s  <-  %s" % (", ".join(g["files"]), shorten(g["caption"], 70))
                          for g in dup_groups]))
    elif dup_groups:
        findings.append((SEV_CRITICAL,
                         "%d group(s) of byte-identical captions" % len(dup_groups),
                         ["%s  <-  %s" % (", ".join(g["files"]), shorten(g["caption"], 70))
                          for g in dup_groups]))
    if near and not bare_trigger:
        findings.append((SEV_WARNING,
                         "%d near-duplicate caption pair(s) (Jaccard >= %.2f)"
                         % (len(near), jaccard_threshold),
                         ["%s ~ %s  (%.2f)" % (p["a"], p["b"], p["jaccard"]) for p in near[:40]]))
    return {"exact": dup_groups, "near": near, "threshold": jaccard_threshold,
            "bare_trigger": bare_trigger, "findings": findings, "seen": seen_exact}

def check_distribution(captions, bare_trigger=False):
    lengths = [len(c.tokens) for c in captions if not c.empty]
    all_tokens = [t for c in captions for t in c.tokens]
    counts = Counter(all_tokens)
    total = len(all_tokens)
    unique = len(counts)
    hapax = sum(1 for v in counts.values() if v == 1)
    content = [t for t in all_tokens if t not in STOPWORDS]
    content_unique = len(set(content))

    stats = {
        "min": min(lengths) if lengths else 0,
        "max": max(lengths) if lengths else 0,
        "median": statistics.median(lengths) if lengths else 0,
        "mean": statistics.fmean(lengths) if lengths else 0.0,
        "stdev": statistics.stdev(lengths) if len(lengths) > 1 else 0.0,
        "total_tokens": total,
        "unique_tokens": unique,
        "type_token_ratio": (unique / total) if total else 0.0,
        "hapax": hapax,
        "hapax_ratio": (hapax / unique) if unique else 0.0,
        "content_unique": content_unique,
    }

    outliers = []
    if stats["stdev"] > 0:
        for c in captions:
            if c.empty:
                continue
            z = (len(c.tokens) - stats["mean"]) / stats["stdev"]
            if abs(z) >= 2.0:
                outliers.append({"file": c.stem, "tokens": len(c.tokens), "z": z})
    outliers.sort(key=lambda o: -abs(o["z"]))

    findings = []
    if outliers:
        findings.append((SEV_INFO,
                         "%d caption length outlier(s) (|z| >= 2)" % len(outliers),
                         ["%s: %d tokens (z=%+.1f)" % (o["file"], o["tokens"], o["z"])
                          for o in outliers[:20]]))
    if stats["type_token_ratio"] and bare_trigger:
        findings.append((SEV_INFO,
                         "bare-trigger set: type-token ratio %.3f is the trigger "
                         "repeated, not thin prose" % stats["type_token_ratio"],
                         ["%d unique token(s) over %d total, all of them declared"
                          % (unique, total),
                          "nothing to diversify here: the images carry every "
                          "attribute, and no wording exists that could vary"]))
    elif stats["type_token_ratio"] and stats["type_token_ratio"] < 0.25:
        findings.append((SEV_WARNING,
                         "low vocabulary diversity: type-token ratio %.3f"
                         % stats["type_token_ratio"],
                         ["%d unique tokens over %d total; %d appear exactly once"
                          % (unique, total, hapax),
                          "low diversity predicts brittle prompts: the model has seen "
                          "few ways of saying anything, so paraphrases at inference "
                          "land off-distribution"]))
    stats["outliers"] = outliers
    stats["bare_trigger"] = bare_trigger
    stats["findings"] = findings
    return stats

def infer_trigger(captions):
    """Best-effort guess when --trigger is not given.

    A trigger is a token present in (almost) every caption that does not look
    like a normal English word: digits mixed into letters, embedded hyphens or
    underscores, or simply absent from the function-word list while sitting at
    ~100% document frequency. Reported as INFERRED, never silently trusted.
    """
    n = len(captions)
    if not n:
        return None
    df = Counter()
    for c in captions:
        df.update(set(c.tokens))
    best = None
    for tok, count in df.items():
        ratio = count / n
        if ratio < 0.9 or tok in STOPWORDS or len(tok) < 3:
            continue
        odd = bool(re.search(r"\d", tok)) or "-" in tok or "_" in tok
        score = ratio + (1.0 if odd else 0.0) + (0.2 if len(tok) <= 8 else 0.0)
        if best is None or score > best[0]:
            best = (score, tok)
    return best[1] if best else None
