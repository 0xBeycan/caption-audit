"""Shared constants: severity levels, file extensions, function words."""

import re

VERSION = "1.2.0"

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")

CAPTION_EXT = ".txt"

STOPWORDS = frozenset("""
a an the of on in at to from by with without for and or but nor so yet as
is are was were be been being am it its it's this that these those there here
he she they them his her their our your my me i you we us him
into onto over under above below near beside between among through during
while when where which who whom whose what why how
not no yes very quite rather more most less least much many few
some any each every other another same such own
do does did done doing have has had having will would shall should can could
may might must
up down out off again further then once
s t d ll m o re ve y
""".split())

SEV_CRITICAL = "CRITICAL"

SEV_WARNING = "WARNING"

SEV_INFO = "INFO"

SEV_INTENDED = "INTENDED"

SEV_EXPECTED = "EXPECTED"

SEV_ORDER = {SEV_CRITICAL: 0, SEV_WARNING: 1, SEV_INFO: 2,
             SEV_INTENDED: 3, SEV_EXPECTED: 4}

TOKEN_RE = re.compile(r"[0-9a-zÀ-ɏ][0-9a-zÀ-ɏ'’_-]*")

SEGMENT_RE = re.compile(r"[,;\n\r]+|\.\s|\.$")
