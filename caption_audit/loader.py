"""Reading a directory of images and sidecar caption files."""

import os

from .constants import CAPTION_EXT, IMAGE_EXTS
from .text import segments, tokenize


class Caption:
    __slots__ = ("stem", "path", "text", "tokens", "segments", "token_set",
                 "seg_tokens", "empty", "encoding_error", "has_image", "image_path")

    def __init__(self, stem, path):
        self.stem = stem
        self.path = path
        self.text = ""
        self.tokens = []
        self.segments = []
        self.seg_tokens = []
        self.token_set = frozenset()
        self.empty = False
        self.encoding_error = None
        self.has_image = False
        self.image_path = None

def scan_dir(directory, images_dir=None, recursive=False):
    """Pair files by stem, keeping the relative folder in recursive scans."""
    def walk(root, other):
        if recursive:
            # Nested roots must not index one file under two different keys.
            exclude = os.path.normcase(os.path.abspath(other)) if other else None
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
                if exclude:
                    dirnames[:] = [d for d in dirnames if os.path.normcase(
                        os.path.abspath(os.path.join(dirpath, d))) != exclude]
                prefix = os.path.relpath(dirpath, root).replace(os.sep, "/")
                for fn in filenames:
                    if not fn.startswith("."):
                        key = fn if prefix == "." else prefix + "/" + fn
                        yield key, os.path.join(dirpath, fn)
        else:
            for fn in sorted(os.listdir(root)):
                p = os.path.join(root, fn)
                if not fn.startswith(".") and os.path.isfile(p):
                    yield fn, p

    cap_paths, img_paths = {}, {}
    for fn, p in walk(directory, images_dir):
        stem, ext = os.path.splitext(fn)
        ext = ext.lower()
        if ext == CAPTION_EXT:
            cap_paths[stem] = p
        elif ext in IMAGE_EXTS:
            img_paths[stem] = p

    if images_dir:
        for fn, p in walk(images_dir, directory):
            stem, ext = os.path.splitext(fn)
            if ext.lower() in IMAGE_EXTS:
                img_paths.setdefault(stem, p)

    captions = []
    for stem in sorted(cap_paths):
        c = Caption(stem, cap_paths[stem])
        try:
            with open(c.path, "rb") as fh:
                raw = fh.read()
        except OSError as e:
            c.encoding_error = "unreadable: %s" % e
            raw = b""
        if raw.startswith(b"\xef\xbb\xbf"):
            c.encoding_error = "UTF-8 BOM present"
            raw = raw[3:]
        try:
            c.text = raw.decode("utf-8")
        except UnicodeDecodeError as e:
            c.encoding_error = "not valid UTF-8 (byte %d)" % e.start
            c.text = raw.decode("utf-8", errors="replace")
        if not c.text.strip():
            c.empty = True
        c.tokens = tokenize(c.text)
        c.token_set = frozenset(c.tokens)
        c.segments = segments(c.text)
        c.seg_tokens = [tokenize(s) for s in c.segments]
        c.has_image = stem in img_paths
        c.image_path = img_paths.get(stem)
        captions.append(c)

    orphan_images = sorted(s for s in img_paths if s not in cap_paths)
    return captions, img_paths, orphan_images
