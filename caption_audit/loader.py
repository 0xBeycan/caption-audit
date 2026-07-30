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
    """Collect caption files and image files, pair them by basename."""
    def walk(root):
        if recursive:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
                for fn in filenames:
                    yield os.path.join(dirpath, fn)
        else:
            for fn in sorted(os.listdir(root)):
                p = os.path.join(root, fn)
                if os.path.isfile(p):
                    yield p

    cap_paths, img_paths = {}, {}
    for p in walk(directory):
        fn = os.path.basename(p)
        if fn.startswith("."):
            continue
        stem, ext = os.path.splitext(fn)
        ext = ext.lower()
        if ext == CAPTION_EXT:
            cap_paths[stem] = p
        elif ext in IMAGE_EXTS:
            img_paths[stem] = p

    if images_dir:
        for p in walk(images_dir):
            fn = os.path.basename(p)
            if fn.startswith("."):
                continue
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
