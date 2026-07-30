"""caption-audit - find the tokens that are fused with your LoRA trigger word.

A token that appears in nearly every caption stops being a describable
attribute. The model cannot tell it apart from the trigger, so it bakes the
concept into the style itself and you can no longer prompt it in or out.
caption-audit measures that before you spend a training run.
"""

from .constants import VERSION as __version__

__all__ = ["__version__", "main", "run"]


def __getattr__(name):
    # keep `import caption_audit` cheap; argparse only loads when the CLI is used
    if name in ("main", "run"):
        from . import cli

        return getattr(cli, name)
    raise AttributeError(name)
