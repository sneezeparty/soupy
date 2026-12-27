"""Year-end Wrapped decks: the folder of finished slides the Wrapped cog hands out.

The decks are made elsewhere and never live in this repository: they are real
members' stats. ``WRAPPED_DIR`` points at their folder, and its ``wrapped.json``
says what is in it::

    {
      "title": "Example Wrapped 2026",
      "intro": "A year of the example server.",
      "open_prompt": "Tap the button to open yours.",
      "no_deck": "No deck of your own this time.",
      "server": [{"file": "server/01_cover.png", "label": "Cover"}],
      "members": {
        "123456789012345678": {
          "name": "examplemember",
          "slides": [{"file": "examplemember/01_cover.png", "label": "Cover"}]
        }
      }
    }

``file`` paths are relative to the folder and must stay inside it. Only
``server`` and ``members`` are required. The file is read on every use, so a
re-rendered deck goes out without a restart.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

MANIFEST = "wrapped.json"
# Discord takes at most this many files in one message.
MAX_FILES = 10


class WrappedError(Exception):
    """The decks can't be read; the message says what to fix.

    It names files relative to the folder, never by full path, since the owner
    may see it in a channel.
    """


@dataclass(frozen=True)
class Slide:
    path: Path
    label: str


@dataclass(frozen=True)
class Deck:
    name: str
    slides: Tuple[Slide, ...]


@dataclass(frozen=True)
class Wrapped:
    title: str
    server: Deck
    members: Dict[int, Deck] = field(default_factory=dict)
    intro: str = ""
    open_prompt: str = "🎁 Tap the button to open yours. Only you can see it until you post it."
    no_deck: str = "You don't have a deck of your own this year."


def load(folder: Path) -> Wrapped:
    """Read ``wrapped.json`` in ``folder`` and check that every slide is there."""
    folder = Path(folder).expanduser()
    manifest = folder / MANIFEST
    try:
        raw = json.loads(manifest.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise WrappedError(f"{MANIFEST} is missing from WRAPPED_DIR") from None
    except (OSError, ValueError) as exc:
        raise WrappedError(f"{MANIFEST} can't be read: {exc}") from None
    if not isinstance(raw, dict):
        raise WrappedError(f"{MANIFEST} should hold one JSON object")

    root = folder.resolve()
    server = Deck("server", _slides(raw.get("server"), root, "server"))
    members: Dict[int, Deck] = {}
    for key, entry in (raw.get("members") or {}).items():
        try:
            uid = int(key)
        except ValueError:
            raise WrappedError(f"member key {key!r} is not a Discord user ID") from None
        if not isinstance(entry, dict):
            raise WrappedError(f"member {key} should be an object with name and slides")
        name = str(entry.get("name") or key)
        members[uid] = Deck(name, _slides(entry.get("slides"), root, name))

    wrapped = Wrapped(title=str(raw.get("title") or "Wrapped"), server=server, members=members)
    texts = {k: str(raw[k]) for k in ("intro", "open_prompt", "no_deck") if raw.get(k)}
    return dataclasses.replace(wrapped, **texts)


def _slides(entries, root: Path, owner: str) -> Tuple[Slide, ...]:
    if not isinstance(entries, list) or not entries:
        raise WrappedError(f"{owner}: no slides listed")
    slides: List[Slide] = []
    for n, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or not entry.get("file"):
            raise WrappedError(f"{owner}: slide {n} has no file")
        path = (root / str(entry["file"])).resolve()
        if not path.is_relative_to(root):
            raise WrappedError(f"{owner}: slide {n} ({entry['file']}) is outside the Wrapped folder")
        if not path.is_file():
            raise WrappedError(f"{owner}: slide {n} ({entry['file']}) is missing")
        slides.append(Slide(path, str(entry.get("label") or f"Slide {n}")))
    return tuple(slides)


def batches(count: int, size: int = MAX_FILES) -> List[range]:
    """Split ``count`` slides into as few messages as fit, as even as possible.

    Eleven slides go out as six and five, not ten and a lonely one.
    """
    if count <= 0:
        return []
    groups = -(-count // size)
    base, extra = divmod(count, groups)
    out: List[range] = []
    start = 0
    for g in range(groups):
        end = start + base + (1 if g < extra else 0)
        out.append(range(start, end))
        start = end
    return out
