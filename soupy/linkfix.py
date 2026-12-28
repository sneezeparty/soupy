"""Which links in a message Discord can't show properly, and the fixer link to post instead.

Two things are worth fixing. A video: Instagram and Facebook give Discord
nothing to show (no preview at all, or a "log in" card), and X's own preview of
a video tweet is a still that opens the tweet in a browser. And an X post with
several photos: Discord's own preview of it shows the first one only. Fixer
sites serve the same post with a video Discord plays in the chat, or every
photo: ``instagram.com/reel/X`` becomes ``oginstagram.com/reel/X``. A text
post, or a post with one photo, is left alone, preview or not. Fixer sites die
every year or so, which is why the domain for each site is a setting,
``LINK_FIX_SITES``.

The cog (``soupy.cogs.linkfix``) waits for Discord to build a message's
previews, describes each one as a :class:`Preview`, and asks :func:`not_playing`
which links have no playing video. Then it reads each one's fixer page the way
Discord would, and :func:`is_video_page` says whether there is a video to play.
:func:`photo_gaps` says which X links show at most one photo; the fixer's JSON
for the post says how many it has (:func:`photo_count`). Nothing here touches
Discord or the network.

A link is left alone when it is:

* wrapped in ``<...>`` (the poster turned its preview off), spoilered, or in code;
* not a post (a profile page, an Instagram share link the fixer can't read);
* already on the fixer site we would use (re-posting it would change nothing).

A link on another fixer site counts like the site itself: if its video doesn't
play (that fixer is dead), it is rewritten to the current one.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit

logger = logging.getLogger(__name__)

MAX_LINKS = 5

# Discord's own preview of an X post shows its first photo; a fixer shows them
# all (checked Dec 2026). Worth a fix from this many photos.
MIN_PHOTOS = 2
# Where each X fixer serves a post as JSON, for its photo count. With a fixer
# not listed here, X posts with several photos aren't fixed.
PHOTO_APIS: Dict[str, str] = {
    "fxtwitter.com": "https://api.fxtwitter.com/status/{id}",
    "fixupx.com": "https://api.fxtwitter.com/status/{id}",
    "vxtwitter.com": "https://api.vxtwitter.com/Twitter/status/{id}",
    "fixvx.com": "https://api.vxtwitter.com/Twitter/status/{id}",
}


@dataclass(frozen=True)
class Site:
    name: str
    hosts: Tuple[str, ...]  # the site's own domains
    mirrors: "re.Pattern[str]"  # fixer domains people already post for this site
    posts: Tuple["re.Pattern[str]", ...]  # matched against "host/path?query"; group 1 is the post id
    default_fixer: str
    keep_params: FrozenSet[str] = frozenset()
    short_subdomains: FrozenSet[str] = frozenset()  # kept on the fixer: vt.tiktok.com -> vt.tnktok.com


SITES: Tuple[Site, ...] = (
    Site(
        "instagram",
        ("instagram.com",),
        re.compile(r"(?:^|\.)(?:[a-z]+instagram|instagram[a-z]+)\.com$"),
        # /share/ links are left alone: the fixer can't read them (404 when tried, Nov 2026).
        (re.compile(r"^[^/]+/(?:(?!share/)[\w.]+/)?(?:p|reels?|tv)/([\w-]+)"),),
        "oginstagram.com",
        keep_params=frozenset({"img_index"}),
    ),
    Site(
        "x",
        ("x.com", "twitter.com"),
        re.compile(r"(?:^|\.)(?:fxtwitter|vxtwitter|fixupx|fixvx|twittpr)\.com$"),
        (re.compile(r"^[^/]+/(?:\w+|i(?:/web)?)/status(?:es)?/(\d+)"),),
        "fxtwitter.com",
    ),
    Site(
        "bluesky",
        ("bsky.app",),
        re.compile(r"(?:^|\.)(?:fxbsky|bskx|bskye|bskyx|vxbsky)\.app$"),
        (re.compile(r"^[^/]+/profile/[^/]+/post/([a-z0-9]+)"),),
        "bskx.app",
    ),
    Site(
        "reddit",
        ("reddit.com",),
        re.compile(r"(?:^|\.)(?:rxddit|vxreddit)\.com$"),
        (
            re.compile(r"^[^/]+/(?:r|u|user)/[\w-]+/comments/([a-z0-9]+)"),
            re.compile(r"^[^/]+/r/\w+/s/(\w+)"),
        ),
        "vxreddit.com",
    ),
    Site(
        "tiktok",
        ("tiktok.com",),
        re.compile(r"(?:^|\.)(?:tnktok|kktiktok|vxtiktok|tfxktok|tiktxk)\.com$"),
        (
            re.compile(r"^[^/]+/@[\w.-]+/(?:video|photo)/(\d+)"),
            re.compile(r"^[^/]+/t/(\w+)"),
            re.compile(r"^(?:vt|vm)\.[^/]+/(\w+)"),
        ),
        "tnktok.com",
        short_subdomains=frozenset({"vt", "vm"}),
    ),
    Site(
        "facebook",
        ("facebook.com",),
        re.compile(r"(?:^|\.)(?:facebed|fxfb|facebookez)\.com$"),
        (
            re.compile(r"^[^/]+/share/[a-z]/(\w+)"),
            re.compile(r"^[^/]+/(?:[\w.]+/)?(?:reel|videos|posts)/([\w.]+)"),
            re.compile(r"^[^/]+/watch/?\?(?:.*&)?v=(\d+)"),
            re.compile(r"^[^/]+/(?:permalink|story)\.php\?(?:.*&)?story_fbid=(\w+)"),
        ),
        "facebed.com",
        keep_params=frozenset({"v", "story_fbid", "id", "fbid"}),
    ),
)
_BY_NAME = {s.name: s for s in SITES}

DEFAULT_SITES = ", ".join(f"{s.name}={s.default_fixer}" for s in SITES)

# Subdomains that mean nothing to the fixer (www.x.com, m.facebook.com, old.reddit.com).
_NOISE_SUBDOMAIN = re.compile(r"^(?:www|m|mobile|old|new|np)\.")

_URL = re.compile(r"<?https?://[^\s<>|()\[\]]+>?", re.I)
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
_SPOILER = re.compile(r"\|\|.*?\|\|", re.S)
_EMBED_NOTE = re.compile(r"\[Embed [^\]]*\]?")


@dataclass(frozen=True)
class Preview:
    """What Discord built for one link (a ``discord.Embed``, flattened)."""

    url: str
    kind: str = "rich"  # "components" is the newer layout fixer sites use, with its media inside
    video: bool = False  # the preview names a video
    video_file: bool = False  # ...and Discord copied the file, so it plays in the chat
    image: bool = False  # the preview shows a picture (a gallery is one preview per picture)


def plays(preview: Preview) -> bool:
    """Whether the preview plays a video in the chat.

    Only a video file Discord copied plays properly (Bluesky's own previews,
    fixer sites). X's own preview of a video tweet names the tweet's page
    instead, which only opens in a browser, and TikTok's own embeds TikTok's
    player, which doesn't play right either. "components" is the newer layout
    fixer sites use; its media sits inside, out of sight, and it plays.
    """
    return preview.kind == "components" or (preview.video and preview.video_file)


@dataclass(frozen=True)
class Link:
    url: str
    site: Site
    post_id: str
    on_mirror: bool


@lru_cache(maxsize=8)
def parse_sites(raw: str) -> Dict[str, str]:
    """``"instagram=oginstagram.com, x=fxtwitter.com"`` -> ``{"instagram": "oginstagram.com", ...}``.

    Empty means every site with its default fixer. A site left out is not fixed.
    """
    raw = (raw or "").strip() or DEFAULT_SITES
    out: Dict[str, str] = {}
    for part in raw.split(","):
        name, _, fixer = part.partition("=")
        name, fixer = name.strip().lower(), fixer.strip().lower()
        fixer = re.sub(r"^https?://", "", fixer).strip("/")
        if name not in _BY_NAME:
            if name:
                logger.warning("LINK_FIX_SITES: unknown site %r (known: %s)", name, ", ".join(_BY_NAME))
            continue
        if fixer:
            out[name] = fixer
    return out


def _host_path(url: str) -> Optional[Tuple[str, str, str, str]]:
    """``(host, normalized host, path, query)``, or None when it isn't a web address."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if not host:
        return None
    return host, _NOISE_SUBDOMAIN.sub("", host), parts.path or "/", parts.query


def _on(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def site_of(url: str, fixers: Dict[str, str]) -> Optional[Tuple[Site, bool]]:
    """The site a URL is a link to, and whether it is on a fixer site. Disabled sites are None."""
    hp = _host_path(url)
    if hp is None:
        return None
    _host, host, _path, _query = hp
    for site in SITES:
        if site.name not in fixers:
            continue
        if any(_on(host, d) for d in site.hosts):
            return site, False
        if site.mirrors.search(host) or _on(host, fixers[site.name]):
            return site, True
    return None


def post_id(url: str, site: Site) -> Optional[str]:
    hp = _host_path(url)
    if hp is None:
        return None
    _host, host, path, query = hp
    target = f"{host}{path}" + (f"?{query}" if query else "")
    for pattern in site.posts:
        m = pattern.match(target)
        if m:
            return m.group(1)
    return None


def find_links(content: str, fixers: Dict[str, str]) -> List[Link]:
    """Links to posts on an enabled site, in order, without repeats (at most ``MAX_LINKS``)."""
    if not content or "http" not in content:
        return []
    text = _SPOILER.sub(" ", _CODE.sub(" ", content))
    out: List[Link] = []
    seen = set()
    for raw in _URL.findall(text):
        if raw.startswith("<"):
            continue  # <https://...> turns the preview off on purpose
        url = raw.rstrip(">").rstrip(".,!?;:'\"")
        found = site_of(url, fixers)
        if not found:
            continue
        site, on_mirror = found
        pid = post_id(url, site)
        if not pid or (site.name, pid) in seen:
            continue
        seen.add((site.name, pid))
        out.append(Link(url, site, pid, on_mirror))
        if len(out) >= MAX_LINKS:
            break
    return out


def rewrite(link: Link, fixer: str) -> Optional[str]:
    """The same post on the fixer site, without tracking parameters. None when it is already there."""
    hp = _host_path(link.url)
    if hp is None:
        return None
    host, normalized, path, query = hp
    if _on(host, fixer):
        return None
    sub = normalized.split(".", 1)[0]
    new_host = f"{sub}.{fixer}" if sub in link.site.short_subdomains else fixer
    kept = [(k, v) for k, v in parse_qsl(query, keep_blank_values=True) if k in link.site.keep_params]
    return f"https://{new_host}{path}" + (f"?{urlencode(kept)}" if kept else "")


def not_playing(links: Sequence[Link], previews: Sequence[Preview], fixers: Dict[str, str]) -> List[str]:
    """The fixer link for each link whose post has no preview playing a video.

    Most of these are text or photo posts with nothing to fix; the fixer's page
    says which are videos (:func:`is_video_page`).
    """
    out: List[str] = []
    for link in links:
        mine = _previews_of(link, links, previews, fixers)
        if any(plays(p) for p in mine):
            continue
        fixed = rewrite(link, fixers[link.site.name])
        if fixed and fixed not in out:
            out.append(fixed)
    return out


def photo_gaps(links: Sequence[Link], previews: Sequence[Preview], fixers: Dict[str, str]) -> List[Tuple[str, str]]:
    """``(fixer link, the fixer's JSON for the post)`` for each X link whose preview shows under two photos.

    Only links to X itself: a link already on a fixer shows every photo. Most
    of these are text posts or have one photo; :func:`photo_count` on the JSON
    says which have more.
    """
    fixer = fixers.get("x", "")
    api = PHOTO_APIS.get(fixer)
    if api is None:
        return []
    out: List[Tuple[str, str]] = []
    for link in links:
        if link.site.name != "x" or link.on_mirror:
            continue
        mine = _previews_of(link, links, previews, fixers)
        if sum(1 for p in mine if p.image) >= MIN_PHOTOS or any(plays(p) for p in mine):
            continue
        fixed = rewrite(link, fixer)
        if fixed and all(fixed != f for f, _ in out):
            out.append((fixed, api.format(id=link.post_id)))
    return out


def photo_count(data: object) -> int:
    """How many photos a post has, from a fixer's JSON (FxTwitter's or vxTwitter's shape). 0 when unreadable."""
    if not isinstance(data, dict):
        return 0
    tweet = data.get("tweet")
    if isinstance(tweet, dict):
        media = tweet.get("media")
        photos = media.get("photos") if isinstance(media, dict) else None
        return len(photos) if isinstance(photos, list) else 0
    media = data.get("media_extended")
    if not isinstance(media, list):
        return 0
    return sum(1 for m in media if isinstance(m, dict) and m.get("type") == "image")


_META_TAG = re.compile(r"<meta\b[^>]*>", re.I)
_ATTR = re.compile(r"""([\w:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""")
_VIDEO_TAGS = frozenset({"og:video", "og:video:url", "og:video:secure_url", "twitter:player:stream"})


def is_video_page(html: str) -> bool:
    """Whether a fixer page, as served to Discord, carries a video.

    Most fixers name the file in ``og:video``; fxtwitter only marks its card as
    a player and hands Discord the video separately.
    """
    for tag in _META_TAG.findall(html or ""):
        attrs = {m.group(1).lower(): next(g for g in m.groups()[1:] if g is not None) for m in _ATTR.finditer(tag)}
        key = (attrs.get("property") or attrs.get("name") or "").lower()
        value = attrs.get("content", "").strip().lower()
        if not value:
            continue
        if key in _VIDEO_TAGS or (key == "og:type" and value.startswith("video")):
            return True
        if key == "twitter:card" and value == "player":
            return True
    return False


def _previews_of(
    link: Link, links: Sequence[Link], previews: Sequence[Preview], fixers: Dict[str, str]
) -> List[Preview]:
    mine = [p for p in previews if _same_post(p.url, link, fixers)]
    if not mine and sum(1 for other in links if other.site is link.site) == 1:
        # One link to this site: Discord may have filed its preview under the
        # resolved address (a short link's full one), so any preview from the site is its.
        mine = [p for p in previews if (site_of(p.url, fixers) or (None,))[0] is link.site]
    return mine


def _same_post(url: str, link: Link, fixers: Dict[str, str]) -> bool:
    found = site_of(url, fixers)
    return bool(found) and found[0] is link.site and post_id(url, link.site) == link.post_id


def is_bare_links(text: str) -> bool:
    """True when a message is only links (as Soupy's fix replies are), ignoring the archive's embed notes."""
    tokens = _EMBED_NOTE.sub(" ", text or "").split()
    return bool(tokens) and all(re.match(r"^<?https?://\S+$", t) for t in tokens)
