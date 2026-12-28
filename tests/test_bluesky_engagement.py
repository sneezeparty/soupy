"""Tests for what Soupy engages with on Bluesky.

2026-09-20: it quote-posted Jacob Soboroff's post at 15:52 and replied to the
same post at 16:03. Reply discovery filtered on the comment history alone, so a
post it had quote-posted was still a candidate for a reply, and the author
recency block (which spreads engagement across accounts) didn't count
quote-posts either.
"""

from __future__ import annotations

from soupy import slop
from soupy.cogs import bluesky

SOBOROFF = "at://did:plc:dw2ayzj7ay2s3zo52rpzx4u5/app.bsky.feed.post/3mvvrgirq5s2c"
HISTORY = {
    "comments": [
        {"post_uri": "at://did:plc:aaa/app.bsky.feed.post/1", "ts": "2026-09-05T13:54:22+00:00"},
    ],
    "reposts": [
        {"post_uri": SOBOROFF, "ts": "2026-09-20T22:52:15+00:00"},
    ],
}


def test_a_quote_posted_post_is_not_offered_for_a_reply():
    assert SOBOROFF in bluesky._engaged_uris(HISTORY)
    assert "at://did:plc:aaa/app.bsky.feed.post/1" in bluesky._engaged_uris(HISTORY)


def test_engaged_uris_survives_junk_history():
    assert bluesky._engaged_uris({}) == set()
    assert bluesky._engaged_uris({"comments": ["junk", {}, {"post_uri": ""}]}) == set()


def test_recent_authors_count_quote_posts_and_come_back_newest_first():
    authors = bluesky._recent_engagement_authors(HISTORY)
    assert [did for did, _ts in authors] == ["did:plc:dw2ayzj7ay2s3zo52rpzx4u5", "did:plc:aaa"]
    assert bluesky._recent_engagement_authors({"reposts": [{"post_uri": "not-a-uri"}]}) == []


# ---------------------------------------------------------------------------
# Link-card thumbnails
# ---------------------------------------------------------------------------

# The og:image URL is written into the page with HTML entities. Fetched verbatim,
# "?auth=sig&amp;width=1200" is a different URL than the signature covers, and the CDN
# answers HTTP 400 (Gray TV, 2026-09-20), so the post went out with no thumbnail.
SIGNED = '<meta property="og:image" content="https://cdn.example.com/a.jpg?auth=sig&amp;width=1200"/>'


def test_the_share_image_url_is_entity_decoded():
    assert (
        bluesky._extract_image_url(SIGNED, "https://example.com/story")
        == "https://cdn.example.com/a.jpg?auth=sig&width=1200"
    )


def test_og_image_wins_over_twitter_image_and_relative_paths_resolve():
    page = '<meta name="twitter:image" content="/second.jpg"><meta property="og:image" content="/first.jpg">'
    assert bluesky._extract_image_url(page, "https://example.com/news/story") == "https://example.com/first.jpg"


def test_no_image_tags_means_no_thumbnail():
    assert bluesky._extract_image_url("<html><title>MSN</title></html>", "https://www.msn.com/x") is None
    assert bluesky._extract_image_url("", "https://example.com") is None


# ---------------------------------------------------------------------------
# Drafts: what gets posted, and what never does
# ---------------------------------------------------------------------------


def test_a_draft_is_cut_at_a_sentence_end_never_mid_thought():
    long_two = "the waiver cleared in a week. " + "and then the donors got their hearing " * 8
    assert bluesky._finish_draft(long_two) == "the waiver cleared in a week."
    # 2026-10-10: cut at a space, it went out ending "because that is where the".
    one_run_on = "they cut the aid budget " * 20
    assert bluesky._finish_draft(one_run_on) == ""


def test_a_draft_loses_labels_dashes_and_quotes_and_short_ones_are_dropped():
    raw = '"reply: ignore this line\nthe waiver cleared — a week after the donation"'
    assert bluesky._finish_draft(raw) == "the waiver cleared , a week after the donation"
    assert bluesky._finish_draft("ok") == ""
    assert bluesky._finish_draft("") == ""


def test_drafts_without_a_final_period_keep_their_last_sentence():
    # Soupy writes lowercase lines that often end without a period; that's a whole thought.
    assert bluesky._finish_draft("they knew. they signed it anyway") == "they knew. they signed it anyway"


def test_post_age_reads_indexed_at_then_created_at():
    from datetime import datetime, timezone

    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    assert bluesky._post_age_hours({"indexedAt": "2026-12-27T09:00:00.000Z"}, now) == 3
    assert bluesky._post_age_hours({"record": {"createdAt": "2026-12-25T12:00:00Z"}}, now) == 48
    assert bluesky._post_age_hours({}, now) is None
    assert bluesky._post_age_hours({"indexedAt": "not a date"}, now) is None


def test_the_day_is_the_local_one(monkeypatch):
    monkeypatch.setenv("TIMEZONE", "America/Los_Angeles")
    from soupy.settings import settings

    settings.reload()
    try:
        # 5 pm in Los Angeles is already tomorrow in UTC.
        assert bluesky._local_day("2026-12-28T01:00:00+00:00") == "2026-12-27"
        assert bluesky._local_day("junk") is None
    finally:
        monkeypatch.undo()
        settings.reload()


def test_recent_own_posts_mix_every_kind_in_time_order():
    history = {
        "comments": [{"comment": "reply", "ts": "2026-12-02T00:00:00+00:00"}],
        "posts": [{"text": "post", "ts": "2026-12-03T00:00:00+00:00"}],
        "reposts": [{"commentary": "quote", "ts": "2026-12-01T00:00:00+00:00"}, "junk"],
    }
    assert bluesky._recent_own_posts(history) == ["quote", "reply", "post"]
    assert bluesky._recent_own_posts(history, limit=1) == ["post"]
    assert "YOUR LAST FEW POSTS" in bluesky._recent_block(history)
    assert bluesky._recent_block({}) == ""


def test_each_draft_gets_its_own_way_in():
    for moves in (bluesky.REPLY_MOVES, bluesky.POST_MOVES):
        # Enough for two rounds of three, each angle with its own example.
        assert len(set(moves)) == len(moves) >= 6
        for how, example in moves:
            assert how and example
            assert not slop.slop_tells(example) and not slop.stock_words(example)
    angle = bluesky._angle(bluesky.REPLY_MOVES[0])
    assert bluesky.REPLY_MOVES[0][1] in angle
    assert angle.rstrip().endswith("no reasoning.")


def _drafting(monkeypatch, replies):
    import asyncio

    prompts = []

    async def llm(system, user, **kwargs):
        prompts.append(user)
        return replies.pop(0)

    monkeypatch.setattr(bluesky, "_llm_call", llm)
    drafts = asyncio.run(bluesky._write_drafts("system", "the post", bluesky.REPLY_MOVES, "Reply", []))
    return drafts, prompts


def test_three_drafts_are_enough_when_one_comes_back_clean(monkeypatch):
    drafts, prompts = _drafting(
        monkeypatch,
        ["this is just noise.", "the depot closed in march.", "a convenient memo."],
    )
    assert len(prompts) == 3
    assert drafts == ["the depot closed in march."]
    # Each draft got a different angle.
    assert len({p.split("YOUR ANGLE THIS TIME:")[1] for p in prompts}) == 3


def test_three_more_drafts_when_none_comes_back_clean(monkeypatch):
    drafts, prompts = _drafting(
        monkeypatch,
        ["this is just noise.", "a convenient memo.", "it was quietly filed.", "the depot closed in march.", "", ""],
    )
    assert len(prompts) == 6
    assert len({p.split("YOUR ANGLE THIS TIME:")[1] for p in prompts}) == 6
    assert drafts == ["the depot closed in march."]


def test_the_search_prompt_names_today_not_a_fixed_year():
    assert "{today}" in bluesky.SEARCH_QUERY_FOR_POST_SYSTEM
    assert "2026" not in bluesky.SEARCH_QUERY_FOR_POST_SYSTEM


class _FakeClient:
    did = "did:plc:soupy"

    def __init__(self):
        self.posted = []

    async def auth(self):
        return "token"

    async def create_post(self, *args, **kwargs):
        self.posted.append(args)
        return {"uri": "at://did:plc:soupy/app.bsky.feed.post/1"}

    async def upload_blob(self, *args, **kwargs):
        return None


def _post_pipeline(monkeypatch, verdict, content="the agency signed it. " * 20):
    import asyncio
    from unittest.mock import MagicMock

    async def llm(system, user, **kwargs):
        if system == bluesky.FACT_CHECK_SYSTEM:
            return verdict
        if "Pick the best post" in system:
            return "0"
        return "the agency signed the contract a week after the hearing"

    async def article(url):
        return {"content": content, "title": "Agency signs contract", "resolved_url": url}

    async def same(url):
        return url

    async def no_image(url):
        return None

    async def no_sleep(*_args):
        return None

    monkeypatch.setattr(bluesky, "_llm_call", llm)
    monkeypatch.setattr(bluesky, "_fetch_article", article)
    monkeypatch.setattr(bluesky, "resolve_article_url", same)
    monkeypatch.setattr(bluesky, "_fetch_og_image", no_image)
    monkeypatch.setattr(bluesky, "_save_history", lambda h: None)
    monkeypatch.setattr(bluesky.asyncio, "sleep", no_sleep)
    # Built without __init__, which starts the autonomous loop.
    cog = bluesky.BlueskyEngageCog.__new__(bluesky.BlueskyEngageCog)
    cog.bot = MagicMock()
    cog.history = {"comments": [], "posts": [], "reposts": []}
    cog.bsky = _FakeClient()
    result = asyncio.run(cog._run_original_post_pipeline(article_url="https://news.example/story"))
    return result, cog.bsky.posted


def test_a_post_every_draft_of_which_fails_the_fact_check_is_not_posted(monkeypatch):
    (ok, status, url), posted = _post_pipeline(monkeypatch, "INACCURATE: the article says no such thing")
    assert not ok and posted == []
    assert "fact-check" in status


def test_a_post_that_passes_the_fact_check_is_posted_in_english(monkeypatch):
    (ok, _status, url), posted = _post_pipeline(monkeypatch, "ACCURATE")
    assert ok and len(posted) == 1
    assert url == "https://bsky.app/profile/did:plc:soupy/post/1"


def test_an_article_with_only_a_headline_of_text_is_not_posted(monkeypatch):
    (ok, status, _url), posted = _post_pipeline(monkeypatch, "ACCURATE", content="Agency signs contract. Subscribe.")
    assert not ok and posted == []
    assert "paywall" in status


def test_the_fact_check_verdict_is_its_last_line():
    listed = "the bill restricts chip exports - IN ARTICLE\nchip makers get subsidies - NOT IN ARTICLE\nINACCURATE"
    assert bluesky._fact_check_verdict(listed) == (False, "chip makers get subsidies - NOT IN ARTICLE")
    assert bluesky._fact_check_verdict("the bill restricts chip exports - IN ARTICLE\nACCURATE") == (
        True,
        "ACCURATE",
    )
    assert bluesky._fact_check_verdict("INACCURATE: the article says no such thing")[0] is False
    # A check that gives no verdict fails, so the post isn't sent.
    assert bluesky._fact_check_verdict("the bill restricts chip exports") == (False, "no verdict")
    assert bluesky._fact_check_verdict("")[0] is False


def test_only_quotes_around_the_whole_draft_come_off():
    assert bluesky._finish_draft('"the depot closed in march."') == "the depot closed in march."
    assert bluesky._finish_draft("'they're right about the depot.'") == "they're right about the depot."
    ending_on_a_quote = 'the board sells us the peace of "no new wars."'
    assert bluesky._finish_draft(ending_on_a_quote) == ending_on_a_quote
    assert bluesky._finish_draft('"cuts" and "savings" mean the same thing here.') == (
        '"cuts" and "savings" mean the same thing here.'
    )
    assert bluesky._finish_draft("nobody asked the bus drivers' union") == "nobody asked the bus drivers' union"


def _article_pipeline(monkeypatch, drafts, accurate):
    import asyncio
    from unittest.mock import MagicMock

    queue = list(drafts)
    checked = []

    async def llm(system, user, **kwargs):
        if system == bluesky.FACT_CHECK_SYSTEM:
            post = user.split("Proposed post:\n", 1)[1]
            checked.append(post)
            return "ACCURATE" if post in accurate else "a claim - NOT IN ARTICLE\nINACCURATE"
        if "Pick the best post" in system:
            return "0"
        return queue.pop(0) if queue else ""

    async def article(url):
        return {"content": "the depot closed in march. " * 20, "title": "Depot closes", "resolved_url": url}

    async def same(url):
        return url

    async def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(bluesky, "_llm_call", llm)
    monkeypatch.setattr(bluesky, "_fetch_article", article)
    monkeypatch.setattr(bluesky, "resolve_article_url", same)
    monkeypatch.setattr(bluesky, "_fetch_og_image", nothing)
    monkeypatch.setattr(bluesky, "_save_history", lambda h: None)
    monkeypatch.setattr(bluesky.asyncio, "sleep", nothing)
    cog = bluesky.BlueskyEngageCog.__new__(bluesky.BlueskyEngageCog)
    cog.bot = MagicMock()
    cog.history = {"comments": [], "posts": [], "reposts": []}
    cog.bsky = _FakeClient()
    ok, _status, _url = asyncio.run(cog._run_original_post_pipeline(article_url="https://news.example/depot"))
    return ok, cog.bsky.posted, checked


def test_a_true_draft_with_a_tell_beats_no_post(monkeypatch):
    clean = "the county closed the depot in march and kept the fares."
    tell = "the depot closed while the fares stayed the same."
    ok, posted, checked = _article_pipeline(monkeypatch, [clean, tell, "x"], accurate={tell})
    assert ok and posted[0][0] == tell
    assert checked == [clean, tell]


def test_no_post_when_every_draft_fails_the_fact_check(monkeypatch):
    drafts = ["the county closed the depot in march and kept the fares.", "the depot closed while fares rose."]
    ok, posted, _checked = _article_pipeline(monkeypatch, drafts, accurate=set())
    assert not ok and posted == []
