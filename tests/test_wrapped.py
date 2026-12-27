"""Tests for the Wrapped decks (soupy.wrapped) and the cog that hands them out.

Every member, ID and deck here is invented. Views need a running event loop,
so each scenario runs under ``asyncio.run``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from discord.ext import commands

from soupy import wrapped
from soupy.cogs import wrapped as cog_module
from soupy.settings import settings

MEMBER = 123456789012345678
STRANGER = 223456789012345678
OWNER = 323456789012345678


def _deck(folder: Path, name: str, labels) -> list:
    (folder / name).mkdir(parents=True)
    out = []
    for n, label in enumerate(labels, start=1):
        (folder / name / f"{n:02d}.png").write_bytes(b"\x89PNG not really")
        out.append({"file": f"{name}/{n:02d}.png", "label": label})
    return out


@pytest.fixture
def decks(tmp_path, monkeypatch):
    manifest = {
        "title": "Example Wrapped 2026",
        "intro": "A year of the example server.",
        "server": _deck(tmp_path, "server", [f"Server {n}" for n in range(1, 12)]),
        "members": {
            str(MEMBER): {"name": "examplemember", "slides": _deck(tmp_path, "member", ["Cover", "Words", "Awards"])}
        },
    }
    (tmp_path / wrapped.MANIFEST).write_text(json.dumps(manifest))
    monkeypatch.setenv("WRAPPED_DIR", str(tmp_path))
    monkeypatch.setenv("OWNER_IDS", str(OWNER))
    # Other tests load the real .env-stable into the environment; set every Wrapped knob here.
    for key in ("WRAPPED_COMMAND", "WRAPPED_GUILD_IDS", "WRAPPED_REHEARSAL"):
        monkeypatch.setenv(key, "")
    settings.reload()
    yield tmp_path
    monkeypatch.undo()
    settings.reload()


# ----- the folder ------------------------------------------------------------


def test_load_reads_the_decks_and_fills_in_default_texts(decks):
    w = wrapped.load(decks)

    assert w.title == "Example Wrapped 2026"
    assert w.intro == "A year of the example server."
    assert w.no_deck == wrapped.Wrapped.__dataclass_fields__["no_deck"].default
    assert len(w.server.slides) == 11
    assert [s.label for s in w.members[MEMBER].slides] == ["Cover", "Words", "Awards"]


@pytest.mark.parametrize(
    "change, complaint",
    [
        (lambda m: m["members"]["123456789012345678"]["slides"][1].update(file="member/missing.png"), "missing"),
        (lambda m: m["server"][0].update(file="../outside.png"), "outside the Wrapped folder"),
        (lambda m: m["members"].update(notanid={"slides": []}), "not a Discord user ID"),
        (lambda m: m.update(server=[]), "no slides"),
    ],
)
def test_load_names_what_is_wrong_without_the_full_path(decks, change, complaint):
    manifest = json.loads((decks / wrapped.MANIFEST).read_text())
    change(manifest)
    (decks / wrapped.MANIFEST).write_text(json.dumps(manifest))
    (decks.parent / "outside.png").write_bytes(b"x")

    with pytest.raises(wrapped.WrappedError) as err:
        wrapped.load(decks)
    assert complaint in str(err.value)
    assert str(decks) not in str(err.value)


def test_load_without_a_manifest(tmp_path):
    with pytest.raises(wrapped.WrappedError, match="wrapped.json is missing"):
        wrapped.load(tmp_path)


@pytest.mark.parametrize(
    "count, sizes",
    [(0, []), (1, [1]), (9, [9]), (10, [10]), (11, [6, 5]), (25, [9, 8, 8])],
)
def test_batches_fit_discords_ten_files_as_evenly_as_possible(count, sizes):
    groups = wrapped.batches(count)
    assert [len(g) for g in groups] == sizes
    assert [i for g in groups for i in g] == list(range(count))


# ----- the cog -----------------------------------------------------------------


class Channel:
    mention = "<#42>"
    name = "wrapped-test"

    def __init__(self):
        self.sent = []

    async def send(self, content=None, *, files=(), view=None, allowed_mentions=None):
        self.sent.append(
            SimpleNamespace(content=content, files=[f.filename for f in files], view=view, mentions=allowed_mentions)
        )
        return SimpleNamespace(id=len(self.sent))


def _interaction(user_id, channel, cog=None):
    i = MagicMock()
    i.user = SimpleNamespace(id=user_id, mention=f"<@{user_id}>")
    i.channel = channel
    i.client.get_cog = MagicMock(return_value=cog)
    i.response.defer = AsyncMock()
    i.response.edit_message = AsyncMock()
    i.response.send_message = AsyncMock()
    i.followup.send = AsyncMock()
    i.edit_original_response = AsyncMock()
    return i


def _open(user_id, channel):
    """Press Open my Wrapped; returns the interaction and the private pager it got."""

    async def go():
        cog = cog_module.WrappedCog(bot=MagicMock())
        interaction = _interaction(user_id, channel, cog)
        await cog_module.OpenView().children[0].callback(interaction)
        return interaction

    return asyncio.run(go())


def test_open_shows_the_members_own_deck_privately(decks):
    interaction = _open(MEMBER, Channel())

    interaction.response.defer.assert_awaited_once_with(ephemeral=True, thinking=True)
    (content,), kwargs = interaction.followup.send.await_args
    assert kwargs["ephemeral"] is True
    assert kwargs["file"].filename == "wrapped-01.png"
    assert "1 of 3" in content and "Cover" in content
    pager = kwargs["view"]
    assert pager.back.disabled and not pager.next.disabled
    assert pager.post_picked.disabled
    assert pager.post_all.label == "Post all 3"


def test_open_tells_someone_without_a_deck(decks):
    interaction = _open(STRANGER, Channel())

    (content,), kwargs = interaction.followup.send.await_args
    assert content == wrapped.Wrapped.__dataclass_fields__["no_deck"].default
    assert kwargs == {"ephemeral": True}


def test_open_when_the_decks_are_broken_says_not_ready(decks):
    (decks / wrapped.MANIFEST).write_text("{not json")

    interaction = _open(MEMBER, Channel())

    (content,), _ = interaction.followup.send.await_args
    assert "isn't ready" in content


def _pager_scenario(steps):
    """Open MEMBER's deck, then run ``steps(pager, channel)``; returns what happened."""
    channel = Channel()

    async def go():
        deck = wrapped.load(Path(settings.wrapped_dir))
        pager = cog_module.DeckPager(deck.title, deck.members[MEMBER], MEMBER)
        await steps(pager, channel)
        return pager

    return asyncio.run(go()), channel


def test_paging_swaps_the_picture_and_stops_at_the_ends(decks):
    async def steps(pager, channel):
        for _ in range(3):
            i = _interaction(MEMBER, channel)
            await pager.next.callback(i)
        pager.last_edit = i.response.edit_message.await_args

    pager, _ = _pager_scenario(steps)

    assert pager.page == 2
    assert pager.next.disabled and not pager.back.disabled
    kwargs = pager.last_edit.kwargs
    assert [f.filename for f in kwargs["attachments"]] == ["wrapped-03.png"]
    assert "3 of 3" in kwargs["content"] and "Awards" in kwargs["content"]


def test_posting_picked_slides_shares_them_quietly_with_an_open_button(decks):
    async def steps(pager, channel):
        pick = _interaction(MEMBER, channel)
        pager.pick._values = ["2", "0"]
        pager.pick._selected_values = ["2", "0"]
        await pager.pick.callback(pick)
        assert not pager.post_picked.disabled and pager.post_picked.label == "Post picked (2)"
        post = _interaction(MEMBER, channel)
        await pager.post_picked.callback(post)
        pager.after_post = post.edit_original_response.await_args

    pager, channel = _pager_scenario(steps)

    (message,) = channel.sent
    assert message.files == ["wrapped-01.png", "wrapped-03.png"]
    assert message.content == f"🎁 <@{MEMBER}>'s Example Wrapped 2026"
    assert message.mentions.users is False and message.mentions.everyone is False
    assert [item.custom_id for item in message.view.children] == [cog_module.OPEN_ID]
    assert "✅ Posted 2 slides in <#42>." in pager.after_post.kwargs["content"]


def test_one_picked_slide_then_all_and_the_picks_clear_after_posting(decks):
    async def steps(pager, channel):
        pager.pick._values = ["1"]
        await pager.pick.callback(_interaction(MEMBER, channel))
        first = _interaction(MEMBER, channel)
        await pager.post_picked.callback(first)
        pager.after_first = first.edit_original_response.await_args
        pager.cleared = (list(pager.picked), pager.post_picked.disabled)
        last = _interaction(MEMBER, channel)
        await pager.post_all.callback(last)
        pager.after_post = last.edit_original_response.await_args

    pager, channel = _pager_scenario(steps)

    assert [m.files for m in channel.sent] == [
        ["wrapped-02.png"],
        ["wrapped-01.png", "wrapped-02.png", "wrapped-03.png"],
    ]
    assert "✅ Posted “Words”" in pager.after_first.kwargs["content"]
    assert pager.cleared == ([], True)
    assert "all 3 slides" in pager.after_post.kwargs["content"]


def test_the_own_deck_has_two_post_buttons_nothing_ambiguous(decks):
    async def steps(pager, channel):
        pass

    pager, _ = _pager_scenario(steps)

    assert [c.label for c in pager.children if c.row == 2] == ["Post picked", "Post all 3"]


def test_discord_refreshing_the_message_leaves_the_bot_running(decks):
    # Discord sends an update for the private message after it is edited, and
    # discord.py hands the view the message's components. A pager method that
    # shadowed View._refresh raised there, inside the gateway loop, and the
    # whole bot exited.
    from discord.components import _component_factory

    async def steps(pager, channel):
        rows = [_component_factory(row) for row in pager.to_components()]
        pager._refresh(rows)
        server = cog_module.DeckPager("Example Wrapped 2026", wrapped.load(decks).server, MEMBER, own=False)
        server._refresh([_component_factory(row) for row in server.to_components()])

    _pager_scenario(steps)


def test_views_override_only_what_discord_py_means_to_be_overridden():
    allowed = {"interaction_check", "on_timeout", "on_error", "callback"}
    for cls, base in (
        (cog_module.DeckPager, discord.ui.View),
        (cog_module.OpenView, discord.ui.View),
        (cog_module.OpenButton, discord.ui.Button),
    ):
        shadowed = {name for name in vars(cls) if not name.startswith("__") and hasattr(base, name)}
        assert shadowed <= allowed, f"{cls.__name__} replaces discord.py's {sorted(shadowed - allowed)}"


def test_a_refused_post_says_so_in_the_private_message(decks):
    async def steps(pager, channel):
        channel.send = AsyncMock(side_effect=discord.Forbidden(MagicMock(status=403), "no"))
        last = _interaction(MEMBER, channel)
        await pager.post_all.callback(last)
        pager.after_post = last.edit_original_response.await_args

    pager, _ = _pager_scenario(steps)

    assert "not allowed to post pictures" in pager.after_post.kwargs["content"]


def test_only_the_member_can_use_their_pager(decks):
    async def steps(pager, channel):
        pager.mine = await pager.interaction_check(_interaction(MEMBER, channel))
        pager.theirs = await pager.interaction_check(_interaction(STRANGER, channel))

    pager, _ = _pager_scenario(steps)

    assert pager.mine is True and pager.theirs is False


def _command(author_id):
    channel = Channel()
    ctx = SimpleNamespace(
        author=SimpleNamespace(id=author_id),
        guild=SimpleNamespace(id=1),
        channel=channel,
        message=SimpleNamespace(delete=AsyncMock()),
        reply=AsyncMock(),
    )

    async def go():
        cog = cog_module.WrappedCog(bot=MagicMock())
        await cog.post_server.callback(cog, ctx)

    asyncio.run(go())
    return ctx, channel


def test_owner_command_posts_the_server_deck_in_two_messages_with_the_button_last(decks):
    ctx, channel = _command(OWNER)

    first, second = channel.sent
    assert first.content == "# Example Wrapped 2026\nA year of the example server."
    assert first.files == [f"wrapped-{n:02d}.png" for n in range(1, 7)] and first.view is None
    assert second.files == [f"wrapped-{n:02d}.png" for n in range(7, 12)]
    assert second.content == wrapped.Wrapped.__dataclass_fields__["open_prompt"].default
    assert [item.custom_id for item in second.view.children] == [cog_module.OPEN_ID]
    ctx.message.delete.assert_awaited_once()


def test_command_ignores_everyone_but_the_owner(decks):
    ctx, channel = _command(MEMBER)

    assert channel.sent == []
    ctx.reply.assert_not_awaited()


# ----- the slash command and the rehearsal ------------------------------------


def _show(user_id):
    async def go():
        cog = cog_module.WrappedCog(bot=MagicMock())
        interaction = _interaction(user_id, Channel(), cog)
        await cog_module._show_server(interaction)
        return interaction

    return asyncio.run(go())


def test_the_command_shows_the_server_deck_privately_with_the_open_button(decks):
    interaction = _show(STRANGER)

    (content,), kwargs = interaction.followup.send.await_args
    assert kwargs["ephemeral"] is True and kwargs["file"].filename == "wrapped-01.png"
    assert content.startswith("🎁 **Example Wrapped 2026** · 1 of 11 · Server 1")
    pager = kwargs["view"]
    assert pager.pick not in pager.children and pager.post_all not in pager.children
    assert [getattr(c, "custom_id", None) for c in pager.children if c.row == 1] == [cog_module.OPEN_ID]


def test_a_rehearsal_answers_only_the_owners(decks, monkeypatch):
    monkeypatch.setenv("WRAPPED_REHEARSAL", "true")
    settings.reload()

    for held in (_show(MEMBER), _open(MEMBER, Channel())):
        held.response.send_message.assert_awaited_once_with(cog_module.NOT_OUT, ephemeral=True)
        held.followup.send.assert_not_awaited()

    owner = _show(OWNER)
    assert owner.followup.send.await_args.kwargs["view"].deck.name == "server"


def _setup(monkeypatch, **env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    settings.reload()

    async def go():
        bot = commands.Bot(command_prefix="!", intents=discord.Intents.none())
        bot.add_view = MagicMock()
        await cog_module.setup(bot)
        return bot

    return asyncio.run(go())


def test_setup_offers_the_command_only_in_the_listed_servers(decks, monkeypatch):
    bot = _setup(monkeypatch, WRAPPED_COMMAND="wrapped-2026", WRAPPED_GUILD_IDS="11,22", WRAPPED_REHEARSAL="true")

    assert bot.tree.get_command("wrapped-2026") is None, "never a global command"
    for guild in (11, 22):
        command = bot.tree.get_command("wrapped-2026", guild=discord.Object(id=guild))
        assert command.description == "See Example Wrapped 2026 again, and open your own"
        assert command.guild_only and command.default_permissions.administrator
    assert bot.tree.get_command("wrapped-2026", guild=discord.Object(id=33)) is None
    bot.add_view.assert_called_once()


def test_setup_after_the_rehearsal_lets_everyone_see_the_command(decks, monkeypatch):
    bot = _setup(monkeypatch, WRAPPED_COMMAND="wrapped-2026", WRAPPED_GUILD_IDS="11")

    assert bot.tree.get_command("wrapped-2026", guild=discord.Object(id=11)).default_permissions is None


@pytest.mark.parametrize(
    "env",
    [
        {"WRAPPED_GUILD_IDS": "11"},
        {"WRAPPED_COMMAND": "wrapped-2026"},
        {"WRAPPED_COMMAND": "Not A Name!", "WRAPPED_GUILD_IDS": "11"},
    ],
)
def test_setup_without_a_name_servers_or_a_valid_name_has_no_command(decks, monkeypatch, env):
    bot = _setup(monkeypatch, **env)

    assert bot.tree.get_commands(guild=discord.Object(id=11)) == []
