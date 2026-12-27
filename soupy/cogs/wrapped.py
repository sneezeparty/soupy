"""Wrapped cog: hands out the year-end Wrapped decks in Discord.

The announcement: the owner types ``!wrapped`` in a channel. Soupy posts the
server's deck there, with a 🎁 Open my Wrapped button under it.

Opening your own: the button shows a member their own deck a slide at a time,
in a message only they can see. From there they can post the whole deck, or
the slides they pick, to that channel. The posted copy carries the same
button, so anyone who sees it can open their own.

Later: a slash command named by ``WRAPPED_COMMAND`` brings the server's deck
back, privately, with the same button. It is offered only in the servers in
``WRAPPED_GUILD_IDS``, so it can't turn up anywhere before its day.

``WRAPPED_REHEARSAL`` is for trying all of it out first: the command is hidden
from members without Administrator, and only ``OWNER_IDS`` get an answer from
it or the button.

The decks are finished pictures made outside the bot; ``soupy.wrapped``
describes the folder (``WRAPPED_DIR``) and its ``wrapped.json``. The folder is
read on every press, so a re-rendered deck goes out without a restart.

* The button survives restarts: its ``custom_id`` is fixed, and Discord keeps
  it on every message already posted. Don't change it.
* The private page-through view lives in memory. After a restart, or an hour
  untouched, its buttons stop working and the member opens it again.
* Nothing pings anyone: posts mention the member without notifying them.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Sequence

import discord
from discord import app_commands
from discord.ext import commands

from soupy import wrapped
from soupy.settings import settings

logger = logging.getLogger(__name__)

OPEN_ID = "soupy:wrapped:open"
PAGER_TIMEOUT_SECONDS = 3600
# Discord lists at most 25 choices in a menu.
_MAX_CHOICES = 25
_QUIET = discord.AllowedMentions.none()
NOT_OUT = "Wrapped isn't out yet."
NOT_READY = "Wrapped isn't ready yet. Try again in a bit."


def load_decks() -> wrapped.Wrapped:
    raw = settings.wrapped_dir.strip()
    if not raw:
        raise wrapped.WrappedError("WRAPPED_DIR is not set")
    return wrapped.load(Path(raw))


def held_back(user_id: int) -> bool:
    """During a rehearsal only the owners get Wrapped."""
    return settings.wrapped_rehearsal and user_id not in settings.owner_ids


def slide_file(slide: wrapped.Slide, number: int) -> discord.File:
    # A discord.File can be sent once, so every send makes new ones.
    return discord.File(slide.path, filename=f"wrapped-{number:02d}{slide.path.suffix}")


async def send_deck(
    channel: discord.abc.Messageable,
    slides: Sequence[wrapped.Slide],
    numbers: Sequence[int],
    *,
    first: str = "",
    last: str = "",
) -> List[discord.Message]:
    """Post ``slides`` in as few messages as Discord allows, Open button on the last one."""
    groups = wrapped.batches(len(slides))
    sent: List[discord.Message] = []
    for n, group in enumerate(groups):
        is_last = n == len(groups) - 1
        text = "\n".join(t for t in (first if n == 0 else "", last if is_last else "") if t)
        message = await channel.send(
            content=text or None,
            files=[slide_file(slides[i], numbers[i]) for i in group],
            view=OpenView() if is_last else None,
            allowed_mentions=_QUIET,
        )
        sent.append(message)
    return sent


async def _cog_for(interaction: discord.Interaction) -> "WrappedCog | None":
    cog = interaction.client.get_cog("WrappedCog")
    if cog is None:
        await interaction.response.send_message("Wrapped isn't running right now.", ephemeral=True)
    return cog


class OpenButton(discord.ui.Button):
    """🎁 Open my Wrapped. The same custom_id everywhere, so the persistent view can answer it."""

    def __init__(self, row: int = 0) -> None:
        super().__init__(
            label="Open my Wrapped", emoji="🎁", style=discord.ButtonStyle.success, custom_id=OPEN_ID, row=row
        )

    async def callback(self, interaction: discord.Interaction) -> None:
        cog = await _cog_for(interaction)
        if cog is not None:
            await cog.open_deck(interaction)


class OpenView(discord.ui.View):
    """The button under posted decks. One instance is registered at startup for old messages."""

    def __init__(self) -> None:
        super().__init__(timeout=None)
        self.add_item(OpenButton())


class DeckPager(discord.ui.View):
    """A deck one slide at a time, in a message only one member sees.

    ``own``: the member's own deck, which they can post from. Otherwise it is
    the server's deck, with the Open my Wrapped button instead.
    """

    def __init__(self, title: str, deck: wrapped.Deck, owner_id: int, *, own: bool = True) -> None:
        super().__init__(timeout=PAGER_TIMEOUT_SECONDS)
        self.title = title
        self.deck = deck
        self.owner_id = owner_id
        self.own = own
        self.page = 0
        self.picked: List[int] = []
        self.note = ""
        self._posting = False
        if own:
            choices = deck.slides[:_MAX_CHOICES]
            self.pick.options = [
                discord.SelectOption(label=f"{i + 1}. {s.label}"[:100], value=str(i)) for i, s in enumerate(choices)
            ]
            self.pick.max_values = len(choices)
        else:
            for item in (self.pick, self.post_picked, self.post_all):
                self.remove_item(item)
            self.add_item(OpenButton(row=1))
        self._sync_controls()

    # ----- what the message shows ---------------------------------------

    def content(self) -> str:
        slide = self.deck.slides[self.page]
        name = f"Your {self.title}" if self.own else self.title
        text = f"🎁 **{name}** · {self.page + 1} of {len(self.deck.slides)} · {slide.label}"
        return f"{text}\n{self.note}" if self.note else text

    def file(self) -> discord.File:
        return slide_file(self.deck.slides[self.page], self.page + 1)

    # Not ``_refresh``: discord.py's View has its own, which it calls with the
    # message's components whenever Discord updates the message. Shadowing it
    # raised inside the gateway loop and took the whole bot down.
    def _sync_controls(self) -> None:
        count = len(self.deck.slides)
        self.back.disabled = self.page == 0
        self.next.disabled = self.page >= count - 1
        self.post_picked.disabled = not self.picked
        self.post_picked.label = f"Post picked ({len(self.picked)})" if self.picked else "Post picked"
        self.post_all.label = f"Post all {count}"
        if self.own:
            for option in self.pick.options:
                option.default = int(option.value) in self.picked

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return interaction.user.id == self.owner_id

    async def _turn(self, interaction: discord.Interaction, page: int) -> None:
        self.page = max(0, min(page, len(self.deck.slides) - 1))
        self.note = ""
        self._sync_controls()
        await interaction.response.edit_message(content=self.content(), attachments=[self.file()], view=self)

    # ----- row 0: paging -------------------------------------------------

    @discord.ui.button(label="◀ Back", style=discord.ButtonStyle.secondary, row=0)
    async def back(self, interaction: discord.Interaction, _button: discord.ui.Button) -> None:
        await self._turn(interaction, self.page - 1)

    @discord.ui.button(label="Next ▶", style=discord.ButtonStyle.primary, row=0)
    async def next(self, interaction: discord.Interaction, _button: discord.ui.Button) -> None:
        await self._turn(interaction, self.page + 1)

    # ----- row 1: choosing slides (own deck only) ------------------------

    @discord.ui.select(
        placeholder="Pick slides to post…",
        min_values=1,
        max_values=1,
        options=[discord.SelectOption(label="(set in __init__)")],
        row=1,
    )
    async def pick(self, interaction: discord.Interaction, select: discord.ui.Select) -> None:
        self.picked = sorted(int(v) for v in select.values)
        self.note = ""
        self._sync_controls()
        await interaction.response.edit_message(content=self.content(), view=self)

    # ----- row 2: posting (own deck only) --------------------------------

    # No "post this slide" button: beside "Post picked" it read as "post what I
    # picked". One slide is posted by picking just that one.
    @discord.ui.button(label="Post picked", emoji="📤", style=discord.ButtonStyle.primary, row=2)
    async def post_picked(self, interaction: discord.Interaction, _button: discord.ui.Button) -> None:
        await self._post(interaction, list(self.picked))

    @discord.ui.button(label="Post all", emoji="📤", style=discord.ButtonStyle.success, row=2)
    async def post_all(self, interaction: discord.Interaction, _button: discord.ui.Button) -> None:
        await self._post(interaction, list(range(len(self.deck.slides))))

    async def _post(self, interaction: discord.Interaction, indexes: List[int]) -> None:
        await interaction.response.defer()
        if self._posting or not indexes:
            return  # a double click while the first post is still uploading
        self._posting = True
        channel = interaction.channel
        try:
            await send_deck(
                channel,
                [self.deck.slides[i] for i in indexes],
                [i + 1 for i in indexes],
                first=f"🎁 {interaction.user.mention}'s {self.title}",
            )
        except discord.Forbidden:
            self.note = "❌ I'm not allowed to post pictures in this channel."
        except discord.HTTPException as exc:
            logger.warning("🎁 Wrapped: couldn't post %s's slides: %s", interaction.user, exc)
            self.note = "❌ Posting didn't work. Try again in a moment."
        else:
            if len(indexes) == 1:
                what = f"“{self.deck.slides[indexes[0]].label}”"
            elif len(indexes) == len(self.deck.slides):
                what = f"all {len(indexes)} slides"
            else:
                what = f"{len(indexes)} slides"
            self.note = f"✅ Posted {what} in {getattr(channel, 'mention', 'the channel')}."
            self.picked = []
            logger.info("🎁 Wrapped: %s posted %s", interaction.user, what)
        finally:
            self._posting = False
        self._sync_controls()
        await interaction.edit_original_response(content=self.content(), view=self)


class WrappedCog(commands.Cog):
    def __init__(self, bot: commands.Bot):
        self.bot = bot

    async def _private(self, interaction: discord.Interaction) -> "wrapped.Wrapped | None":
        """Acknowledge a press with a private "thinking…", then read the decks."""
        if held_back(interaction.user.id):
            await interaction.response.send_message(NOT_OUT, ephemeral=True)
            return None
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            return load_decks()
        except wrapped.WrappedError as exc:
            logger.warning("🎁 Wrapped: can't read the decks: %s", exc)
            await interaction.followup.send(NOT_READY, ephemeral=True)
            return None

    async def open_deck(self, interaction: discord.Interaction) -> None:
        decks = await self._private(interaction)
        if decks is None:
            return
        deck = decks.members.get(interaction.user.id)
        if deck is None:
            logger.info("🎁 Wrapped: %s pressed Open but has no deck", interaction.user)
            await interaction.followup.send(decks.no_deck, ephemeral=True)
            return
        pager = DeckPager(decks.title, deck, interaction.user.id)
        await interaction.followup.send(pager.content(), file=pager.file(), view=pager, ephemeral=True)
        logger.info("🎁 Wrapped: %s opened their deck", interaction.user)

    async def show_server(self, interaction: discord.Interaction) -> None:
        decks = await self._private(interaction)
        if decks is None:
            return
        pager = DeckPager(decks.title, decks.server, interaction.user.id, own=False)
        await interaction.followup.send(pager.content(), file=pager.file(), view=pager, ephemeral=True)
        logger.info("🎁 Wrapped: %s looked at the server's deck", interaction.user)

    @commands.command(name="wrapped", help="Post the server's Wrapped deck here with the Open button (owner only)")
    async def post_server(self, ctx: commands.Context) -> None:
        if ctx.author.id not in settings.owner_ids or ctx.guild is None:
            return
        try:
            decks = load_decks()
        except wrapped.WrappedError as exc:
            await ctx.reply(f"❌ Wrapped isn't ready: {exc}", mention_author=False)
            return
        slides = decks.server.slides
        heading = f"# {decks.title}\n{decks.intro}".strip()
        try:
            await send_deck(ctx.channel, slides, range(1, len(slides) + 1), first=heading, last=decks.open_prompt)
        except discord.HTTPException as exc:
            await ctx.reply(f"❌ Couldn't post the deck: {exc}", mention_author=False)
            return
        logger.info(
            "🎁 Wrapped: server deck posted in #%s (%d member decks ready)",
            getattr(ctx.channel, "name", "?"),
            len(decks.members),
        )
        try:
            await ctx.message.delete()  # keep the channel to the deck itself
        except discord.HTTPException:
            pass


async def _show_server(interaction: discord.Interaction) -> None:
    cog = await _cog_for(interaction)
    if cog is not None:
        await cog.show_server(interaction)


def server_command(name: str, title: str, rehearsal: bool) -> app_commands.Command:
    """The slash command that brings the server's deck back. ``name`` comes from WRAPPED_COMMAND."""
    command = app_commands.Command(
        name=name, description=f"See {title} again, and open your own"[:100], callback=_show_server
    )
    command.guild_only = True
    if rehearsal:
        # Discord hides it from members without Administrator; held_back() answers the rest.
        command.default_permissions = discord.Permissions(administrator=True)
    return command


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(WrappedCog(bot))
    bot.add_view(OpenView())  # answers the button on messages posted before this start
    if not settings.wrapped_dir.strip():
        return
    try:
        decks = load_decks()
        title = decks.title
        logger.info(
            "🎁 Wrapped: %s, server deck of %d, %d member decks%s",
            title,
            len(decks.server.slides),
            len(decks.members),
            " (rehearsal: owners only)" if settings.wrapped_rehearsal else "",
        )
    except wrapped.WrappedError as exc:
        title = "this year's Wrapped"
        logger.warning("🎁 Wrapped: not ready (%s)", exc)

    name = settings.wrapped_command.strip()
    guild_ids = settings.wrapped_guild_ids
    if not name:
        return
    if not guild_ids:
        logger.warning("🎁 Wrapped: WRAPPED_COMMAND is set but WRAPPED_GUILD_IDS is empty, so there's no /%s", name)
        return
    try:
        command = server_command(name, title, settings.wrapped_rehearsal)
        bot.tree.add_command(command, guilds=[discord.Object(id=g) for g in guild_ids])
    except (ValueError, TypeError, app_commands.AppCommandError) as exc:
        logger.error("🎁 Wrapped: can't make /%s: %s", name, exc)
        return
    logger.info("🎁 Wrapped: /%s offered in %s", name, ", ".join(str(g) for g in guild_ids))
