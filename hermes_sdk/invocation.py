"""Values supplied by Hermes, never by the model."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .services import Choice, Services, SessionService


@dataclass(frozen=True, slots=True, kw_only=True)
class _Invocation:
    _services: Services | None = field(default=None, repr=False)
    _session: SessionService | None = field(default=None, repr=False)

    @property
    def services(self) -> Services:
        """The serving profile's services. Raises `RuntimeError` when none are bound."""
        if self._services is None:
            raise RuntimeError("No profile services bound to this invocation")
        return self._services

    @property
    def session(self) -> SessionService:
        """The chat behind this call. Raises `RuntimeError` when there is none."""
        if self._session is None:
            raise RuntimeError("No session bound to this invocation")
        return self._session


@dataclass(frozen=True, slots=True)
class ToolCall(_Invocation):
    """The calling chat and its optional task. A task can change within one chat.

    Outside a chat the session ID is empty. Without a task, `task_id` is `None`.
    `conversation_id` stays the same when compression moves a chat to a new session ID.
    `user_task` is the user's request the agent is working on. Each is `None` when the caller gave none.
    """

    session_id: str
    task_id: str | None = None
    conversation_id: str | None = field(default=None, kw_only=True)
    user_task: str | None = field(default=None, kw_only=True)
    _interrupted: Callable[[], bool] = field(default=bool, repr=False, kw_only=True)

    @property
    def interrupted(self) -> bool:
        """Whether the caller has requested this tool to stop."""
        return self._interrupted()


@dataclass(frozen=True, slots=True)
class HookContext(_Invocation):
    """Identity of the plugin receiving the event."""

    plugin_id: str


@dataclass(frozen=True, slots=True)
class LocalOwnerCaller:
    """The host's local operator, not a messaging sender or a session label."""


@dataclass(frozen=True, slots=True, repr=False)
class TelegramDMCaller:
    """An original authorized Telegram private command and its receiving bot."""

    user_id: int
    chat_id: int
    bot_id: int
    update_id: int


CommandCaller = LocalOwnerCaller | TelegramDMCaller


@dataclass(frozen=True, slots=True)
class CommandContext(_Invocation):
    """The surface and session that submitted a slash command.

    `LocalOwnerCaller` is available only for a direct local submission from the classic composer
    when it dispatches in-process, without a gateway session. The normal gateway-backed classic CLI
    sends plugin commands through `slash.exec` and gets `caller=None`; it has no verified local-owner
    path. Neither `slash.exec` nor `command.dispatch` verifies command origin, even with a native
    ticket, which authorizes the connection only.

    `TelegramDMCaller` is available for an original Telegram DM command accepted by both the
    receiving bot's authorization check and normal gateway dispatch. Other paths leave `caller`
    as `None`. Neither `source` nor `platform` is proof of a caller.

    Use `isinstance` with `LocalOwnerCaller` or `TelegramDMCaller`. These types and `CommandCaller`
    are importable from `hermes_sdk`. A Telegram caller is not proof of plugin-specific ownership:
    still check your own user and bot bindings and any replay or consent rules before acting.
    This applies to `Plugin.command` in both isolation modes, not to tools, hooks, or registration
    of native Telegram handlers. It does not replace a native handler that needs different dispatch
    eligibility: `Plugin.command` still follows the gateway's normal slash access policy.
    """

    session_id: str
    session_key: str
    platform: str
    source: str
    caller: CommandCaller | None = field(default=None, kw_only=True, repr=False)

    def ask_choice(self, title: str, choices: Sequence[Choice]) -> str | None:
        """Ask the person who typed the command to pick one choice and return its value.

        Returns `None` when they cancel or this surface cannot ask; then reply with how to choose
        by typing the command's arguments. Call it from a synchronous handler.
        """
        return self.session.ask(title, choices)
