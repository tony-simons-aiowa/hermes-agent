"""Which inbound Telegram updates core treats as messages to the bot."""

from typing import Any, Optional

from hermes_sdk import TelegramDMCaller


def effective_update_message(update: Any) -> Optional[Any]:
    """Message-like payload for normal messages and channel posts (``update.channel_post``).

    Business updates (``business_message`` / ``edited_business_message``) are the owner's own chats
    with third parties, relayed because the bot is connected as a Telegram Business chatbot. They are
    never a DM to the bot: answering one as the owner's command sends the reply to the contact. Core
    drops them; a Business plugin claims them in an earlier handler group. Guest updates
    (``guest_message``) come from chats the bot is not in and are dropped the same way.
    """
    message = getattr(update, "effective_message", None) or getattr(update, "message", None)
    if message is not None and any(
            message is getattr(update, field, None)
            for field in ("business_message", "edited_business_message", "guest_message")):
        return None
    return message


def original_dm_command(adapter: Any, update: Any, context: Any, message: Any,
                        dispatch_text: str) -> TelegramDMCaller | None:
    """Snapshot an original PTB command after intake; a prefilter pass alone is not authorization."""
    user, chat = getattr(update, "effective_user", None), getattr(update, "effective_chat", None)
    if (message is not getattr(update, "message", None) or message is not getattr(update, "effective_message", None)
            or user is None or chat is None or message.from_user is not user or message.chat is not chat
            or user.is_bot is not False or chat.type != "private" or getattr(update, "internal", False)):
        return None
    if (type(user.id) is not int or user.id <= 0 or type(chat.id) is not int or chat.id != user.id
            or type(update.update_id) is not int or update.update_id < 0):
        return None
    if any(getattr(message, attr, None) for attr in (
        "forward_origin", "forward_date", "forward_from", "forward_from_chat", "forward_sender_name",
        "via_bot", "is_automatic_forward", "sender_chat", "business_connection_id", "edit_date",
    )):
        return None
    # PTB binds the original Update and callback to the running Application's bot. Never
    # substitute a bot looked up from the serving profile (which may not own the transport).
    app = getattr(adapter, "_app", None)
    if app is None or app is not getattr(context, "application", None):
        return None
    receives = getattr(app, "is_receiving_update", None)
    if receives is None or not receives(update):
        return None
    bot = app.bot
    try:
        if update.get_bot() is not bot:
            return None
        bot_id, username = bot.id, bot.username
    except (AttributeError, RuntimeError):
        return None
    if type(bot_id) is not int or bot_id <= 0:
        return None
    tokens = message.text.strip().split(maxsplit=1)
    if not tokens:
        return None
    head, *args = tokens
    if not any(e.type == "bot_command" and e.offset == 0 and e.length == len(head)
               for e in getattr(message, "entities", ())):
        return None
    command, addressed, target = head.partition("@")
    if addressed and (not username or username.casefold() != target.casefold()):
        return None
    # Only the expected @receiver removal/outer whitespace may differ. In particular, do not
    # endorse arguments changed by the adapter's mention cleanup or link expansion.
    if dispatch_text.strip().split(maxsplit=1) not in ([head, *args], [command, *args]):
        return None
    # Use the positive decision of the same injected runner policy used by native callbacks,
    # without the legacy env fallback when that check is absent or unavailable.
    if adapter._is_sender_authorized(str(user.id), chat_type="dm", chat_id=str(chat.id)) is not True:
        return None
    return TelegramDMCaller(user.id, chat.id, bot_id, update.update_id)
