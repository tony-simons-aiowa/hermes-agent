"""An observation of one dashboard's native HTTP request, never a background grant."""

import asyncio
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.config_store import ConfigLayer, ConfigStore, OnReadError
from hermes_cli.plugin_events import LiveSessionSnapshot, LiveSessionSummary
from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key

if TYPE_CHECKING:
    from starlette.datastructures import State
    from starlette.requests import HTTPConnection

    from gateway.session_authority import SessionAuthority
    from gateway.session_contract import SessionActor
    from gateway.session_live_listing import LiveEntry

_MAX_SESSIONS = 200
_MAX_SUBAGENTS = 500
_OPAQUE_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,159}")


@dataclass
class _Request:
    component: str
    profile_id: str
    app_state: "State"
    authority: "SessionAuthority | None"
    actor: "SessionActor | None"
    active: bool = True


_request: ContextVar[_Request | None] = ContextVar("dashboard_report_request", default=None)


@contextmanager
def dashboard_report_request(conn: "HTTPConnection", component: str) -> Iterator[None]:
    from fastapi import HTTPException

    from hermes_cli.web_server_sessions import _native_session_read_context

    grant = getattr(conn.state, "native_http_principal", None)
    if (conn.scope["type"] != "http" or conn.scope["method"] != "GET" or not grant
            or grant.get("purpose") != "native-http"
            or hermes_home_key(grant["profile_id"]) != hermes_home_key(get_routing_process_hermes_home())
            or hermes_home_key(grant["profile_id"]) != hermes_home_key(get_hermes_home())):
        yield
        return
    try:
        authority, actor = _native_session_read_context(conn)
    except HTTPException as exc:
        if exc.status_code != 503:
            yield
            return
        authority = actor = None
    request = _Request(component, grant["profile_id"], conn.app.state, authority, actor)
    token = _request.set(request)
    try:
        yield
    finally:
        request.active = False  # ContextVar copies in spawned tasks must not outlive the request
        _request.reset(token)


def _policy(component: str, plugin: dict) -> LiveSessionSnapshot | None:
    from hermes_cli.managed_scope import load_managed_config
    from hermes_cli.web_server_dashboard import _plugin_api_mount_skip_reason

    # The ordinary effective reader can recover from a broken administrator layer. A data release cannot.
    managed = load_managed_config(strict=True)
    config = ConfigStore.active().read(ConfigLayer.EFFECTIVE, on_error=OnReadError.RAISE, readonly=True)
    if load_managed_config(strict=True) != managed:
        return LiveSessionSnapshot("unavailable")
    section = config.get("plugins", {})
    if not isinstance(section, dict):
        return LiveSessionSnapshot("unavailable")
    enabled, disabled = (section.get(key, []) for key in ("enabled", "disabled"))
    if not all(isinstance(seq, list) and all(isinstance(name, str) for name in seq) for seq in (enabled, disabled)):
        return LiveSessionSnapshot("unavailable")
    if component not in enabled or _plugin_api_mount_skip_reason(plugin, set(enabled), set(disabled)):
        return LiveSessionSnapshot("disabled")
    if isolation_mode(config) == ISOLATION_HOST:
        return LiveSessionSnapshot("unsupported")
    return None


async def live_snapshot(component: str, plugin: dict | None) -> LiveSessionSnapshot:
    request = _request.get()
    if (plugin is None or component in plugin.get("_spellings", ()) or component not in plugin.get("_owned", ())
            or request is None or not request.active or request.component != component):
        return LiveSessionSnapshot("unsupported")
    home = get_hermes_home()
    home_key = hermes_home_key(home)
    if home_key != hermes_home_key(request.profile_id) or home_key != hermes_home_key(get_routing_process_hermes_home()):
        return LiveSessionSnapshot("unsupported")
    try:
        if (verdict := await asyncio.to_thread(_policy, component, plugin)) is not None:
            return verdict
        if not request.active:
            return LiveSessionSnapshot("unsupported")
        authority, actor = request.authority, request.actor
        if authority is None or actor is None or not _serving(request, authority, home):
            return LiveSessionSnapshot("unavailable")
        entries = await _visible_entries(authority, actor)
        if entries is None:
            return LiveSessionSnapshot("unavailable")
        result = await asyncio.to_thread(_summarize, authority, entries, home_key)
        if not request.active:
            return LiveSessionSnapshot("unsupported")
        if (verdict := await asyncio.to_thread(_policy, component, plugin)) is not None:
            return verdict
        # No more awaits: policy's thread hop can outlive the authority or any projected row.
        if not _serving(request, authority, home) or any(
                authority.sessions.get(entry.session_id) is not entry.live for entry in entries):
            return LiveSessionSnapshot("unavailable")
        return result if request.active else LiveSessionSnapshot("unsupported")
    except (ConfigBackendUnavailable, Exception):  # health: allow BLE001 -- projection failures must not relay private error text
        return LiveSessionSnapshot("unavailable")


def _serving(request, authority, home):
    from gateway.session_authorities import authority_for_home

    return (not authority.retiring and not authority.retired and authority.profile_id == request.profile_id
            and getattr(request.app_state, "session_authority", None) is not None
            and authority_for_home(getattr(request.app_state, "gateway_runner", None), home) is authority)


def _summarize(authority, entries, home_key):
    from gateway.session_active_list import _statuses
    from gateway.session_managed_worker import managed_policy
    from hermes_cli.plugin_events import LiveSubagent

    # A managed turn's children live outside this interpreter.
    if any(managed_policy(authority, entry.handle.ref) is not None for entry in entries):
        return LiveSessionSnapshot("unsupported")

    children = {entry.session_id: [] for entry in entries}
    if entries:
        from agent.subagents import registry

        with registry._active_subagents_lock:
            if len(registry._active_subagents) > _MAX_SUBAGENTS:
                return LiveSessionSnapshot("unavailable")
            for row in registry._active_subagents.values():
                # Copied stores can contain the same session ID in different profiles.
                owner = row.get("owner_agent_session_id")
                if row.get("owner_profile_home") != home_key or owner not in children:
                    continue
                sid, status = row["subagent_id"], row["status"]
                if not _OPAQUE_ID.fullmatch(sid) or status not in ("queued", "running"):
                    return LiveSessionSnapshot("unavailable")
                children[owner].append(LiveSubagent(sid, status))
    sessions = []
    for entry, state in zip(entries, _statuses(entries), strict=True):
        if state not in ("idle", "starting", "working", "waiting"):
            return LiveSessionSnapshot("unavailable")
        sessions.append(LiveSessionSummary(entry.session_id, state, tuple(children[entry.session_id])))
    return LiveSessionSnapshot("healthy", tuple(sessions))


async def _visible_entries(authority: "SessionAuthority", actor: "SessionActor") -> "list[LiveEntry] | None":
    from gateway.session_live_listing import live_entries
    from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES

    if len(authority.sessions) > _MAX_SESSIONS:
        return None
    entries = [entry for entry in await live_entries(authority, actor)
               if not entry.closed and not entry.row.get("hidden") and not entry.row.get("archived")
               and entry.row.get("source") not in INTERNAL_LISTING_SOURCES]
    if len(entries) > _MAX_SESSIONS or any(not _OPAQUE_ID.fullmatch(entry.session_id) for entry in entries):
        return None
    return entries