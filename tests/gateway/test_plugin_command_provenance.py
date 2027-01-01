"""Typed command callers are bound by dispatch, not by the session or arguments (#181267)."""
import asyncio
import json
import os
import queue
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from hermes_cli import plugins


@pytest.fixture(params=["in_process", pytest.param("host", marks=pytest.mark.platforms("posix"))])
def command_plugin(request, tmp_path, monkeypatch):
    home = Path(os.environ["HERMES_HOME"])
    package = home / "plugins" / "caller-probe"
    package.mkdir(parents=True)
    (package / "plugin.yaml").write_text("name: caller-probe\nversion: '1.0'\n")
    (package / "__init__.py").write_text('''
import json
import os
from dataclasses import asdict
from hermes_sdk import Plugin

plugin = Plugin()

@plugin.command("caller-probe")
def probe(ctx, args):
    caller = ctx.caller
    return json.dumps([os.getpid(), type(caller).__name__, asdict(caller) if caller else None, args])

@plugin.command("caller-async")
async def probe_async(ctx, args):
    return probe(ctx, args)
''')
    legacy = package.with_name("legacy-caller-probe")
    legacy.mkdir()
    (legacy / "plugin.yaml").write_text("name: legacy-caller-probe\nversion: '1.0'\n")
    (legacy / "__init__.py").write_text('''
def probe(args, *, _trusted_caller="legacy-default"):
    return _trusted_caller

def register(ctx):
    ctx.register_command("legacy-caller-probe", probe)
''')
    (home / "config.yaml").write_text(json.dumps({
        "gateway": {"multiplex_profiles": False},
        "plugins": {"enabled": ["caller-probe", "legacy-caller-probe"], "isolation": request.param},
    }))
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "empty-bundled")
    monkeypatch.setattr(plugins.PluginManager, "_scan_entry_points", lambda self: [])
    plugins._reset_plugin_managers_for_tests()
    try:
        yield home, request.param
    finally:
        plugins._reset_plugin_managers_for_tests()


def _reply(output, mode):
    pid, kind, caller, args = json.loads(output)
    assert (pid != os.getpid()) == (mode == "host")
    return kind, caller, args


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["original", "second-bot", "async", "forward", "group", "edit", "bot",
                                  "via-bot", "other-target", "no-receiver", "no-update-id", "unknown-auth",
                                  "adapter-denied", "runner-denied", "policy-denied", "rewrite", "synthetic"])
async def test_telegram_command_caller(command_plugin, monkeypatch, case):
    telegram = pytest.importorskip("telegram")
    from telegram.ext import Application
    from telegram.request import BaseRequest
    from plugins.platforms.telegram.adapter import TelegramAdapter
    from plugins.platforms.telegram.update_admission import TelegramApplication

    bot_id = 722 if case == "second-bot" else 711

    class OfflineBotAPI(BaseRequest):
        read_timeout = 10

        async def initialize(self):
            pass

        async def shutdown(self):
            pass

        async def do_request(self, url, method, **kwargs):
            assert url.endswith("/getMe"), url
            return 200, json.dumps({"ok": True, "result": {
                "id": bot_id, "is_bot": True, "first_name": "Test", "username": "receiver",
            }}).encode()

    _, mode = command_plugin
    runner = GatewayRunner()
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "99" if case == "runner-denied" else "42")
    extra = {} if case == "runner-denied" else {"allow_from": ["42"]}
    adapter = TelegramAdapter(PlatformConfig(enabled=True, extra=extra))
    runner.adapters[Platform.TELEGRAM] = adapter
    app = (Application.builder().token("123456:synthetic").updater(None)
           .request(OfflineBotAPI()).get_updates_request(OfflineBotAPI())
           .application_class(TelegramApplication, {"adapter": adapter}).build())
    adapter._app, adapter._bot = app, app.bot
    adapter._register_handlers(app)
    adapter.set_authorization_check(
        None if case == "unknown-auth" else
        (lambda *_args, **_kw: False) if case == "adapter-denied" else
        runner._make_adapter_auth_check(Platform.TELEGRAM)
    )
    if case == "policy-denied":
        runner._check_slash_access = lambda *_args: "Not allowed"
    replies = []

    async def receive(event):
        if case == "rewrite":
            event.text = "/caller_probe Changed"
        replies.append(await runner._handle_message(event))

    # Replace transport/delivery only. Drive the real Telegram intake, gateway admission and SDK dispatch.
    adapter.handle_message = receive
    name = "caller_async" if case == "async" else "caller_probe"
    target = "other" if case == "other-target" else "receiver"
    text = f"/{name}@{target} Original"
    sender = {"id": 42, "first_name": "Test", "is_bot": case == "bot"}
    message = {
        "message_id": 912, "date": 1800000000, "from": sender,
        "chat": {"id": -65, "type": "group", "title": "Test"} if case == "group" else
                {"id": 42, "type": "private"},
        "text": text, "entities": [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}],
    }
    if case == "forward":
        message["forward_origin"] = {"type": "hidden_user", "date": 1790000000, "sender_user_name": "Test"}
    if case == "via-bot":
        message["via_bot"] = {"id": 888, "first_name": "Test", "is_bot": True}
    payload_type = "edited_message" if case == "edit" else "message"
    update = telegram.Update.de_json({"update_id": None if case == "no-update-id" else 1234,
                                      payload_type: message}, app.bot)
    async with app:
        if case == "synthetic":
            await receive(MessageEvent(text=text, message_type=MessageType.COMMAND,
                                       raw_message=telegram.Message.de_json(message, app.bot),
                                       source=adapter.build_source("42", user_id="42"), platform_update_id=1234))
        elif case == "no-receiver":
            await adapter._handle_command(update, SimpleNamespace(bot=app.bot, application=app))
        else:
            await app.process_update(update)
    if case in {"runner-denied", "policy-denied", "bot"}:
        assert {
            "runner-denied": replies in ([], [None]),
            "policy-denied": replies == ["Not allowed"],
            "bot": len(replies) == 1 and "admin-only" in str(replies[0]),
        }[case], replies
        return
    caller = {"user_id": 42, "chat_id": 42, "bot_id": bot_id, "update_id": 1234}
    expected = {
        **dict.fromkeys(("original", "second-bot", "async"), ("TelegramDMCaller", caller, "Original")),
        "rewrite": ("NoneType", None, "Changed"),
    }
    assert len(replies) == 1
    assert _reply(replies[0], mode) == expected.get(case, ("NoneType", None, "Original"))


def test_unbound_dispatch_does_not_use_session_labels_or_identity_kwargs(command_plugin):
    from hermes_cli.plugin_command_dispatch import invoke_plugin_command
    from hermes_cli.plugins import get_plugin_command_handler

    _, mode = command_plugin
    handler = get_plugin_command_handler("caller-probe")
    output = invoke_plugin_command(handler, "local", source="cli", platform="local", session_id="local",
                                   caller={"kind": "local"}, _trusted_caller={"kind": "local"})
    assert _reply(output, mode) == ("NoneType", None, "local")


def test_legacy_handler_keeps_its_own_keyword_on_bound_and_unbound_dispatch(command_plugin):
    from hermes_cli.plugin_command_dispatch import invoke_bound_plugin_command, invoke_plugin_command
    from hermes_cli.plugins import get_plugin_command_handler
    from hermes_sdk import LocalOwnerCaller

    handler = get_plugin_command_handler("legacy-caller-probe")
    assert invoke_plugin_command(handler, "local") == "legacy-default"
    assert invoke_plugin_command(handler, "local", _trusted_caller="old-value") == "old-value"
    assert invoke_bound_plugin_command(handler, "local", LocalOwnerCaller()) == "legacy-default"


@pytest.mark.asyncio
async def test_canonical_dispatch_preserves_existing_permissions(command_plugin):
    from gateway.owner_identity import host_owner_subject
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    home, mode = command_plugin
    runner = GatewayRunner()
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id="caller-test")
    native = {"user_id": host_owner_subject(), "provider": "local", "profile_id": authority.profile_id,
              "instance_id": authority.instance_id, "capabilities": ["session:create", "session:read", "session:control"],
              "native_bootstrap": True}
    for identity, operator, expected in [
        (native, True, ("NoneType", None, "")),
        ({**native, "relayed_login": True}, True, ("NoneType", None, "")),
        ({**native, "native_bootstrap": False}, True, ("NoneType", None, "")),
        (native, False, ("NoneType", None, "")),
        ({**native, "capabilities": ["session:create", "session:read"]}, True, None),
    ]:
        connection = AuthorityConnection(authority, object(), identity, operator=operator)
        try:
            created = await connection.dispatch({"id": "create", "method": "session.create", "params": {
                "request_id": connection.actor.transport_id, "source": "gui", "cwd": str(home), "toolsets": [],
            }})
            sid = created["result"]["session_id"]
            result = await connection.dispatch({"id": "cmd", "method": "slash.exec", "params": {
                "session_id": sid, "command": "caller-probe",
            }})
            if expected is None:
                assert result["error"]["message"] == "permission_denied"
            else:
                assert _reply(result["result"]["output"], mode) == expected
        finally:
            await connection.close()


@pytest.mark.asyncio
async def test_dashboard_hosted_client_with_ordinary_native_grant_has_unknown_caller(command_plugin, monkeypatch):
    from gateway.control_socket import GatewayControlServer
    from gateway.owner_identity import host_owner_subject
    from gateway.run_api import GatewayRuntimeAPI
    from gateway.runtime_bootstrap import TicketStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from hermes_cli import gateway_client, gateway_runtime
    from hermes_cli.gateway_runtime_attach import attach_gateway

    home, mode = command_plugin
    runner = GatewayRunner()
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id="caller-test")
    runner.session_runtime_descriptor = {"state": "ready"}
    runner._running = True
    runner.session_ticket_store = TicketStore(authority.instance_id, frozenset({authority.profile_id}))
    control = GatewayControlServer(home)
    control.ticket_store = runner.session_ticket_store
    endpoint = gateway_runtime.GatewayEndpoint(str(home), authority.instance_id, 1, 1, "http://127.0.0.1:1",
                                               "none", frozenset())
    monkeypatch.setattr(gateway_runtime, "discover_gateway_endpoint",
                        lambda *_args, **_kw: gateway_runtime.GatewayDiscovery("ready", endpoint))
    monkeypatch.setattr(gateway_client, "private_control_query",
                        lambda _home, request: control.handle_request_line(request, host_owner_subject()))
    # Use the same ordinary attach as the dashboard-hosted, explicitly profiled Ink client.
    with monkeypatch.context() as child:
        child.setenv("HERMES_TUI_DASHBOARD", "1")
        attached = attach_gateway(home, start=False, timeout=1)
    assert attached.ticket
    _, protocols = gateway_client.gateway_ws_target(endpoint, attached.ticket)

    admitted = []

    async def handle(_ws, *, auth_identity, operator, **_kw):
        assert operator and auth_identity["native_bootstrap"]
        assert auth_identity["user_id"] == host_owner_subject() and "relayed_login" not in auth_identity
        admitted.append(AuthorityConnection(authority, object(), auth_identity, operator=operator))

    async def fallback(*_args):
        pytest.fail("ordinary native attach should not reach legacy fallback")

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        pytest.fail(f"unexpected admission response: {message['type']}")

    monkeypatch.setattr("tui_gateway.ws.handle_ws", handle)
    monkeypatch.setattr("gateway.run_api._embedded_chat_enabled", lambda: True)
    api = GatewayRuntimeAPI(fallback, runner, SimpleNamespace(state=None))
    await api({"type": "websocket", "path": "/api/ws", "scheme": "ws", "query_string": b"",
               "client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 1), "subprotocols": protocols,
               "headers": [(b"sec-websocket-protocol", ", ".join(protocols).encode())]}, receive, send)

    (connection,) = admitted
    try:
        created = await connection.dispatch({"id": 1, "method": "session.create", "params": {
            "request_id": "hosted-ink", "source": "tui", "cwd": str(home), "toolsets": [],
        }})
        sid = created["result"]["session_id"]
        outputs = []
        for method, params in (("slash.exec", {"command": "caller-probe Exact"}),
                               ("command.dispatch", {"name": "caller-probe", "arg": "Exact"})):
            result = await connection.dispatch({"id": method, "method": method, "params": {
                "session_id": sid, **params,
            }})
            outputs.append(_reply(result["result"]["output"], mode))
        assert outputs == [("NoneType", None, "Exact")] * 2
    finally:
        await connection.close()


@pytest.fixture
def classic_composer():
    from cli import HermesCLI

    cli = HermesCLI.__new__(HermesCLI)
    cli.session_id = "s1"
    cli.config = {}
    cli._slash_metrics_surface = None
    cli._clarify_callback = lambda questions: None
    cli._attached_images = []
    cli._agent_running = False
    cli._pending_input = queue.Queue()
    cli._inline_pastes = lambda buf: None
    cli._tui_dock_drop_dequeued = lambda: None
    cli._pending_resume_sessions = None
    cli._typed_voice_stop = lambda text: False
    cli.handle_bang_shell = lambda text: False
    cli._pending_agent_seed = None
    cli._should_exit = False
    cli._sync_program_resume = lambda: None
    cli._app = SimpleNamespace(invalidate=lambda: None)
    return cli


def _submit_classic_command(cli):
    cli._tui_submit_buffer(SimpleNamespace(app=cli._app),
                           SimpleNamespace(text="/caller-probe Exact", reset=lambda **kwargs: None))
    cli._tui_process_one_input(cli._pending_input.get_nowait())


def test_in_process_classic_composer_binds_local_owner(command_plugin, classic_composer, monkeypatch, capsys):
    _, mode = command_plugin
    cli = classic_composer

    def submit():
        _submit_classic_command(cli)
        return _reply(capsys.readouterr().out.splitlines()[-1], mode)

    assert submit() == ("LocalOwnerCaller", {}, "Exact")
    cli.process_command("/caller-probe Not-typed")
    assert _reply(capsys.readouterr().out.strip(), mode) == ("NoneType", None, "Not-typed")
    monkeypatch.setenv("HERMES_TUI_DASHBOARD", "1")
    assert submit() == ("NoneType", None, "Exact")


@pytest.mark.asyncio
async def test_gateway_backed_classic_composer_has_unknown_caller(command_plugin, classic_composer, capsys):
    from gateway.owner_identity import host_owner_subject
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from hermes_cli.gateway_connection import GatewayConnection
    from hermes_cli.gateway_session_store import GatewaySessionStore

    home, mode = command_plugin
    authority = await initialize_session_authority(GatewayRunner(), profile_id=str(home), instance_id="caller-test")
    identity = {"user_id": host_owner_subject(), "provider": "local", "profile_id": authority.profile_id,
                "instance_id": authority.instance_id, "capabilities": ["session:create", "session:read", "session:control"],
                "native_bootstrap": True}
    loop = asyncio.get_running_loop()
    methods = []

    async def open_connection():
        return AuthorityConnection(authority, object(), identity, operator=True)

    async def dispatch(connection, method, params):
        methods.append(method)
        reply = await connection.dispatch({"id": len(methods), "method": method, "params": params})
        return reply["result"]

    async def on_authority_loop(coroutine):
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coroutine, loop))

    @asynccontextmanager
    async def connect():
        # Replace the socket and assume an admitted native connection; keep both RPC routers real.
        connection = await on_authority_loop(open_connection())

        async def rpc(method, *, _timeout, **params):
            return await on_authority_loop(dispatch(connection, method, params))

        try:
            yield SimpleNamespace(rpc=rpc, events=asyncio.Queue())
        finally:
            await on_authority_loop(connection.close())

    client = GatewayConnection(connect=connect)
    cli = classic_composer
    cli._session_db = GatewaySessionStore(client)
    try:
        session = await asyncio.to_thread(client.call, "session.create", request_id="classic-composer",
                                          source="cli", cwd=str(home), toolsets=[])
        cli.session_id = session["session_id"]
        cli._gateway_session_open = True
        await asyncio.to_thread(_submit_classic_command, cli)
        assert "commands.catalog" in methods and "slash.exec" in methods
        assert _reply(capsys.readouterr().out.splitlines()[-1], mode) == ("NoneType", None, "Exact")
    finally:
        await asyncio.to_thread(client.close)