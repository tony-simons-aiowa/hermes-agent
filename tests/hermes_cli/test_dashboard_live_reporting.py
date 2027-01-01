"""Live reporting through a mounted SDK dashboard and the native HTTP boundary (#181267)."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest

from agent.subagents import registry
from gateway.config import Platform
from gateway.runtime_bootstrap import TicketStore
from gateway.session import SessionSource
from gateway.session_authority import LiveSession, SessionAuthority
from hermes_cli import web_server
from hermes_cli.plugin_host import PluginHost
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.hermes_cli import test_plugin_api_consent_gate as consent_gate

daemon = consent_gate.daemon
_REAL_ASGI_REQUEST = PluginHost.asgi_request

PACKAGE = "sample-panel"
COMPONENT = "sample-live"
ROUTE = f"/api/plugins/{COMPONENT}/snapshot"


def install(home):
    root = home / "plugins" / PACKAGE
    dashboard = root / "dashboard"
    dashboard.mkdir(parents=True)
    (root / "plugin.yaml").write_text(f"name: {PACKAGE}\nversion: '1.0'\n")
    (dashboard / "manifest.json").write_text(json.dumps({"name": COMPONENT, "api": "plugin_api.py"}))
    (dashboard / "plugin_api.py").write_text('''
from fastapi import APIRouter, BackgroundTasks
from hermes_sdk.services import LiveSessionSnapshot

class Backend:
    def build_router(self, dashboard):
        router = APIRouter()
        after_response = None

        @router.get("/snapshot")
        async def snapshot(tasks: BackgroundTasks, background: bool = False):
            if background:
                async def read_after_response():
                    nonlocal after_response
                    after_response = await dashboard.live_snapshot()
                tasks.add_task(read_after_response)
            return await dashboard.live_snapshot()

        @router.get("/after-response")
        async def after() -> LiveSessionSnapshot:
            return after_response

        return router

dashboard_backend = Backend()
''')


def configure(home, *, enabled=(PACKAGE,), disabled=(), isolation="in_process"):
    (home / "config.yaml").write_text(json.dumps({"plugins": {
        "enabled": list(enabled), "disabled": list(disabled), "isolation": isolation}}))


@pytest.fixture
def dashboard(daemon):
    install(daemon.launch)
    configure(daemon.launch)
    runner = web_server.app.state.gateway_runner
    store: TicketStore = runner.session_ticket_store

    def snapshot(*, native=True, background=False):
        headers = daemon.owner
        if native:
            ticket = store.mint(profile_id=str(daemon.launch), subject="report-viewer", purpose="native-http")
            headers = {"X-Hermes-Gateway-Ticket": ticket}
        response = daemon.client.get(ROUTE, headers=headers, params={"background": background})
        assert response.status_code == 200, response.text
        return response.json()

    return daemon, runner, snapshot


def test_live_snapshot_requires_independent_component_opt_in(dashboard):
    daemon, _, snapshot = dashboard
    # The parent enables the route, not reporting. The stand-in cannot answer live reads.
    assert snapshot() == {"state": "disabled", "sessions": []}
    configure(daemon.launch, enabled=(PACKAGE, COMPONENT))
    assert snapshot(background=True) == {"state": "unavailable", "sessions": []}
    result = daemon.client.get(ROUTE.replace("snapshot", "after-response"), headers=daemon.owner)
    assert result.json() == {"state": "unsupported", "sessions": []}
    assert snapshot(native=False) == {"state": "unsupported", "sessions": []}
    configure(daemon.launch)
    assert snapshot() == {"state": "disabled", "sessions": []}


@pytest.fixture
def live_dashboard(dashboard, monkeypatch):
    daemon, runner, snapshot = dashboard
    configure(daemon.launch, enabled=(PACKAGE, COMPONENT))
    store = open_persistence(profile_scope(daemon.launch))
    home = str(daemon.launch)
    try:
        epoch = store.runtime.begin_epoch(instance_id="daemon")
        authority = SessionAuthority(runner, profile_id=home, instance_id="daemon", persistence=store, epoch=epoch)
        monkeypatch.setattr(runner.session_authorities, "for_home", lambda path: authority if path == daemon.launch else None)
        monkeypatch.setattr(web_server.app.state, "session_authority", authority, raising=False)
        yield daemon, snapshot, store, authority
    finally:
        store.close()


def test_snapshot_requires_native_session_read_authority(live_dashboard, monkeypatch):
    from fastapi import HTTPException

    from gateway import session_live_listing
    from hermes_cli import web_server_sessions

    _, snapshot, _, authority = live_dashboard
    original = session_live_listing.live_entries
    reads = []

    async def observe(owner, actor):
        reads.append((owner, actor))
        return await original(owner, actor)

    monkeypatch.setattr(session_live_listing, "live_entries", observe)
    # A served profile can authenticate the ticket, but the composed HTTP session host
    # must also authorize entry to its reader.
    monkeypatch.setattr(web_server.app.state, "session_authority", None)
    assert snapshot() == {"state": "unavailable", "sessions": []}
    assert not reads
    monkeypatch.setattr(web_server.app.state, "session_authority", authority)

    def refuse(request, profile):
        raise HTTPException(status_code=403, detail="private decision detail")

    with monkeypatch.context() as denied:
        denied.setattr(web_server_sessions, "_session_mutation_context", refuse)
        assert snapshot() == {"state": "unsupported", "sessions": []}
        assert not reads

    assert snapshot() == {"state": "healthy", "sessions": []}
    ((owner, actor),) = reads
    assert owner is authority
    assert (actor.subject, actor.profile_id) == ("report-viewer", authority.profile_id)
    assert actor.capabilities == frozenset({"session:read"})
    assert actor.transport_id.startswith("native-http:")


@pytest.mark.parametrize("event, expected", [
    ("withdraw", "disabled"), ("retire", "unavailable"), ("detach", "unavailable"),
])
def test_snapshot_rechecks_consent_and_row_lifetime_before_release(live_dashboard, monkeypatch, event, expected):
    from hermes_cli.plugin_sdk import reporting

    daemon, snapshot, store, authority = live_dashboard
    seed_session(store, "visible", "telegram")
    authority.sessions["visible"] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id="test"), "visible")
    assert snapshot()["sessions"][0]["session_id"] == "visible"
    entered, resume = Event(), Event()
    original = reporting._policy
    calls = 0

    def paused_policy(component, plugin):
        nonlocal calls
        calls += 1
        if calls == 2:
            entered.set()
            if not resume.wait(timeout=10):
                raise RuntimeError("test did not release final policy read")
        return original(component, plugin)

    monkeypatch.setattr(reporting, "_policy", paused_policy)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(snapshot)
        try:
            assert entered.wait(timeout=10), "snapshot did not reach final policy check"
            if event == "withdraw":
                configure(daemon.launch)
            elif event == "retire":
                authority.sessions.pop("visible")
            else:
                monkeypatch.setattr(web_server.app.state, "gateway_runner", None)
        finally:
            resume.set()
        assert pending.result(timeout=10) == {"state": expected, "sessions": []}


def test_snapshot_uses_native_visibility_and_exact_profile_for_active_children(live_dashboard, monkeypatch, tmp_path):
    daemon, snapshot, store, authority = live_dashboard
    home = str(daemon.launch)
    assert snapshot() == {"state": "healthy", "sessions": []}
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="test")
    for sid, kind, flags in (
        ("visible", "telegram", {"title": "/private/title"}),
        ("hidden", "telegram", {"hidden": True}),
        ("archived", "telegram", {"archived": True}),
        ("foreign-viewer", "local", {}),
    ):
        seed_session(store, sid, kind, **flags)
        route = replace(source, platform=Platform.LOCAL, user_id="other-viewer") if kind == "local" else source
        authority.sessions[sid] = LiveSession(route, sid)

    active = {
        name: {"subagent_id": name, "owner_profile_home": owner, "owner_agent_session_id": parent,
               "status": "running", "goal": "/private/goal", "agent": object()}
        for name, owner, parent in (("here", home, "visible"), ("foreign", str(daemon.beta), "visible"),
                                    ("hidden-child", home, "hidden"), ("unknown-owner", None, "visible"))
    }
    monkeypatch.setattr(registry, "_active_subagents", active)
    expected = {"state": "healthy", "sessions": [
        {"session_id": "visible", "status": "idle", "subagents": [{"subagent_id": "here", "status": "running"}]},
    ]}
    assert snapshot() == expected
    configure(daemon.launch)
    assert snapshot() == {"state": "disabled", "sessions": []}
    configure(daemon.launch, enabled=(PACKAGE, COMPONENT))

    # A new native status must not escape the public SDK's closed set.
    with monkeypatch.context() as future:
        future.setattr("gateway.session_active_list._statuses", lambda entries: ["unknown"] * len(entries))
        assert snapshot() == {"state": "unavailable", "sessions": []}

    # Excess input is an unavailable snapshot, never a partial or healthy-empty report.
    authority.sessions.update({f"extra-{n}": object() for n in range(200)})
    assert snapshot() == {"state": "unavailable", "sessions": []}
    for n in range(200):
        authority.sessions.pop(f"extra-{n}")
    active.update({f"extra-{n}": {} for n in range(500)})
    assert snapshot() == {"state": "unavailable", "sessions": []}
    for n in range(500):
        active.pop(f"extra-{n}")

    # The effective managed deny list wins even though the user-level config opts in.
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("plugins: [\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    assert snapshot() == {"state": "unavailable", "sessions": []}
    (managed / "config.yaml").write_text(json.dumps({"plugins": {"disabled": [COMPONENT]}}))
    assert daemon.client.get(ROUTE, headers=daemon.owner).status_code == 404


@pytest.mark.platforms("posix")
def test_hosted_dashboard_has_no_live_projection(dashboard, monkeypatch):
    daemon, _, snapshot = dashboard
    configure(daemon.launch, enabled=(PACKAGE, COMPONENT), isolation="host")
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    try:
        assert snapshot() == {"state": "unsupported", "sessions": []}
    finally:
        from hermes_cli.plugins import get_plugin_manager
        host = getattr(get_plugin_manager(), "_plugin_host_instance", None)
        if host is not None:
            host.shutdown()