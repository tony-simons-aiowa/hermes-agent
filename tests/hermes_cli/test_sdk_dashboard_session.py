"""A launch-owned session verifier through plugin discovery and the dashboard gate (#181267)."""

import time
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from hermes_cli import plugins, web_server
from hermes_cli.dashboard_auth import clear_providers, get_provider
from hermes_cli.plugin_sdk.dashboard_session import SessionVerifierAdapter
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_constants import hermes_home_key
from hermes_sdk.providers import DashboardSession, DashboardSessionVerifier
from tests.hermes_cli.plugin_host_support import _home_with_plugins


_PLUGIN = '''
from hermes_sdk import Plugin
from hermes_sdk.providers import DashboardSession, DashboardSessionVerifier

class Lease(DashboardSessionVerifier):
    name = "sdk-test-lease"
    display_name = "Fixture lease"

    def __init__(self, home):
        self.home = home

    def verify_session(self, *, access_token: str) -> DashboardSession | None:
        if access_token != "synthetic-lease":
            return None
        expiry = int((self.home / "fixture-expiry").read_text())
        return DashboardSession(user_id="fixture-caller", display_name="Fixture caller", expires_at=expiry)

plugin = Plugin()
plugin.provider(lambda services: Lease(services.profile_home))
'''
_NAME = "sdk-test-lease"
_PACKAGE = "sdk-dashboard-session-test"


@pytest.fixture(autouse=True)
def _isolated_registry():
    clear_providers()
    yield
    clear_providers()


@pytest.fixture
def verifier():
    provider = Mock(spec=DashboardSessionVerifier)
    provider.name = _NAME
    provider.display_name = "Fixture lease"
    provider.verify_session.return_value = DashboardSession(
        user_id="fixture-caller", display_name="Fixture caller", expires_at=4_000_000_000,
    )
    return provider


@pytest.mark.parametrize("credential", [None, "", " \t\n", b"synthetic-lease"])
def test_verifier_rejects_missing_or_invalid_credential_without_calling_plugin(verifier, credential):
    assert SessionVerifierAdapter(verifier).verify_session(access_token=credential) is None
    verifier.verify_session.assert_not_called()


@pytest.mark.parametrize("overrides", [
    pytest.param({"expires_at": -1}, id="expired"),
    pytest.param({"expires_at": 0}, id="expires-now"),
    pytest.param({"expires_at": True}, id="boolean-expiry"),
    pytest.param({"expires_at": 600.0}, id="float-expiry"),
    pytest.param({"expires_at": "600"}, id="string-expiry"),
    pytest.param({"user_id": ""}, id="empty-subject"),
    pytest.param({"user_id": " \t\n"}, id="blank-subject"),
    pytest.param({"user_id": 123}, id="non-string-subject"),
    pytest.param({"display_name": None}, id="non-string-display-name"),
])
def test_verifier_rejects_invalid_session_fields(verifier, monkeypatch, overrides):
    fields = {"user_id": "fixture-caller", "display_name": "Fixture caller", "expires_at": 600}
    verifier.verify_session.return_value = DashboardSession(**(fields | overrides))
    adapter = SessionVerifierAdapter(verifier)
    # At epoch zero True would look unexpired if accepted as an int.
    with monkeypatch.context() as clock:
        clock.setattr(time, "time", lambda: 0.0)
        session = adapter.verify_session(access_token="synthetic-lease")
    assert session is None


@pytest.mark.parametrize("result", [None, object(), {"user_id": "fixture-caller"}])
def test_verifier_rejects_missing_or_wrong_result_type(verifier, result):
    verifier.verify_session.return_value = result
    assert SessionVerifierAdapter(verifier).verify_session(access_token="synthetic-lease") is None


def test_verifier_denies_callback_errors_without_logging_details(verifier, caplog):
    credential = "synthetic-lease"
    detail = "fixture callback failure"
    verifier.verify_session.side_effect = RuntimeError(f"{detail}: {credential}")
    with caplog.at_level("DEBUG"):
        assert SessionVerifierAdapter(verifier).verify_session(access_token=credential) is None
    assert credential not in caplog.text
    assert detail not in caplog.text


def test_launch_verifier_uses_dashboard_gate_and_native_unload(tmp_path, monkeypatch):
    home = _home_with_plugins(tmp_path, monkeypatch, {_PACKAGE: _PLUGIN}, isolation="in_process")
    package = home / "plugins" / _PACKAGE
    manifest = package / "plugin.yaml"
    with manifest.open("a", encoding="utf-8") as file:
        file.write("description: Synthetic dashboard session verifier\n")
    report = validate_plugin_dir(package, require_sdk=True)
    assert report.ok, report.failures
    expiry = home / "fixture-expiry"
    future_expiry = int(time.time()) + 600
    expiry.write_text(str(future_expiry))
    manager = plugins.PluginManager(scope_key=hermes_home_key(home))
    manager.discover_and_load()
    try:
        assert not manager.failed_loads()
        assert get_provider(_NAME) is not None
        monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
        web_server._configure_auth_gate(
            "0.0.0.0", allow_public=False, ssh_session_token=None, ssh_owner_nonce=None)
        assert web_server.app.state.auth_required is True
        client = TestClient(web_server.app, base_url="https://dashboard.example.test")
        headers = {"Authorization": "Bearer synthetic-lease"}
        response = client.get("/api/auth/me", headers=headers)
        assert response.status_code == 200
        assert response.json()["provider"] == _NAME
        assert response.json()["user_id"] == "fixture-caller"
        assert response.json()["display_name"] == "Fixture caller"
        assert response.json()["expires_at"] == future_expiry
        assert client.get("/api/auth/me").status_code == 401
        assert client.get("/api/auth/me", headers={"Authorization": "Bearer foreign"}).status_code == 401
        assert client.get("/auth/login", params={"provider": _NAME}).status_code == 404
        with monkeypatch.context() as webapp:
            webapp.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
            # Registering a session verifier does not grant native-app bearer admission.
            assert client.get("/api/auth/me", headers=headers).status_code == 401
        expiry.write_text("0")
        assert client.get("/api/auth/me", headers=headers).status_code == 401
        expiry.write_text(str(future_expiry))
        manager.unload()
        assert client.get("/api/auth/me", headers=headers).status_code == 200
        manager.discover_and_load(force=True)
        assert client.get("/api/auth/me", headers=headers).status_code == 200
        assert manager.unload(_PACKAGE)
        assert get_provider(_NAME) is None
        assert client.get("/api/auth/me", headers=headers).status_code == 401
    finally:
        manager.unload()


@pytest.mark.parametrize("mode", ["secondary", "host"])
@pytest.mark.parametrize("optional", [False, True])
def test_verifier_is_not_registered_outside_launch_process(mode, optional, tmp_path, monkeypatch):
    source = _PLUGIN.replace(
        "Lease(services.profile_home))", "Lease(services.profile_home), optional=True)",
    ) if optional else _PLUGIN
    home = _home_with_plugins(
        tmp_path, monkeypatch, {_PACKAGE: source}, isolation="host" if mode == "host" else "in_process",
    )
    if mode == "secondary":
        # The installed copy belongs to a served profile, not the process's launch home.
        launch = home / "launch"
        launch.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(launch))
    manager = plugins.PluginManager(scope_key=hermes_home_key(home))
    try:
        manager.discover_and_load()
        assert get_provider(_NAME) is None
        if optional:
            assert not manager.failed_loads()
            assert any(p["name"] == _PACKAGE and p["enabled"] for p in manager.list_plugins())
        else:
            failure, = manager.failed_loads()
            expected = "Registration refused" if mode == "secondary" else "cannot run in the plugin host"
            assert expected in failure.error
    finally:
        manager.finalize()
