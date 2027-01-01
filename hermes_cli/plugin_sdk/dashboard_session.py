"""Adapt an SDK verifier to the existing launch-owned dashboard auth registrar."""

import time

from hermes_cli.dashboard_auth.base import (
    DashboardAuthProvider,
    InvalidCodeError,
    RefreshExpiredError,
    Session,
)
from hermes_sdk.providers import DashboardSession, DashboardSessionVerifier


class SessionVerifierAdapter(DashboardAuthProvider):
    # The native registry validates the provider class, even though the name and
    # label actually registered belong to the declaration.
    name = "sdk-dashboard-verifier"
    display_name = "SDK dashboard verifier"
    interactive_login = False

    def __init__(self, verifier: DashboardSessionVerifier) -> None:
        self.name = verifier.name
        self.display_name = verifier.display_name
        self._verifier = verifier

    def start_login(self, *, redirect_uri: str):
        raise NotImplementedError("Dashboard session verifiers do not offer login")

    def complete_login(self, *, code: str, state: str, code_verifier: str, redirect_uri: str):
        raise InvalidCodeError("Dashboard session verifiers do not offer login")

    def verify_session(self, *, access_token: str) -> Session | None:
        if not isinstance(access_token, str) or not str.strip(access_token):
            return None
        try:
            verified = self._verifier.verify_session(access_token=access_token)
            if not isinstance(verified, DashboardSession):
                return None
            user_id = verified.user_id
            display_name = verified.display_name
            expires_at = verified.expires_at
        except Exception:  # health: allow BLE001 -- Plugin errors may include the credential; deny without a traceback.
            return None
        if (
            not isinstance(user_id, str)
            or not str.strip(user_id)
            or not isinstance(display_name, str)
            or type(expires_at) is not int  # bool is an int subclass
            or expires_at <= time.time()
        ):
            return None
        return Session(
            user_id=user_id,
            email="",
            display_name=display_name,
            org_id="",
            provider=self.name,
            expires_at=expires_at,
            access_token=access_token,
            refresh_token="",
        )

    def refresh_session(self, *, refresh_token: str) -> Session:
        raise RefreshExpiredError("Dashboard session verifiers do not refresh sessions")

    def revoke_session(self, *, refresh_token: str) -> None:
        return None