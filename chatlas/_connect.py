"""Act on behalf of the Shiny viewer when running on Posit Connect.

Connect gives each Shiny session a token that identifies its viewer. It's used:

* To get OAuth tokens that belong to the viewer, from an OAuth integration
  associated with the content.
* To attribute requests made through Connect's LLM gateway to the viewer, by
  forwarding it as a ``Posit-Connect-User-Session-Token`` header. The header is
  only added when running on Connect, and only sent to Connect's own gateway URL.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import httpx2

CONNECT_VIEWER_TOKEN_HEADER = "Posit-Connect-User-Session-Token"

EXPIRY_MARGIN = 60
DEFAULT_LIFETIME = 300  # In case Connect doesn't report one

# Connect's error codes for a viewer who never logged in, or whose login expired
LOGIN_REQUIRED_CODES = (220, 235)
LOGIN_REQUIRED_MESSAGE = (
    "You need to log in to this content's OAuth integration on Posit "
    "Connect. Then, reload this page."
)


def connect_viewer_headers(url: str) -> dict[str, str]:
    """
    Headers attributing a Connect gateway request to the current Shiny viewer.

    Parameters
    ----------
    url
        The URL the request will be sent to (e.g. the provider's base URL).

    Returns
    -------
    :
        A dict with the ``Posit-Connect-User-Session-Token`` header, or an
        empty dict when not running on Connect, when there's no active Shiny
        session, or when `url` isn't Connect's LLM gateway.
    """
    if not _is_connect_gateway_url(url):
        return {}
    token = _connect_viewer_token()
    if token is None:
        return {}
    return {CONNECT_VIEWER_TOKEN_HEADER: token}


def connect_viewer_credentials(
    template: str, *, host: str, host_field: str
) -> Optional[Callable[[], str]]:
    """
    A provider of OAuth access tokens that belong to the current Shiny viewer.

    Returns None when there's no viewer (not on Connect, or no active Shiny
    session), or when the content has no viewer integration for this `host`, so
    that the caller can look for other credentials.
    """
    session_token = _connect_viewer_token()
    server = os.environ.get("CONNECT_SERVER")
    api_key = os.environ.get("CONNECT_API_KEY")
    content_guid = os.environ.get("CONNECT_CONTENT_GUID")
    if not (session_token and server and api_key and content_guid):
        return None

    api = ConnectApi(server, api_key)
    # Don't rely on OAuth's `resource` parameter to pick the integration: Connect
    # can ignore it and return a token for some other service.
    for x in api.get(f"content/{content_guid}/oauth/integrations/associations"):
        if x["oauth_integration_template"] != template:
            continue
        if x.get("oauth_integration_auth_type", "Viewer") != "Viewer":
            continue
        guid = x["oauth_integration_guid"]
        config = api.get(f"oauth/integrations/{guid}")["config"]
        if hostname(config.get(host_field, "")) == hostname(host):
            provider = ViewerTokenProvider(api, session_token, guid)
            provider()  # Fail now if the viewer hasn't logged in
            return provider
    return None


def hostname(url: str) -> Optional[str]:
    host = urlparse(url if "://" in url else f"https://{url}").hostname
    # Snowflake treats these as equivalent, and a valid hostname has no underscores
    return host and host.replace("_", "-")


class ConnectCredentialsError(RuntimeError):
    pass


class ConnectApi:
    def __init__(self, server: str, api_key: str):
        self._url = f"{server.rstrip('/')}/__api__/v1"
        self._headers = {"Authorization": f"Key {api_key}"}

    def get(self, path: str) -> Any:
        return self._json(
            httpx2.get(f"{self._url}/{path}", headers=self._headers, timeout=30)
        )

    def post(self, path: str, data: dict[str, str]) -> Any:
        return self._json(
            httpx2.post(
                f"{self._url}/{path}", data=data, headers=self._headers, timeout=30
            )
        )

    @staticmethod
    def _json(response: httpx2.Response) -> Any:
        if response.status_code != 200:
            if error_code(response) in LOGIN_REQUIRED_CODES:
                raise ConnectCredentialsError(LOGIN_REQUIRED_MESSAGE)
            raise ConnectCredentialsError(
                "Couldn't get the viewer's credentials from Posit Connect: "
                f"HTTP {response.status_code} {response.text[:200]}"
            )
        return response.json()


def error_code(response: httpx2.Response) -> Optional[int]:
    try:
        body = response.json()
    except ValueError:
        return None
    return body.get("code") if isinstance(body, dict) else None


class ViewerTokenProvider:
    """
    Exchanges a viewer's session token for an OAuth access token.

    Bound to one viewer when created, so a chat can't pick up someone else's
    credentials no matter where its requests are later made from.

    https://docs.posit.co/connect/user/oauth-integrations/
    """

    def __init__(self, api: ConnectApi, session_token: str, integration_guid: str):
        self._api = api
        self._data = {
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "subject_token_type": "urn:posit:connect:user-session-token",
            "subject_token": session_token,
            "audience": integration_guid,
        }
        self._lock = threading.Lock()
        self._cached: Optional[tuple[str, float]] = None

    def __call__(self) -> str:
        with self._lock:
            if self._cached is not None:
                token, expires_at = self._cached
                if time.time() < expires_at - EXPIRY_MARGIN:
                    return token
            token, lifetime = self._exchange()
            self._cached = (token, time.time() + lifetime)
            return token

    def _exchange(self) -> tuple[str, float]:
        body = self._api.post("oauth/integrations/credentials", self._data)
        # Connect can also report a viewer who isn't logged in as a success with no
        # token.
        if not body.get("access_token"):
            raise ConnectCredentialsError(LOGIN_REQUIRED_MESSAGE)
        return body["access_token"], float(body.get("expires_in") or DEFAULT_LIFETIME)


def _is_connect_gateway_url(url: str) -> bool:
    # The token is only ever sent back to the Connect server that injected it.
    server = os.environ.get("CONNECT_SERVER", "")
    if not server:
        return False
    server_parsed = urlparse(server)
    url_parsed = urlparse(url)
    return (
        url_parsed.scheme.lower() == server_parsed.scheme.lower()
        and (url_parsed.hostname or "").lower()
        == (server_parsed.hostname or "").lower()
        and _port(url_parsed) == _port(server_parsed)
        and url_parsed.path.startswith("/__gateway__/")
    )


def _port(parsed) -> Optional[int]:
    # Treat an omitted port as the scheme's default so that, e.g.,
    # https://host and https://host:443 compare equal
    if parsed.port is not None:
        return parsed.port
    scheme = parsed.scheme.lower()
    if scheme == "https":
        return 443
    if scheme == "http":
        return 80
    return None


def _connect_viewer_token() -> Optional[str]:
    # Only read the session token when actually running on Connect
    if os.environ.get("RSTUDIO_PRODUCT") != "CONNECT":
        return None
    try:
        from shiny.session import get_current_session
    except ImportError:
        return None
    session = get_current_session()
    if session is None:
        return None
    http_conn = getattr(session, "http_conn", None)
    if http_conn is None:
        return None
    headers = http_conn.headers
    # starlette's Headers lookup is case-insensitive, but don't rely on it:
    # try the canonical casing first, then lowercase
    return headers.get(CONNECT_VIEWER_TOKEN_HEADER) or headers.get(
        CONNECT_VIEWER_TOKEN_HEADER.lower()
    )
