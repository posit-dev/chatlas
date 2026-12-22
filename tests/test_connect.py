from types import SimpleNamespace
from urllib.parse import parse_qsl

import httpx2
import pytest
from chatlas import ChatAnthropic, ChatOpenAI
from chatlas._connect import (
    CONNECT_VIEWER_TOKEN_HEADER,
    ConnectCredentialsError,
    _connect_viewer_token,
    _is_connect_gateway_url,
    connect_viewer_credentials,
    connect_viewer_headers,
)
from chatlas._snowflake_auth import resolve_access

GATEWAY_URL = "https://connect.example.com/__gateway__/anthropic/guid/v1"


@pytest.fixture
def connect_env(monkeypatch):
    monkeypatch.setenv("CONNECT_SERVER", "https://connect.example.com/")
    monkeypatch.setenv("RSTUDIO_PRODUCT", "CONNECT")


@pytest.fixture
def viewer_token(monkeypatch):
    monkeypatch.setattr("chatlas._connect._connect_viewer_token", lambda: "token")


def test_viewer_token_forwarded_only_to_connect_gateway(connect_env, viewer_token):
    headers = connect_viewer_headers(GATEWAY_URL)
    assert headers == {CONNECT_VIEWER_TOKEN_HEADER: "token"}

    assert connect_viewer_headers("https://api.anthropic.com/v1") == {}
    assert (
        connect_viewer_headers("https://evil.example.com/__gateway__/anthropic/guid/v1")
        == {}
    )
    # A host that only shares a string prefix with the server is not the server.
    assert (
        connect_viewer_headers("https://connect.example.com.evil.com/__gateway__/x")
        == {}
    )


def test_viewer_token_never_sent_off_connect(monkeypatch, viewer_token):
    monkeypatch.delenv("CONNECT_SERVER", raising=False)
    assert connect_viewer_headers(GATEWAY_URL) == {}
    assert not _is_connect_gateway_url(GATEWAY_URL)


def test_gateway_url_matching(connect_env):
    assert _is_connect_gateway_url(GATEWAY_URL)
    # Case-insensitive scheme/host
    assert _is_connect_gateway_url("HTTPS://CONNECT.EXAMPLE.COM/__gateway__/x")
    # Path must be under /__gateway__/
    assert not _is_connect_gateway_url("https://connect.example.com/content/123")
    # Port must match
    assert not _is_connect_gateway_url("https://connect.example.com:8443/__gateway__/x")
    # An explicit default port is equivalent to an omitted one
    assert _is_connect_gateway_url("https://connect.example.com:443/__gateway__/x")


def test_session_token_not_read_when_not_on_connect(monkeypatch):
    monkeypatch.setenv("CONNECT_SERVER", "https://connect.example.com")
    monkeypatch.delenv("RSTUDIO_PRODUCT", raising=False)
    assert _connect_viewer_token() is None


def test_viewer_token_read_from_shiny_session(connect_env, monkeypatch):
    shiny = pytest.importorskip("shiny.session")

    session = SimpleNamespace(
        http_conn=SimpleNamespace(
            headers={"posit-connect-user-session-token": "shiny-token"}
        )
    )
    monkeypatch.setattr(shiny, "get_current_session", lambda: session)
    assert _connect_viewer_token() == "shiny-token"

    # Header containers that preserve original casing are also handled
    session.http_conn.headers = {CONNECT_VIEWER_TOKEN_HEADER: "shiny-token"}
    assert _connect_viewer_token() == "shiny-token"


def test_no_token_without_session(connect_env, monkeypatch):
    shiny = pytest.importorskip("shiny.session")
    monkeypatch.setattr(shiny, "get_current_session", lambda: None)
    assert _connect_viewer_token() is None
    assert connect_viewer_headers(GATEWAY_URL) == {}


def test_chat_perform_args_include_viewer_header(connect_env, viewer_token):
    chat = ChatAnthropic(
        api_key="fake-key",
        kwargs={"base_url": GATEWAY_URL},
    )
    kwargs = chat.provider._chat_perform_args(
        stream=False,
        turns=[],
        tools={},
        data_model=None,
        kwargs=None,
        model=chat.get_model_object(),
    )
    assert kwargs["extra_headers"][CONNECT_VIEWER_TOKEN_HEADER] == "token"

    with pytest.warns(UserWarning, match="Responses API"):
        chat = ChatOpenAI(
            api_key="fake-key",
            base_url="https://connect.example.com/__gateway__/openai/guid/v1",
        )
    kwargs = chat.provider._chat_perform_args(
        stream=False,
        turns=[],
        tools={},
        data_model=None,
        kwargs=None,
        model=chat.get_model_object(),
    )
    assert kwargs["extra_headers"][CONNECT_VIEWER_TOKEN_HEADER] == "token"


def test_chat_perform_args_no_header_off_gateway(connect_env, viewer_token):
    chat = ChatAnthropic(api_key="fake-key")
    kwargs = chat.provider._chat_perform_args(
        stream=False,
        turns=[],
        tools={},
        data_model=None,
        kwargs=None,
        model=chat.get_model_object(),
    )
    assert CONNECT_VIEWER_TOKEN_HEADER not in (kwargs.get("extra_headers") or {})


SNOWFLAKE_HOST = "acct.snowflakecomputing.com"


class FakeConnect:
    """Stands in for the parts of Connect's API that hand out viewer tokens."""

    def __init__(self):
        self.integrations = {
            "guid-1": ("snowflake", "Viewer", f"https://{SNOWFLAKE_HOST}")
        }
        self.token: "str | None" = "token-1"
        self.exchanges: list[dict[str, str]] = []
        self.exchange_error: "tuple[int, int] | None" = None

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        assert request.headers["Authorization"] == "Key connect-key"
        path = request.url.path.removeprefix("/__api__/v1/")
        if path == "content/content-1/oauth/integrations/associations":
            return httpx2.Response(
                200,
                json=[
                    {
                        "oauth_integration_guid": guid,
                        "oauth_integration_template": template,
                        "oauth_integration_auth_type": auth_type,
                    }
                    for guid, (template, auth_type, _) in self.integrations.items()
                ],
            )
        if path == "oauth/integrations/credentials":
            self.exchanges.append(dict(parse_qsl(request.content.decode())))
            if self.exchange_error is not None:
                status, code = self.exchange_error
                return httpx2.Response(status, json={"code": code, "error": "oops"})
            return httpx2.Response(
                200, json={"access_token": self.token, "expires_in": 600}
            )
        guid = path.removeprefix("oauth/integrations/")
        return httpx2.Response(
            200, json={"config": {"account_url": self.integrations[guid][2]}}
        )


@pytest.fixture
def connect(connect_env, viewer_token, monkeypatch):
    monkeypatch.setenv("CONNECT_API_KEY", "connect-key")
    monkeypatch.setenv("CONNECT_CONTENT_GUID", "content-1")
    fake = FakeConnect()
    client = httpx2.Client(transport=httpx2.MockTransport(fake.handle))
    monkeypatch.setattr("chatlas._connect.httpx2.get", client.get)
    monkeypatch.setattr("chatlas._connect.httpx2.post", client.post)
    return fake


def snowflake_credentials():
    return connect_viewer_credentials(
        "snowflake", host=SNOWFLAKE_HOST, host_field="account_url"
    )


def test_viewer_credentials_are_exchanged_for_the_session_token(connect):
    credentials = snowflake_credentials()
    assert credentials is not None
    assert credentials() == "token-1"
    assert len(connect.exchanges) == 1
    assert connect.exchanges[0]["subject_token"] == "token"
    assert connect.exchanges[0]["audience"] == "guid-1"


def test_viewer_credentials_are_refreshed_near_expiry(connect, monkeypatch):
    now = 1000.0
    monkeypatch.setattr("chatlas._connect.time.time", lambda: now)
    credentials = snowflake_credentials()
    assert credentials is not None
    connect.token = "token-2"
    now += 500
    assert credentials() == "token-1"
    now += 50
    assert credentials() == "token-2"


@pytest.mark.parametrize(
    "integration",
    [
        ("databricks", "Viewer", f"https://{SNOWFLAKE_HOST}"),
        ("snowflake", "Service Account", f"https://{SNOWFLAKE_HOST}"),
        ("snowflake", "Viewer", "https://other.snowflakecomputing.com"),
    ],
)
def test_tokens_for_other_services_are_never_requested(connect, integration):
    connect.integrations = {"guid-2": integration}
    assert snowflake_credentials() is None
    assert connect.exchanges == []


def test_matching_integration_is_picked_from_several(connect):
    connect.integrations = {
        "guid-0": ("snowflake", "Viewer", "https://other.snowflakecomputing.com"),
        **connect.integrations,
    }
    assert snowflake_credentials() is not None
    assert [x["audience"] for x in connect.exchanges] == ["guid-1"]


def test_snowflake_account_names_match_despite_underscores(connect, monkeypatch):
    connect.integrations = {
        "guid-1": ("snowflake", "Viewer", "https://org-my_acct.snowflakecomputing.com")
    }
    monkeypatch.setenv("SNOWFLAKE_TOKEN", "shared")
    for account in ("org-my_acct", "org-my-acct"):
        access = resolve_access(account=account)
        assert access.authorization() == "Bearer token-1"


def test_viewer_not_logged_in(connect):
    connect.token = None
    with pytest.raises(ConnectCredentialsError, match="log in"):
        snowflake_credentials()


@pytest.mark.parametrize(
    "error,message",
    [
        ((404, 220), "log in"),  # Never logged in
        ((400, 235), "log in"),  # Login expired
        ((404, 4), "HTTP 404"),
    ],
)
def test_viewer_credentials_errors(connect, error, message):
    connect.exchange_error = error
    with pytest.raises(ConnectCredentialsError, match=message):
        snowflake_credentials()


def test_no_viewer_credentials_without_a_viewer(connect, monkeypatch):
    monkeypatch.setattr("chatlas._connect._connect_viewer_token", lambda: None)
    assert snowflake_credentials() is None
    assert connect.exchanges == []
