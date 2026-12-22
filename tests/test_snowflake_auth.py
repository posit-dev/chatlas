"""Snowflake credential resolution and auth, none of which needs live credentials."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Callable
from unittest.mock import MagicMock

import httpx2
import pytest

jwt = pytest.importorskip("jwt")
pytest.importorskip("cryptography")

from chatlas import _snowflake_auth as auth  # noqa: E402
from chatlas._snowflake_auth import (  # noqa: E402
    SnowflakeAccess,
    SnowflakeHttpx2Auth,
    resolve_access,
)
from cryptography.hazmat.primitives import serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import rsa  # noqa: E402

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def pem(password: bytes | None = None) -> bytes:
    return KEY.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.BestAvailableEncryption(password)
        if password
        else serialization.NoEncryption(),
    )


def decode(authorization: str) -> dict[str, Any]:
    scheme, token = authorization.split(" ", 1)
    assert scheme == "Bearer"
    return jwt.decode(token, KEY.public_key(), algorithms=["RS256"])


@pytest.fixture(autouse=True)
def snowflake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("ACCOUNT", "CONNECTIONS", "TOKEN", "USER", "PRIVATE_KEY"):
        monkeypatch.delenv(f"SNOWFLAKE_{name}", raising=False)
    monkeypatch.delenv("SF_PARTNER", raising=False)
    home = tmp_path / "posit-workbench"
    home.mkdir()
    monkeypatch.setenv("SNOWFLAKE_HOME", str(home))
    return home


@pytest.fixture
def snowpark(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    session = make_session()
    module = MagicMock()
    module.Session.builder.configs.return_value.create.return_value = session
    module.session = session
    monkeypatch.setitem(sys.modules, "snowflake", MagicMock(snowpark=module))
    monkeypatch.setitem(sys.modules, "snowflake.snowpark", module)
    return module


def make_session() -> MagicMock:
    session = MagicMock()
    session.connection.host = "acct.snowflakecomputing.com"
    session.connection.rest.token = "tok-1"
    return session


def write_connections(home: Path, text: str) -> None:
    (home / "connections.toml").write_text(text)


# Resolution ----------------------------------------------------------------


def test_key_pair_from_connection(snowflake_home: Path, tmp_path: Path):
    key_file = tmp_path / "key.p8"
    key_file.write_bytes(pem(b"secret"))
    write_connections(
        snowflake_home,
        f"""
        [dev]
        account = "org-my_acct"
        user = "me@example.com"
        role = "ANALYST"
        private_key_file = "{key_file}"
        private_key_file_pwd = "secret"
        """,
    )
    access = resolve_access(connection_name="dev")
    # Snowflake hosts use hyphens where account names have underscores, but the
    # JWT has to name the account itself.
    assert access.base_url == "https://org-my-acct.snowflakecomputing.com"
    assert access.role == "ANALYST"
    claims = decode(access.authorization())
    assert claims["sub"] == "ORG-MY_ACCT.ME@EXAMPLE.COM"
    assert claims["iss"].startswith("ORG-MY_ACCT.ME@EXAMPLE.COM.SHA256:")


def test_explicit_arguments_override_connection(snowflake_home: Path, tmp_path: Path):
    key_file = tmp_path / "key.p8"
    key_file.write_bytes(pem())
    write_connections(
        snowflake_home,
        f'[dev]\naccount = "a"\nuser = "u"\nprivate_key_file = "{key_file}"\n',
    )
    access = resolve_access(connection_name="dev", user="other")
    assert decode(access.authorization())["sub"] == "A.OTHER"


@pytest.mark.parametrize(
    "account,expected",
    [
        ("xy12345.us-east-1", "XY12345"),
        ("acct.privatelink", "ACCT"),
        ("acct-extid.global", "ACCT"),
    ],
)
def test_jwt_account_drops_locator_suffix(account: str, expected: str, tmp_path: Path):
    key_file = tmp_path / "key.p8"
    key_file.write_bytes(pem())
    access = resolve_access(account=account, user="u", private_key_file=str(key_file))
    assert access.base_url == f"https://{account}.snowflakecomputing.com"
    assert decode(access.authorization())["sub"] == f"{expected}.U"


def test_jwt_is_cached_until_near_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    now = 1_000_000.0
    monkeypatch.setattr(auth.time, "time", lambda: now)
    key_file = tmp_path / "key.p8"
    key_file.write_bytes(pem())
    access = resolve_access(account="a", user="u", private_key_file=str(key_file))
    first = access.authorization()
    now += 60
    assert access.authorization() == first
    now += 500
    assert access.authorization() != first


def test_token_from_connection_is_reread(snowflake_home: Path):
    text = '[workbench]\naccount = "a"\nauthenticator = "oauth"\ntoken = "{}"\n'
    write_connections(snowflake_home, text.format("one"))
    access = resolve_access(connection_name="workbench")
    assert access.authorization() == "Bearer one"
    write_connections(snowflake_home, text.format("two"))
    assert access.authorization() == "Bearer two"


def test_config_toml_connections(snowflake_home: Path):
    (snowflake_home / "config.toml").write_text(
        '[connections.pat]\naccount = "a"\n'
        'authenticator = "PROGRAMMATIC_ACCESS_TOKEN"\ntoken = "t"\n'
    )
    assert resolve_access(connection_name="pat").authorization() == "Bearer t"


def test_connections_from_environment_variable(
    snowflake_home: Path, monkeypatch: pytest.MonkeyPatch
):
    connection = '[main]\naccount = "{0}"\nauthenticator = "oauth"\ntoken = "{0}"\n'
    write_connections(snowflake_home, connection.format("file"))
    monkeypatch.setenv("SNOWFLAKE_CONNECTIONS", connection.format("env"))
    access = resolve_access(connection_name="main")
    assert access.base_url == "https://env.snowflakecomputing.com"
    assert access.authorization() == "Bearer env"


def test_connections_file_path(snowflake_home: Path, tmp_path: Path):
    connection = '[main]\naccount = "{0}"\nauthenticator = "oauth"\ntoken = "{1}"\n'
    write_connections(snowflake_home, connection.format("default", "default"))
    custom = tmp_path / "custom.toml"
    custom.write_text(connection.format("custom", "one"))
    access = resolve_access(
        connection_name="main", kwargs={"connections_file_path": str(custom)}
    )
    assert access.base_url == "https://custom.snowflakecomputing.com"
    assert access.authorization() == "Bearer one"
    custom.write_text(connection.format("custom", "two"))
    assert access.authorization() == "Bearer two"


@pytest.mark.parametrize(
    "account,region,expected",
    [
        ("xy12345", "us-east-1", "xy12345.us-east-1.snowflakecomputing.com"),
        ("xy12345.us-east-1", "eu-west-1", "xy12345.eu-west-1.snowflakecomputing.com"),
        ("xy12345", "us-west-2", "xy12345.snowflakecomputing.com"),
        ("xy12345", "cn-north-1", "xy12345.cn-north-1.snowflakecomputing.cn"),
    ],
)
def test_region(account: str, region: str, expected: str):
    access = resolve_access(
        account=account, credentials=lambda: "t", kwargs={"region": region}
    )
    assert access.base_url == f"https://{expected}"


def test_ambient_token(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "a")
    monkeypatch.setenv("SNOWFLAKE_TOKEN", "t")
    access = resolve_access()
    assert access.base_url == "https://a.snowflakecomputing.com"
    assert access.authorization() == "Bearer t"


@pytest.mark.parametrize("as_path", [True, False])
def test_ambient_key_pair(
    as_path: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    key_file = tmp_path / "key.p8"
    key_file.write_bytes(pem())
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "a")
    monkeypatch.setenv("SNOWFLAKE_USER", "u")
    monkeypatch.setenv(
        "SNOWFLAKE_PRIVATE_KEY", str(key_file) if as_path else pem().decode()
    )
    assert decode(resolve_access().authorization())["sub"] == "A.U"


def test_ambient_workbench(snowflake_home: Path):
    write_connections(
        snowflake_home,
        '[workbench]\naccount = "a"\nauthenticator = "oauth"\ntoken = "t"\n',
    )
    access = resolve_access()
    assert access.base_url == "https://a.snowflakecomputing.com"
    assert access.authorization() == "Bearer t"


def test_ambient_workbench_ignored_for_other_account(
    snowflake_home: Path, snowpark: MagicMock
):
    write_connections(
        snowflake_home,
        '[workbench]\naccount = "a"\nauthenticator = "oauth"\ntoken = "t"\n',
    )
    resolve_access(account="b")
    snowpark.Session.builder.configs.assert_called_once()


def test_connect_viewer_beats_ambient_token(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "my_acct")
    monkeypatch.setenv("SNOWFLAKE_TOKEN", "env-token")
    lookup = MagicMock(return_value=lambda: "viewer-token")
    monkeypatch.setattr(auth, "connect_viewer_credentials", lookup)

    assert resolve_access().authorization() == "Bearer viewer-token"
    assert lookup.call_args.kwargs["host"] == "my-acct.snowflakecomputing.com"

    lookup.return_value = None
    assert resolve_access().authorization() == "Bearer env-token"

    # Explicit credentials never consult Connect
    lookup.reset_mock()
    access = resolve_access(credentials=lambda: "mine")
    assert access.authorization() == "Bearer mine"
    lookup.assert_not_called()


def test_explicit_login_beats_ambient_token(
    monkeypatch: pytest.MonkeyPatch, snowpark: MagicMock
):
    monkeypatch.setenv("SNOWFLAKE_TOKEN", "t")
    access = resolve_access(account="a", user="u", password="p")
    assert access.authorization() == 'Snowflake Token="tok-1"'


def test_uppercase_login_kwargs_beat_ambient_token(
    snowpark: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SNOWFLAKE_TOKEN", "ambient")
    access = resolve_access(account="acct", kwargs={"USER": "u", "PASSWORD": "p"})
    assert access.authorization() == 'Snowflake Token="tok-1"'


def test_connection_name_in_kwargs_beats_ambient_token(
    snowflake_home: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "ambient")
    monkeypatch.setenv("SNOWFLAKE_TOKEN", "ambient")
    write_connections(
        snowflake_home,
        '[main]\naccount = "acct"\nauthenticator = "oauth"\ntoken = "file"\n',
    )
    access = resolve_access(kwargs={"connection_name": "main"})
    assert access.base_url == "https://acct.snowflakecomputing.com"
    assert access.authorization() == "Bearer file"


def test_credentials_callable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "a")
    access = resolve_access(credentials=lambda: "mine")
    assert access.authorization() == "Bearer mine"


def test_credentials_need_an_account():
    with pytest.raises(ValueError, match="account"):
        resolve_access(credentials=lambda: "mine")


# Snowpark ------------------------------------------------------------------


def test_password_uses_an_owned_session(snowpark: MagicMock):
    access = resolve_access(
        account="a", user="u", password="p", kwargs={"warehouse": "w"}
    )
    configs = snowpark.Session.builder.configs.call_args.args[0]
    assert configs == {
        "account": "a",
        "user": "u",
        "password": "p",
        "warehouse": "w",
        "application": "py_chatlas",
    }
    access.close()
    snowpark.session.close.assert_called_once()


def test_supplied_session_is_not_closed():
    session = make_session()
    access = resolve_access(session=session)
    assert access.base_url == "https://acct.snowflakecomputing.com"
    assert access.authorization() == 'Snowflake Token="tok-1"'
    access.close()
    session.close.assert_not_called()


def test_closed_session_error():
    session = make_session()
    access = resolve_access(session=session)
    session.connection.rest = None
    with pytest.raises(RuntimeError, match="session is closed"):
        access.authorization()


def test_missing_snowpark_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "snowflake.snowpark", None)
    with pytest.raises(ImportError, match="pip install snowflake-snowpark-python"):
        resolve_access(account="a", user="u", password="p")


# HTTP auth -----------------------------------------------------------------

EXPIRED = {"code": "390112", "message": "Your session has expired."}


def send(
    handler: Callable[[httpx2.Request], httpx2.Response],
    access: SnowflakeAccess,
    is_async: bool,
) -> httpx2.Response:
    http_auth = SnowflakeHttpx2Auth(access)
    transport = httpx2.MockTransport(handler)
    headers = {"x-api-key": "not-used"}
    if not is_async:
        with httpx2.Client(auth=http_auth, transport=transport) as client:
            return client.post("https://x.test", headers=headers, json={"a": 1})

    async def go() -> httpx2.Response:
        async with httpx2.AsyncClient(auth=http_auth, transport=transport) as client:
            return await client.post("https://x.test", headers=headers, json={"a": 1})

    return asyncio.run(go())


@pytest.mark.parametrize("is_async", [False, True])
def test_expired_session_is_renewed_and_retried(is_async: bool):
    session = make_session()

    def renew(*args: Any) -> MagicMock:
        session.connection.rest.token = "tok-2"
        return MagicMock()

    session.sql.side_effect = renew
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert "x-api-key" not in request.headers
        assert json.loads(request.content) == {"a": 1}
        seen.append(request.headers["Authorization"])
        ok = "tok-2" in seen[-1]
        return httpx2.Response(200, json={"id": "msg"} if ok else EXPIRED)

    response = send(handler, resolve_access(session=session), is_async)
    assert seen == ['Snowflake Token="tok-1"', 'Snowflake Token="tok-2"']
    assert response.status_code == 200
    assert response.json() == {"id": "msg"}


@pytest.mark.parametrize("is_async", [False, True])
def test_auth_error_sent_as_200_becomes_401(is_async: bool):
    calls: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        return httpx2.Response(200, json=EXPIRED)

    access = SnowflakeAccess(
        base_url="https://x.test", authorization=lambda: "Bearer t"
    )
    response = send(handler, access, is_async)
    assert response.status_code == 401
    assert response.json() == EXPIRED
    assert len(calls) == 1


def test_streaming_response_is_not_consumed():
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=httpx2.ByteStream(b"data: 1\n\n"),
        )

    access = SnowflakeAccess(
        base_url="https://x.test", authorization=lambda: "Bearer t"
    )
    with httpx2.Client(
        auth=SnowflakeHttpx2Auth(access), transport=httpx2.MockTransport(handler)
    ) as client:
        with client.stream("POST", "https://x.test") as response:
            assert not response.is_stream_consumed
            assert list(response.iter_lines()) == ["data: 1", ""]
