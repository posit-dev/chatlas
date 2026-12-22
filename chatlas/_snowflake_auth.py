from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

import httpx2
from platformdirs import user_config_path

from ._connect import connect_viewer_credentials
from ._utils import drop_none

if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey
    from snowflake.snowpark import Session

JWT_LIFETIME = 600
JWT_REFRESH_MARGIN = 60

LOGIN_PARAMS = {
    "user",
    "password",
    "private_key_file",
    "private_key",
    "authenticator",
    "token",
    "token_file_path",
}


@dataclass(frozen=True)
class SnowflakeAccess:
    """How to reach, and authenticate with, a Snowflake account."""

    base_url: str
    authorization: Callable[[], str]
    """Returns the `Authorization` header's value. Called on every request."""
    role: Optional[str] = None
    renew: Optional[Callable[[], None]] = None
    close: Callable[[], None] = lambda: None


def resolve_access(
    *,
    connection_name: Optional[str] = None,
    account: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    private_key_file: Optional[str] = None,
    private_key_file_pwd: Optional[str] = None,
    session: Optional["Session"] = None,
    credentials: Optional[Callable[[], str]] = None,
    kwargs: Optional[dict[str, "str | int"]] = None,
) -> SnowflakeAccess:
    if session is not None:
        return session_access(session, owned=False)

    explicit: dict[str, Any] = drop_none(
        {
            "account": account,
            "user": user,
            "password": password,
            "private_key_file": private_key_file,
            "private_key_file_pwd": private_key_file_pwd,
            # Like Snowpark, ignore case
            **{k.lower(): v for k, v in (kwargs or {}).items()},
        }
    )
    connection_name = explicit.pop("connection_name", connection_name)

    if connection_name is None:
        env_account = os.environ.get("SNOWFLAKE_ACCOUNT")
        if env_account:
            explicit.setdefault("account", env_account)
        if credentials is None and not LOGIN_PARAMS & explicit.keys():
            access = ambient_access(explicit)
            if access is not None:
                return access

    connections_file = explicit.get("connections_file_path")
    params = {**read_connection(connection_name, connections_file), **explicit}

    if credentials is not None:
        if not (params.get("account") or params.get("host")):
            raise ValueError(
                "`credentials` also needs to know your Snowflake account. Provide "
                "`account`, `connection_name`, or the `SNOWFLAKE_ACCOUNT` "
                "environment variable."
            )
        return bearer_access(params, credentials)

    token_provider = connection_token_provider(params, connection_name, explicit)
    if token_provider is not None:
        return bearer_access(params, token_provider)

    return session_access(
        create_session(drop_none({"connection_name": connection_name, **explicit})),
        owned=True,
    )


class SnowflakeHttpx2Auth(httpx2.Auth):
    """
    Authenticates requests to Cortex, replacing the SDK's own API key header.

    Snowflake reports some authentication failures (e.g., an expired session)
    as an HTTP 200, which the SDKs would otherwise parse as a model response.
    """

    def __init__(self, access: SnowflakeAccess):
        self._access = access

    def sync_auth_flow(self, request: httpx2.Request):
        set_authorization(request, self._access.authorization())
        response = yield request
        if is_json(response):
            response.read()
        if not is_disguised_auth_error(response):
            return
        if self._access.renew is not None:
            self._access.renew()
            set_authorization(request, self._access.authorization())
            response = yield request
            if is_json(response):
                response.read()
        if is_disguised_auth_error(response):
            response.status_code = 401

    async def async_auth_flow(self, request: httpx2.Request):
        set_authorization(request, await asyncio.to_thread(self._access.authorization))
        response = yield request
        if is_json(response):
            await response.aread()
        if not is_disguised_auth_error(response):
            return
        if self._access.renew is not None:
            await asyncio.to_thread(self._access.renew)
            set_authorization(
                request, await asyncio.to_thread(self._access.authorization)
            )
            response = yield request
            if is_json(response):
                await response.aread()
        if is_disguised_auth_error(response):
            response.status_code = 401


def set_authorization(request: httpx2.Request, value: str) -> None:
    request.headers.pop("x-api-key", None)
    request.headers["Authorization"] = value


def is_json(response: httpx2.Response) -> bool:
    return "json" in response.headers.get("content-type", "")


def is_disguised_auth_error(response: httpx2.Response) -> bool:
    if response.status_code != 200 or not is_json(response):
        return False
    try:
        body = response.json()
    except ValueError:
        return False
    # Snowflake's authentication errors are all numbered 390xxx.
    return isinstance(body, dict) and str(body.get("code", "")).startswith("390")


def ambient_access(params: dict[str, Any]) -> Optional[SnowflakeAccess]:
    if params.get("account"):
        viewer_token = connect_viewer_credentials(
            "snowflake",
            host=account_host(params),
            host_field="account_url",
        )
        if viewer_token is not None:
            return bearer_access(params, viewer_token)

        token = os.environ.get("SNOWFLAKE_TOKEN")
        if token:
            return bearer_access(params, lambda: token)

        user = os.environ.get("SNOWFLAKE_USER")
        private_key = os.environ.get("SNOWFLAKE_PRIVATE_KEY")
        if user and private_key:
            pem = (
                private_key.encode()
                if private_key.lstrip().startswith("-----BEGIN")
                else Path(private_key).expanduser().read_bytes()
            )
            key = load_rsa_key(pem, params.get("private_key_file_pwd"))
            if key is not None:
                return bearer_access(
                    params, KeyPairTokenProvider(params["account"], user, key)
                )

    if "posit-workbench" in os.environ.get("SNOWFLAKE_HOME", ""):
        connection = read_connection("workbench")
        account = params.get("account")
        if account is None or account == connection.get("account"):
            token_provider = connection_token_provider(connection, "workbench", {})
            if token_provider is not None:
                return bearer_access({**connection, **params}, token_provider)

    return None


def connection_token_provider(
    params: dict[str, Any],
    connection_name: Optional[str],
    explicit: dict[str, Any],
) -> Optional[Callable[[], str]]:
    """
    A provider of REST API tokens, or None if these connection parameters
    can only be used by logging in to a Snowpark session.
    """
    if not (params.get("account") or params.get("host")):
        return None

    if params.get("private_key_file") and params.get("account") and params.get("user"):
        key = load_rsa_key(
            Path(params["private_key_file"]).expanduser().read_bytes(),
            params.get("private_key_file_pwd"),
        )
        if key is None:
            return None
        return KeyPairTokenProvider(params["account"], params["user"], key)

    if str(params.get("authenticator", "")).upper() not in (
        "OAUTH",
        "PROGRAMMATIC_ACCESS_TOKEN",
    ):
        return None

    if params.get("token_file_path"):
        token_file = Path(params["token_file_path"]).expanduser()
        return lambda: token_file.read_text().strip()

    if params.get("token"):
        if "token" in explicit:
            return lambda: params["token"]
        # Posit Workbench rotates the token in this file.
        connections_file = explicit.get("connections_file_path")
        return lambda: read_connection(connection_name, connections_file)["token"]

    return None


def bearer_access(
    params: dict[str, Any], token_provider: Callable[[], str]
) -> SnowflakeAccess:
    return SnowflakeAccess(
        base_url=f"https://{account_host(params)}",
        authorization=lambda: f"Bearer {token_provider()}",
        role=params.get("role"),
    )


def account_host(params: dict[str, Any]) -> str:
    # https://docs.snowflake.com/en/user-guide/organizations-connect
    if params.get("host"):
        return params["host"]
    account: str = params["account"]
    region = params.get("region")
    # Snowflake leaves its original region, us-west-2, out of hostnames.
    if region and region != "us-west-2":
        account = f"{account.partition('.')[0]}.{region}"
    domain = "cn" if ".cn-" in account.lower() else "com"
    return f"{account.replace('_', '-')}.snowflakecomputing.{domain}"


class KeyPairTokenProvider:
    """
    Signs the JWTs that Snowflake accepts for key-pair authentication.

    https://docs.snowflake.com/en/developer-guide/snowflake-rest-api/authentication
    """

    def __init__(self, account: str, user: str, key: "RSAPrivateKey"):
        from cryptography.hazmat.primitives import serialization

        # The account's name, without any region or privatelink suffix (or, for
        # `.global` accounts, external id).
        separator = "-" if ".global" in account else "."
        self._subject = f"{account.partition(separator)[0]}.{user}".upper()
        public_key = key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        fingerprint = base64.b64encode(hashlib.sha256(public_key).digest()).decode()
        self._issuer = f"{self._subject}.SHA256:{fingerprint}"
        self._key = key
        self._cached: Optional[tuple[str, float]] = None

    def __call__(self) -> str:
        import jwt

        now = time.time()
        if self._cached is not None:
            token, expires_at = self._cached
            if now < expires_at - JWT_REFRESH_MARGIN:
                return token

        expires_at = now + JWT_LIFETIME
        token = jwt.encode(
            {
                "iss": self._issuer,
                "sub": self._subject,
                "iat": int(now),
                "exp": int(expires_at),
            },
            self._key,
            algorithm="RS256",
        )
        self._cached = (token, expires_at)
        return token


def load_rsa_key(
    pem: bytes, password: "str | bytes | None"
) -> Optional["RSAPrivateKey"]:
    try:
        import jwt  # noqa: F401
        from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey
        from cryptography.hazmat.primitives.serialization import load_pem_private_key
    except ImportError:
        raise ImportError(
            "Snowflake key-pair authentication requires the `cryptography` and "
            "`PyJWT` packages. "
            "Install them with `pip install 'chatlas[snowflake]'`."
        )

    if isinstance(password, str):
        password = password.encode()
    key = load_pem_private_key(pem, password=password)
    return key if isinstance(key, RSAPrivateKey) else None


def read_connection(
    name: Optional[str], connections_file: Optional[str] = None
) -> dict[str, Any]:
    """
    Read a named connection the way Snowflake's Python connector does.

    https://docs.snowflake.com/en/developer-guide/python-connector/python-connector-connect
    """
    if name is None:
        return {}

    env_connections = os.environ.get("SNOWFLAKE_CONNECTIONS")
    if env_connections:
        return parse_toml(env_connections).get(name, {})

    if connections_file:
        text = Path(connections_file).expanduser().read_text("utf-8")
        return parse_toml(text).get(name, {})

    home = Path(os.environ.get("SNOWFLAKE_HOME", "~/.snowflake")).expanduser()
    if not home.exists():
        home = user_config_path("snowflake", appauthor=False)

    # When it exists, connections.toml replaces config.toml's [connections].
    if (home / "connections.toml").exists():
        connections = parse_toml((home / "connections.toml").read_text("utf-8"))
    elif (home / "config.toml").exists():
        config = parse_toml((home / "config.toml").read_text("utf-8"))
        connections = config.get("connections", {})
    else:
        connections = {}
    return connections.get(name, {})


def parse_toml(text: str) -> dict[str, Any]:
    if tomllib is None:
        raise ImportError(
            "Reading Snowflake connections requires the `tomli` package. "
            "Install it with `pip install 'chatlas[snowflake]'`."
        )
    return tomllib.loads(text)


def create_session(configs: dict[str, Any]) -> "Session":
    try:
        from snowflake.snowpark import Session
    except ImportError:
        raise ImportError(
            "`ChatSnowflake()` didn't find key-pair or token credentials to use. "
            "Other ways of logging in, such as a password or single sign-on, "
            "require Snowpark: `pip install snowflake-snowpark-python`."
        )
    return Session.builder.configs({"application": partner(), **configs}).create()


def session_access(session: "Session", *, owned: bool) -> SnowflakeAccess:
    connection = session.connection

    def authorization() -> str:
        # The connector has no public way to get at the session's token.
        token = getattr(connection.rest, "token", None)
        if not token:
            raise RuntimeError("The Snowflake session is closed.")
        return f'Snowflake Token="{token}"'

    def renew() -> None:
        # The connector renews an expired token itself when it runs a query.
        session.sql("SELECT 1").collect()

    return SnowflakeAccess(
        base_url=f"https://{connection.host}",
        authorization=authorization,
        renew=renew,
        close=session.close if owned else lambda: None,
    )


def partner() -> str:
    # How Snowflake identifies "partner applications".
    return os.environ.get("SF_PARTNER", "py_chatlas")
