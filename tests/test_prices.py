import json
from pathlib import Path
from typing import Any

import pytest
import requests
from chatlas import _prices, update_model_prices
from chatlas._prices import prices_bundled, prices_get
from chatlas._tokens import get_token_cost

NEW_PRICE = {
    "provider": "OpenAI",
    "model": "brand-new-model",
    "variant": "",
    "input": 1.0,
    "output": 2.0,
}


def snapshot(**kwargs: Any) -> bytes:
    contents = {
        "schema_version": 1,
        "min_ellmer_version": "0.5.0",
        "updated_at": "2999-01-01T00:00:00Z",
        "data": [NEW_PRICE],
        **kwargs,
    }
    return json.dumps(contents).encode()


@pytest.fixture
def cache_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "chatlas" / "prices.json"
    monkeypatch.setattr(_prices, "prices_cache_path", lambda: path)
    prices_get.cache_clear()
    yield path
    prices_get.cache_clear()


def write_cache(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True)
    path.write_bytes(content)


def mock_download(
    monkeypatch: pytest.MonkeyPatch, content: bytes, status_code: int = 200
) -> None:
    def get(url: str, **kwargs: Any) -> requests.Response:
        response = requests.Response()
        response.status_code = status_code
        response._content = content
        return response

    monkeypatch.setattr(requests, "get", get)


def test_update_applies_now_and_in_later_sessions(
    cache_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mock_download(monkeypatch, snapshot())
    tokens = (1_000_000, 1_000_000, 0)
    assert get_token_cost("OpenAI", "brand-new-model", tokens) is None

    assert update_model_prices() is True
    assert get_token_cost("OpenAI", "brand-new-model", tokens) == 3.0

    prices_get.cache_clear()
    assert get_token_cost("OpenAI", "brand-new-model", tokens) == 3.0

    assert update_model_prices() is False


def test_update_ignores_download_older_than_bundled_prices(
    cache_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mock_download(monkeypatch, snapshot(updated_at="2000-01-01T00:00:00Z"))
    assert update_model_prices() is False
    assert not cache_path.exists()


@pytest.mark.parametrize(
    ("content", "status_code", "error", "match"),
    [
        (b"", 404, RuntimeError, "existing prices are unchanged"),
        (b"not json", 200, ValueError, "not in the expected format"),
        (b"[]", 200, ValueError, "not in the expected format"),
        (snapshot(data=[{"model": "x"}]), 200, ValueError, "not in the expected"),
        (snapshot(schema_version=2, data={}), 200, ValueError, "Update chatlas"),
        (snapshot(schema_version=0), 200, ValueError, "older format"),
        (
            snapshot(data=[{**NEW_PRICE, "input": -1.0}]),
            200,
            ValueError,
            "not in the expected",
        ),
    ],
)
def test_failed_update_keeps_existing_cache(
    cache_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: bytes,
    status_code: int,
    error: type[Exception],
    match: str,
):
    existing = snapshot()
    write_cache(cache_path, existing)
    mock_download(monkeypatch, content, status_code)

    with pytest.raises(error, match=match):
        update_model_prices()

    assert cache_path.read_bytes() == existing
    assert prices_get()["data"][0]["model"] == "brand-new-model"


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        snapshot(updated_at="2000-01-01T00:00:00Z"),
        snapshot(schema_version=2),
        snapshot(data=[{"model": "x"}]),
    ],
    ids=["corrupt", "older-than-bundled", "other-schema", "missing-fields"],
)
def test_unusable_cache_falls_back_to_bundled_prices(cache_path: Path, content: bytes):
    write_cache(cache_path, content)
    assert prices_get() == prices_bundled()


def test_update_explains_connection_failure(
    cache_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def get(*args: Any, **kwargs: Any) -> requests.Response:
        raise requests.ConnectionError("no network")

    monkeypatch.setattr(requests, "get", get)

    with pytest.raises(RuntimeError, match="existing prices are unchanged") as exc:
        update_model_prices()
    assert isinstance(exc.value.__cause__, requests.ConnectionError)


def test_update_preserves_cache_if_write_fails(
    cache_path: Path, monkeypatch: pytest.MonkeyPatch
):
    existing = snapshot(updated_at="2001-01-01T00:00:00Z")
    write_cache(cache_path, existing)
    mock_download(monkeypatch, snapshot(data=[{**NEW_PRICE, "input": 9.0}]))

    def broken_replace(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(_prices.os, "replace", broken_replace)

    with pytest.raises(OSError, match="disk full"):
        update_model_prices()

    assert cache_path.read_bytes() == existing
    assert list(cache_path.parent.iterdir()) == [cache_path]
