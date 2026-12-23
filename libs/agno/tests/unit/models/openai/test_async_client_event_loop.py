import asyncio
from typing import Optional

import httpx
import pytest

from agno.models.openai import OpenAIChat, OpenAILike, OpenAIResponses


def _running_loop() -> Optional[asyncio.AbstractEventLoop]:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


class _LoopBoundAsyncOpenAI:
    """Fake AsyncOpenAI client whose use fails after the event loop changes, like an httpx pool."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._closed = False
        self.created_on_loop = _running_loop()

    def is_closed(self) -> bool:
        return self._closed

    async def request(self) -> str:
        if self.created_on_loop is not asyncio.get_running_loop():
            raise RuntimeError("Event loop is closed")
        return "ok"


class _FakeSyncOpenAI:
    def __init__(self, **kwargs):
        self._closed = False

    def is_closed(self) -> bool:
        return self._closed


_CLIENT_TARGETS = [
    pytest.param("agno.models.openai.chat.AsyncOpenAIClient", OpenAIChat, id="openai-chat"),
    pytest.param("agno.models.openai.chat.AsyncOpenAIClient", OpenAILike, id="openai-like"),
    pytest.param("agno.models.openai.responses.AsyncOpenAI", OpenAIResponses, id="openai-responses"),
]


def _make_model(model_cls, **kwargs):
    return model_cls(id="gpt-4o-mini", api_key="test-key", **kwargs)


@pytest.mark.parametrize("target, model_cls", _CLIENT_TARGETS)
def test_async_client_recreated_on_new_event_loop(monkeypatch, target, model_cls):
    monkeypatch.setattr(target, _LoopBoundAsyncOpenAI)
    model = _make_model(model_cls)
    clients = []

    async def ask():
        client = model.get_async_client()
        clients.append(client)
        return await client.request()

    # Two separate event loops, as with two asyncio.run() calls on the same model.
    assert asyncio.run(ask()) == "ok"
    assert asyncio.run(ask()) == "ok"

    assert len(clients) == 2
    assert clients[0] is not clients[1]
    assert clients[0].created_on_loop is not clients[1].created_on_loop


@pytest.mark.parametrize("target, model_cls", _CLIENT_TARGETS)
def test_async_client_reused_within_same_event_loop(monkeypatch, target, model_cls):
    monkeypatch.setattr(target, _LoopBoundAsyncOpenAI)
    model = _make_model(model_cls)

    async def ask():
        return model.get_async_client(), model.get_async_client()

    first_client, second_client = asyncio.run(ask())
    assert first_client is second_client


@pytest.mark.parametrize("target, model_cls", _CLIENT_TARGETS)
def test_user_provided_async_client_is_kept_across_event_loops(monkeypatch, target, model_cls):
    def fail_if_called(**kwargs):
        raise AssertionError("The model must not create a client when one is supplied")

    monkeypatch.setattr(target, fail_if_called)
    supplied_client = _LoopBoundAsyncOpenAI()
    model = _make_model(model_cls, async_client=supplied_client)

    async def ask():
        return model.get_async_client()

    assert asyncio.run(ask()) is supplied_client
    assert asyncio.run(ask()) is supplied_client


@pytest.mark.parametrize("target, model_cls", _CLIENT_TARGETS)
def test_user_provided_http_client_is_kept_across_event_loops(monkeypatch, target, model_cls):
    monkeypatch.setattr(target, _LoopBoundAsyncOpenAI)
    http_client = httpx.AsyncClient()
    try:
        model = _make_model(model_cls, http_client=http_client)

        async def ask():
            return model.get_async_client()

        first_client = asyncio.run(ask())
        second_client = asyncio.run(ask())

        assert first_client is second_client
        assert first_client.kwargs["http_client"] is http_client
    finally:
        asyncio.run(http_client.aclose())


def test_sync_client_is_not_affected_by_async_event_loops(monkeypatch):
    monkeypatch.setattr("agno.models.openai.chat.OpenAIClient", _FakeSyncOpenAI)
    monkeypatch.setattr("agno.models.openai.chat.AsyncOpenAIClient", _LoopBoundAsyncOpenAI)
    model = _make_model(OpenAIChat)

    sync_client = model.get_client()
    assert model.get_client() is sync_client

    async def ask():
        return await model.get_async_client().request()

    assert asyncio.run(ask()) == "ok"
    assert asyncio.run(ask()) == "ok"

    # The sync path still reuses its own client after async runs on other loops.
    assert model.get_client() is sync_client
