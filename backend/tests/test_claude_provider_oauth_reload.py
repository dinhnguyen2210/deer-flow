"""Tests for ClaudeChatModel picking up rotated Claude Code OAuth tokens.

A ClaudeChatModel captured its OAuth token once in ``model_post_init``. Long-lived
instances (e.g. the memory updater) kept sending that token after it expired, or
after Claude Code / the credential loader rotated it — rotation revokes the old
token — so requests failed with "OAuth access token has expired / been revoked".
"""

import asyncio
import time
from unittest import mock

import anthropic
import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

import deerflow.models.credential_loader as cl
from deerflow.models.claude_provider import ClaudeChatModel
from deerflow.models.credential_loader import ClaudeCodeCredential

OLD = "sk-ant-oat01-old"
NEW = "sk-ant-oat01-new"


def _make_model(*, from_claude_code: bool = True, expires_at: int = 0) -> ClaudeChatModel:
    with mock.patch.object(ClaudeChatModel, "model_post_init"):
        m = ClaudeChatModel(model="claude-sonnet-4-6", anthropic_api_key=OLD)  # type: ignore[call-arg]
    m._is_oauth = True
    m._oauth_access_token = OLD
    m._oauth_from_claude_code = from_claude_code
    m._oauth_expires_at = expires_at
    return m


def _auth_error(message: str = "OAuth access token has been revoked.") -> anthropic.AuthenticationError:
    response = httpx.Response(401, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    return anthropic.AuthenticationError(message, response=response, body=None)


def _cred(token: str, expires_at: int = 0) -> ClaudeCodeCredential:
    return ClaudeCodeCredential(access_token=token, expires_at=expires_at, source="claude-code")


def test_rejected_token_reloads_and_retries_once():
    model = _make_model()
    sent_tokens: list[str] = []

    def fake_generate(self, messages, stop=None, **kwargs):
        sent_tokens.append(self._oauth_access_token)
        if len(sent_tokens) == 1:
            raise _auth_error()
        return "ok"

    with (
        mock.patch.object(ChatAnthropic, "_generate", fake_generate),
        mock.patch.object(cl, "load_claude_code_credential", return_value=_cred(NEW)),
        mock.patch.object(ClaudeChatModel, "_patch_client_oauth"),
    ):
        assert model._generate([HumanMessage("hi")]) == "ok"

    assert sent_tokens == [OLD, NEW]


def test_rejected_token_raises_when_credential_unchanged():
    model = _make_model()
    calls = 0

    def fake_generate(self, messages, stop=None, **kwargs):
        nonlocal calls
        calls += 1
        raise _auth_error()

    with (
        mock.patch.object(ChatAnthropic, "_generate", fake_generate),
        mock.patch.object(cl, "load_claude_code_credential", return_value=_cred(OLD)),
        mock.patch.object(ClaudeChatModel, "_patch_client_oauth"),
        pytest.raises(anthropic.AuthenticationError),
    ):
        model._generate([HumanMessage("hi")])

    assert calls == 1


def test_auth_retry_happens_only_once():
    model = _make_model()
    calls = 0

    def fake_generate(self, messages, stop=None, **kwargs):
        nonlocal calls
        calls += 1
        raise _auth_error()

    tokens = iter([_cred(NEW), _cred("sk-ant-oat01-newer")])
    with (
        mock.patch.object(ChatAnthropic, "_generate", fake_generate),
        mock.patch.object(cl, "load_claude_code_credential", side_effect=lambda: next(tokens)),
        mock.patch.object(ClaudeChatModel, "_patch_client_oauth"),
        pytest.raises(anthropic.AuthenticationError),
    ):
        model._generate([HumanMessage("hi")])

    assert calls == 2


def test_near_expiry_token_is_reloaded_before_request():
    model = _make_model(expires_at=int(time.time() * 1000) + 30_000)
    sent_tokens: list[str] = []

    def fake_generate(self, messages, stop=None, **kwargs):
        sent_tokens.append(self._oauth_access_token)
        return "ok"

    fresh_expiry = int(time.time() * 1000) + 3_600_000
    with (
        mock.patch.object(ChatAnthropic, "_generate", fake_generate),
        mock.patch.object(cl, "load_claude_code_credential", return_value=_cred(NEW, fresh_expiry)) as loader,
        mock.patch.object(ClaudeChatModel, "_patch_client_oauth"),
    ):
        model._generate([HumanMessage("hi")])

    loader.assert_called_once()
    assert sent_tokens == [NEW]
    assert model._oauth_expires_at == fresh_expiry


def test_fresh_token_does_not_touch_credential_file():
    model = _make_model(expires_at=int(time.time() * 1000) + 3_600_000)

    with (
        mock.patch.object(ChatAnthropic, "_generate", return_value="ok"),
        mock.patch.object(cl, "load_claude_code_credential") as loader,
        mock.patch.object(ClaudeChatModel, "_patch_client_oauth"),
    ):
        model._generate([HumanMessage("hi")])

    loader.assert_not_called()


def test_explicit_oauth_token_is_never_reloaded():
    model = _make_model(from_claude_code=False)

    with (
        mock.patch.object(ChatAnthropic, "_generate", side_effect=_auth_error()),
        mock.patch.object(cl, "load_claude_code_credential") as loader,
        mock.patch.object(ClaudeChatModel, "_patch_client_oauth"),
        pytest.raises(anthropic.AuthenticationError),
    ):
        model._generate([HumanMessage("hi")])

    loader.assert_not_called()


def test_async_rejected_token_reloads_and_retries_once():
    model = _make_model()
    sent_tokens: list[str] = []

    async def fake_agenerate(self, messages, stop=None, **kwargs):
        sent_tokens.append(self._oauth_access_token)
        if len(sent_tokens) == 1:
            raise _auth_error("OAuth access token has expired. Re-authenticate to continue.")
        return "ok"

    with (
        mock.patch.object(ChatAnthropic, "_agenerate", fake_agenerate),
        mock.patch.object(cl, "load_claude_code_credential", return_value=_cred(NEW)),
        mock.patch.object(ClaudeChatModel, "_patch_client_oauth"),
    ):
        assert asyncio.run(model._agenerate([HumanMessage("hi")])) == "ok"

    assert sent_tokens == [OLD, NEW]


def test_async_stream_rejected_before_output_reloads_and_retries():
    # The agent path streams (_agenerate_with_cache -> _astream), bypassing _agenerate.
    model = _make_model()
    sent_tokens: list[str] = []

    async def fake_astream(self, messages, stop=None, run_manager=None, **kwargs):
        sent_tokens.append(self._oauth_access_token)
        if len(sent_tokens) == 1:
            raise _auth_error("OAuth access token has expired. Re-authenticate to continue.")
        yield "a"
        yield "b"

    async def collect():
        return [chunk async for chunk in model._astream([HumanMessage("hi")])]

    with (
        mock.patch.object(ChatAnthropic, "_astream", fake_astream),
        mock.patch.object(cl, "load_claude_code_credential", return_value=_cred(NEW)),
        mock.patch.object(ClaudeChatModel, "_patch_client_oauth"),
    ):
        assert asyncio.run(collect()) == ["a", "b"]

    assert sent_tokens == [OLD, NEW]


def test_async_stream_rejected_after_output_is_not_retried():
    model = _make_model()
    calls = 0

    async def fake_astream(self, messages, stop=None, run_manager=None, **kwargs):
        nonlocal calls
        calls += 1
        yield "a"
        raise _auth_error()

    async def collect():
        return [chunk async for chunk in model._astream([HumanMessage("hi")])]

    with (
        mock.patch.object(ChatAnthropic, "_astream", fake_astream),
        mock.patch.object(cl, "load_claude_code_credential", return_value=_cred(NEW)) as loader,
        mock.patch.object(ClaudeChatModel, "_patch_client_oauth"),
        pytest.raises(anthropic.AuthenticationError),
    ):
        asyncio.run(collect())

    assert calls == 1
    loader.assert_not_called()


def test_sync_stream_rejected_before_output_reloads_and_retries():
    model = _make_model()
    sent_tokens: list[str] = []

    def fake_stream(self, messages, stop=None, run_manager=None, **kwargs):
        sent_tokens.append(self._oauth_access_token)
        if len(sent_tokens) == 1:
            raise _auth_error()
        yield "a"

    with (
        mock.patch.object(ChatAnthropic, "_stream", fake_stream),
        mock.patch.object(cl, "load_claude_code_credential", return_value=_cred(NEW)),
        mock.patch.object(ClaudeChatModel, "_patch_client_oauth"),
    ):
        assert list(model._stream([HumanMessage("hi")])) == ["a"]

    assert sent_tokens == [OLD, NEW]
