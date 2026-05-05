"""Tests for the bundled observability/langfuse plugin."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
PLUGIN_DIR = REPO_ROOT / "plugins" / "observability" / "langfuse"


# ---------------------------------------------------------------------------
# Manifest + layout
# ---------------------------------------------------------------------------

class TestManifest:
    def test_plugin_directory_exists(self):
        assert PLUGIN_DIR.is_dir()
        assert (PLUGIN_DIR / "plugin.yaml").exists()
        assert (PLUGIN_DIR / "__init__.py").exists()

    def test_manifest_fields(self):
        data = yaml.safe_load((PLUGIN_DIR / "plugin.yaml").read_text())
        assert data["name"] == "langfuse"
        assert data["version"]
        # All six hooks the plugin implements.
        assert set(data["hooks"]) == {
            "pre_api_request", "post_api_request",
            "pre_llm_call", "post_llm_call",
            "pre_tool_call", "post_tool_call",
        }
        # Required env vars are the user-facing HERMES_ prefixed keys.
        assert "HERMES_LANGFUSE_PUBLIC_KEY" in data["requires_env"]
        assert "HERMES_LANGFUSE_SECRET_KEY" in data["requires_env"]


# ---------------------------------------------------------------------------
# Plugin discovery: langfuse is opt-in (not loaded unless explicitly enabled).
# This guards against someone accidentally re-introducing a per-hook
# load_config() gate or making the plugin auto-load.
# ---------------------------------------------------------------------------

class TestDiscovery:
    def test_plugin_is_discovered_as_standalone_opt_in(self, tmp_path, monkeypatch):
        """Scanner should find the plugin but NOT load it by default."""
        from hermes_cli import plugins as plugins_mod

        # Isolated HERMES_HOME so we don't read the developer's config.yaml.
        home = tmp_path / ".hermes"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        manager = plugins_mod.PluginManager()
        manager.discover_and_load()

        # observability/langfuse appears in the plugin registry …
        loaded = manager._plugins.get("observability/langfuse")
        assert loaded is not None, "plugin not discovered"
        # … but is not loaded (opt-in default → no config.yaml means nothing enabled)
        assert loaded.enabled is False
        assert "not enabled" in (loaded.error or "").lower()


# ---------------------------------------------------------------------------
# Runtime gate: _get_langfuse() returns None and caches _INIT_FAILED when
# credentials are missing. Guards against regressing toward the rejected
# per-hook load_config() design.
# ---------------------------------------------------------------------------

class TestRuntimeGate:
    def _fresh_plugin(self):
        """Import the plugin module fresh (clears any cached client)."""
        mod_name = "plugins.observability.langfuse"
        sys.modules.pop(mod_name, None)
        return importlib.import_module(mod_name)

    def test_get_langfuse_returns_none_without_credentials(self, monkeypatch):
        for k in (
            "HERMES_LANGFUSE_PUBLIC_KEY", "HERMES_LANGFUSE_SECRET_KEY",
            "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
        ):
            monkeypatch.delenv(k, raising=False)

        langfuse_plugin = self._fresh_plugin()
        assert langfuse_plugin._get_langfuse() is None

    def test_get_langfuse_caches_failure_no_config_load(self, monkeypatch):
        """A miss must be cached — no per-hook config.yaml reads, no env re-reads."""
        for k in (
            "HERMES_LANGFUSE_PUBLIC_KEY", "HERMES_LANGFUSE_SECRET_KEY",
            "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
        ):
            monkeypatch.delenv(k, raising=False)

        langfuse_plugin = self._fresh_plugin()

        # Prime the cache with one call.
        assert langfuse_plugin._get_langfuse() is None

        # Now block os.environ.get — a correctly-cached plugin must not
        # touch env again.
        import os
        called = {"n": 0}
        real_get = os.environ.get

        def tracking_get(key, default=None):
            if key.startswith(("HERMES_LANGFUSE_", "LANGFUSE_")):
                called["n"] += 1
            return real_get(key, default)

        monkeypatch.setattr(os.environ, "get", tracking_get)

        for _ in range(20):
            assert langfuse_plugin._get_langfuse() is None

        assert called["n"] == 0, (
            f"_get_langfuse() re-read env {called['n']} times after cache miss — "
            "it should short-circuit via _INIT_FAILED"
        )

    def test_get_langfuse_does_not_import_hermes_config(self, monkeypatch):
        """The plugin must not re-read config.yaml per hook."""
        for k in (
            "HERMES_LANGFUSE_PUBLIC_KEY", "HERMES_LANGFUSE_SECRET_KEY",
            "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
        ):
            monkeypatch.delenv(k, raising=False)

        # Drop any cached import of hermes_cli.config.
        sys.modules.pop("hermes_cli.config", None)

        langfuse_plugin = self._fresh_plugin()
        for _ in range(20):
            langfuse_plugin._get_langfuse()

        assert "hermes_cli.config" not in sys.modules, (
            "langfuse plugin imported hermes_cli.config — regression toward "
            "the rejected per-hook load_config() design"
        )

    def test_get_langfuse_sets_explicit_service_name(self, monkeypatch):
        monkeypatch.setenv("HERMES_LANGFUSE_PUBLIC_KEY", "pk-test")
        monkeypatch.setenv("HERMES_LANGFUSE_SECRET_KEY", "sk-test")
        monkeypatch.setenv("HERMES_LANGFUSE_BASE_URL", "http://localhost:3000")
        monkeypatch.delenv("OTEL_SERVICE_NAME", raising=False)

        langfuse_plugin = self._fresh_plugin()

        captured = {}

        class FakeLangfuse:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        monkeypatch.setattr(langfuse_plugin, "Langfuse", FakeLangfuse)

        client = langfuse_plugin._get_langfuse()

        assert isinstance(client, FakeLangfuse)
        tracer_provider = captured.get("tracer_provider")
        assert tracer_provider is not None
        assert tracer_provider.resource.attributes["service.name"] == "hermes"


# ---------------------------------------------------------------------------
# Hooks are inert when the client is unavailable.
# ---------------------------------------------------------------------------

class TestHooksInert:
    def test_hooks_noop_without_client(self, monkeypatch):
        """All 6 hooks must return without raising when _get_langfuse() is None."""
        for k in (
            "HERMES_LANGFUSE_PUBLIC_KEY", "HERMES_LANGFUSE_SECRET_KEY",
            "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
        ):
            monkeypatch.delenv(k, raising=False)

        sys.modules.pop("plugins.observability.langfuse", None)
        import importlib
        mod = importlib.import_module("plugins.observability.langfuse")

        # Each hook should just return; no exceptions.
        mod.on_pre_llm_call(task_id="t", session_id="s", messages=[{"role": "user", "content": "hi"}])
        mod.on_pre_llm_request(task_id="t", session_id="s", api_call_count=1, messages=[])
        mod.on_post_llm_call(task_id="t", session_id="s", api_call_count=1)
        mod.on_pre_tool_call(tool_name="read_file", args={}, task_id="t", session_id="s")
        mod.on_post_tool_call(tool_name="read_file", args={}, result="ok", task_id="t", session_id="s")


class TestTraceLifecycle:
    def _fresh_plugin(self):
        mod_name = "plugins.observability.langfuse"
        sys.modules.pop(mod_name, None)
        return importlib.import_module(mod_name)

    def test_same_gateway_session_creates_unique_trace_ids_per_turn(self):
        mod = self._fresh_plugin()
        mod._TRACE_STATE.clear()
        mod.propagate_attributes = None

        started_trace_ids = []

        class FakeObservation:
            def __init__(self, trace_context=None, **kwargs):
                self.trace_context = trace_context or {}
                started_trace_ids.append(self.trace_context.get("trace_id"))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def start_observation(self, **kwargs):
                return FakeChildObservation(**kwargs)

            def set_trace_io(self, **kwargs):
                return None

            def update(self, **kwargs):
                return None

            def end(self):
                return None

        class FakeChildObservation:
            def __init__(self, **kwargs):
                return None

            def update(self, **kwargs):
                return None

            def end(self):
                return None

        class FakeLangfuse:
            def __init__(self):
                self.calls = 0

            def create_trace_id(self):
                self.calls += 1
                return f"trace-{self.calls}"

            def start_as_current_observation(self, **kwargs):
                return FakeObservation(**kwargs)

            def flush(self):
                return None

        fake_client = FakeLangfuse()
        mod._LANGFUSE_CLIENT = fake_client

        shared_task_id = "agent:main:feishu:dm:chat-1"
        shared_session_id = "agent:main:feishu:dm:chat-1"

        mod.on_pre_llm_request(
            task_id=shared_task_id,
            session_id=shared_session_id,
            api_call_count=1,
            platform="feishu",
            model="test-model",
            provider="test-provider",
            api_mode="chat",
            messages=[{"role": "user", "content": "first"}],
        )
        mod.on_post_llm_call(
            task_id=shared_task_id,
            session_id=shared_session_id,
            api_call_count=1,
            assistant_response="first-reply",
            usage={"input_tokens": 1, "output_tokens": 1},
            assistant_content_chars=11,
        )

        mod.on_pre_llm_request(
            task_id=shared_task_id,
            session_id=shared_session_id,
            api_call_count=1,
            platform="feishu",
            model="test-model",
            provider="test-provider",
            api_mode="chat",
            messages=[{"role": "user", "content": "second"}],
        )
        mod.on_post_llm_call(
            task_id=shared_task_id,
            session_id=shared_session_id,
            api_call_count=1,
            assistant_response="second-reply",
            usage={"input_tokens": 1, "output_tokens": 1},
            assistant_content_chars=12,
        )

        assert started_trace_ids == ["trace-1", "trace-2"]

    def test_session_attributes_propagate_after_root_span_is_active(self):
        mod = self._fresh_plugin()
        mod._TRACE_STATE.clear()

        lifecycle = []

        class FakeObservation:
            def __enter__(self):
                lifecycle.append("root-enter")
                return self

            def __exit__(self, exc_type, exc, tb):
                lifecycle.append("root-exit")
                return False

            def start_observation(self, **kwargs):
                return FakeChildObservation(**kwargs)

            def set_trace_io(self, **kwargs):
                return None

            def update(self, **kwargs):
                return None

            def end(self):
                lifecycle.append("root-end")
                return None

        class FakeChildObservation:
            def __init__(self, **kwargs):
                return None

            def update(self, **kwargs):
                return None

            def end(self):
                return None

        class FakeAttrsContext:
            def __enter__(self):
                lifecycle.append("attrs-enter")
                return self

            def __exit__(self, exc_type, exc, tb):
                lifecycle.append("attrs-exit")
                return False

        class FakeLangfuse:
            def create_trace_id(self):
                return "trace-1"

            def start_as_current_observation(self, **kwargs):
                lifecycle.append("root-created")
                return FakeObservation()

            def flush(self):
                lifecycle.append("flush")
                return None

        def fake_propagate_attributes(**kwargs):
            lifecycle.append(f"attrs-created:{kwargs.get('session_id')}")
            return FakeAttrsContext()

        mod._LANGFUSE_CLIENT = FakeLangfuse()
        mod.propagate_attributes = fake_propagate_attributes

        mod.on_pre_llm_request(
            task_id="agent:main:feishu:dm:chat-1",
            session_id="agent:main:feishu:dm:chat-1",
            api_call_count=1,
            platform="feishu",
            model="test-model",
            provider="test-provider",
            api_mode="chat",
            messages=[{"role": "user", "content": "hello"}],
        )
        mod.on_post_llm_call(
            task_id="agent:main:feishu:dm:chat-1",
            session_id="agent:main:feishu:dm:chat-1",
            api_call_count=1,
            assistant_response="world",
            usage={"input_tokens": 1, "output_tokens": 1},
            assistant_content_chars=5,
        )

        assert lifecycle[:4] == [
            "root-created",
            "root-enter",
            "attrs-created:agent:main:feishu:dm:chat-1",
            "attrs-enter",
        ]
        assert "attrs-exit" in lifecycle
        assert "root-exit" in lifecycle

    def test_post_api_request_prefers_full_assistant_content(self):
        mod = self._fresh_plugin()
        mod._TRACE_STATE.clear()
        mod.propagate_attributes = None

        captured = {}

        class FakeObservation:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def start_observation(self, **kwargs):
                return FakeChildObservation()

            def set_trace_io(self, **kwargs):
                return None

            def update(self, **kwargs):
                captured.update(kwargs)
                return None

            def end(self):
                return None

        class FakeChildObservation:
            def update(self, **kwargs):
                captured.update(kwargs)
                return None

            def end(self):
                return None

        class FakeLangfuse:
            def create_trace_id(self):
                return "trace-1"

            def start_as_current_observation(self, **kwargs):
                return FakeObservation()

            def flush(self):
                return None

        mod._LANGFUSE_CLIENT = FakeLangfuse()

        mod.on_pre_llm_request(
            task_id="t1",
            session_id="s1",
            api_call_count=1,
            platform="feishu",
            model="test-model",
            provider="test-provider",
            api_mode="chat",
            messages=[{"role": "user", "content": "hello"}],
        )
        mod.on_post_llm_call(
            task_id="t1",
            session_id="s1",
            api_call_count=1,
            assistant_content="real content from assistant",
            assistant_content_chars=27,
            assistant_tool_call_count=0,
            usage={"input_tokens": 1, "output_tokens": 1},
        )

        assert captured["output"]["content"] == "real content from assistant"
