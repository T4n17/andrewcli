import asyncio
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from src.cli.type_ahead import TypeAhead
from src.core.event import Event
from src.core.server import server
from src.tray import controller as controller_module
from src.tray import panel as panel_module


class _Domain:
    """Generates "reply to <prompt>", each turn waiting until released."""

    def __init__(self, name):
        self.name = name
        self.busy_lock = asyncio.Lock()
        self.release = threading.Event()
        self.prompts = []

    async def _reply(self, prompt):
        async with self.busy_lock:
            self.prompts.append(prompt)
            yield "reply "
            while not self.release.is_set():
                await asyncio.sleep(0.005)
            if prompt == "fail":
                raise RuntimeError("boom")
            yield f"to {prompt}"

    def generate(self, prompt):
        return self._reply(prompt)

    def generate_event(self, message, system_message="", **_):
        return self._reply(message)

    def run_workflow(self, cmd):
        return self._reply(cmd) if cmd == "/wf" else None

    def close(self):
        pass


class _Ping(Event):
    name = "ping"
    description = "pings once"
    message = "event prompt"

    def __init__(self):
        self.fired = False

    async def condition(self):
        if self.fired:
            raise asyncio.CancelledError
        self.fired = True

    async def trigger(self):
        pass


class TrayQueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        registry = mock.Mock()
        registry.automations.return_value = ([], [])
        registry.domains.return_value = ["general", "other"]
        registry.load_domain.side_effect = lambda name: _Domain(name)
        registry.parse_slash_command.side_effect = lambda cmd: _Ping() if cmd == "/ping" else None
        for patch in (
            mock.patch.object(panel_module, "DATA_DIR", Path(tmp.name)),
            mock.patch.object(panel_module, "_CONVO_FILE", Path(tmp.name) / "conversation.md"),
            mock.patch.object(controller_module, "registry", registry),
            mock.patch("src.core.andrew.registry", registry),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.panel = panel_module.ChatPanel(embedded=True)
        config = mock.Mock(domain="general")
        self.controller = controller_module.TrayController(panel=self.panel, config=config)
        self.controller.start()
        self.addCleanup(self.controller.shutdown)
        self.domain = self.controller.domain

    def _until(self, condition, timeout=5):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertLess(time.monotonic(), deadline, self.panel._response_md)
            self.app.processEvents()
            time.sleep(0.002)

    def _type(self, text):
        self.panel._entry.setText(text)
        self.panel._on_submit()

    def _idle(self):
        return self.controller._active is None and not self.controller._turns

    def test_messages_run_in_order_without_cancelling(self):
        for text in ("one", "two", "three"):
            self._type(text)
        self._until(lambda: self.domain.prompts == ["one"])
        self.assertNotIn("two", self.panel._response_md)
        self.assertEqual(self.panel._queue_label.text(), "2 queued · next: two")
        self.assertFalse(self.panel._queue_row.isHidden())
        self.domain.release.set()
        self._until(self._idle)
        self.assertEqual(self.domain.prompts, ["one", "two", "three"])
        md = self.panel._response_md
        positions = [md.index(s) for s in ("reply to one", "**You:** two", "reply to two", "**You:** three", "reply to three")]
        self.assertEqual(positions, sorted(positions))
        self.assertTrue(self.panel._queue_row.isHidden())
        self.assertFalse(self.panel._streaming)

    def test_stop_ends_only_the_current_turn(self):
        self._type("one")
        self._type("two")
        self._until(lambda: self.domain.prompts == ["one"])
        self.panel._on_stop()
        self._until(lambda: self.domain.prompts == ["one", "two"])
        self.assertTrue(self.panel._streaming)
        self.assertTrue(self.panel._spinner_timer.isActive() or "reply" in self.panel._response_md)
        self.domain.release.set()
        self._until(self._idle)
        self.assertNotIn("to one", self.panel._response_md)
        self.assertIn("reply to two", self.panel._response_md)

    def test_clear_and_discard_empty_the_queue(self):
        self._type("one")
        self._type("two")
        self.panel._queue_clear_btn.click()
        self.assertEqual(len(self.controller._turns), 0)
        self._type("three")
        self.panel._on_clear()
        self._until(self._idle)
        self.assertEqual(self.panel._response_md, "")
        self.assertFalse(self.panel._streaming)
        self.assertFalse(self.panel._spinner_timer.isActive())
        self.assertNotIn("three", self.domain.prompts)

    def test_error_does_not_block_the_queue(self):
        self._type("fail")
        self._type("two")
        self.domain.release.set()
        self._until(self._idle)
        self.assertIn("**Error:** boom", self.panel._response_md)
        self.assertIn("reply to two", self.panel._response_md)

    def test_event_output_waits_for_the_current_reply(self):
        self._type("one")
        self._until(lambda: self.domain.prompts == ["one"])
        self.controller._on_loop(lambda: self.controller._core.bus.add(_Ping()))
        self._until(lambda: len(self.controller._turns) == 1)
        self.assertNotIn("Event [ping]", self.panel._response_md)
        self._type("two")
        self.domain.release.set()
        self._until(self._idle)
        md = self.panel._response_md
        positions = [md.index(s) for s in ("reply to one", "Event [ping]", "reply to event prompt", "**You:** two", "reply to two")]
        self.assertEqual(positions, sorted(positions))

    def test_bridge_sessions_finish_when_queued_stopped_or_removed(self):
        first, second, third = (server.new_session(m) for m in ("one", "two", "three"))
        self._until(lambda: self.domain.prompts == ["one"])
        self.controller.stop()
        self.assertEqual(server.poll(first)["error"], "Stopped")
        self._until(lambda: self.domain.prompts == ["one", "two"])
        self.controller.clear_queue()
        self.assertEqual(server.poll(third)["error"], "Removed from the queue")
        self.domain.release.set()
        self._until(self._idle)
        result = server.poll(second)
        self.assertEqual("".join(result["tokens"]), "reply to two")
        self.assertTrue(result["done"])

    def test_stop_command_acts_immediately_and_workflows_queue(self):
        self._type("one")
        self._type("/wf")
        self._until(lambda: self.domain.prompts == ["one"])
        with mock.patch.object(self.controller._core, "run_command",
                               wraps=self.controller._core.run_command) as run:
            self._type("/stop loop")
            run.assert_called_once()
        self.domain.release.set()
        self._until(self._idle)
        self.assertEqual(self.domain.prompts, ["one", "/wf"])
        self.assertIn("**You:** /stop loop", self.panel._response_md)

    def test_long_status_does_not_raise_the_minimum_size(self):
        self.panel._set_expanded()
        self.panel._start_spinner("Thinking...")
        before = self.panel.layout().totalMinimumSize()
        self.panel._start_spinner("Running tool: " + "long/path/" * 40 + "\nsecond line")
        self.app.processEvents()
        self.assertEqual(self.panel.layout().totalMinimumSize(), before)


class TypeAheadTests(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(sys, "stdout")
        patch.start()
        self.addCleanup(patch.stop)
        self.typed = TypeAhead()

    def test_lines_are_queued_and_the_rest_is_kept(self):
        self.assertFalse(self.typed.feed("perché".encode()[:-1]))
        self.assertFalse(self.typed.feed("perché".encode()[-1:] + b"\nsecond\nunfin"))
        self.assertEqual(list(self.typed.queue), ["perché", "second"])
        self.assertEqual(self.typed.take_text(), "unfin")
        self.assertEqual(self.typed.text, "")

    def test_backspace_edits_then_recalls(self):
        self.typed.feed(b"one\nab\x7f\x7f")
        self.assertEqual(self.typed.text, "")
        self.typed.feed(b"\x7f")
        self.assertEqual((self.typed.text, len(self.typed.queue)), ("one", 0))

    def test_only_a_lone_escape_stops(self):
        self.assertFalse(self.typed.feed(b"\x1b[A"))
        self.assertEqual(self.typed.text, "")
        self.assertTrue(self.typed.feed(b"\x1b"))


if __name__ == "__main__":
    unittest.main()
