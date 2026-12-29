"""Headless orchestration layer for the Andrew chat UI.

:class:`TrayController` owns the moving parts that aren't tied to a
specific window/host: the domain lifecycle, the asyncio event-bus
bridge, the :class:`StreamWorker` lifecycle, and the Qt-side queue pollers.

It does **not** own the :class:`QApplication`, the system-tray icon,
the app-wide stylesheet/font, the panel construction, the panel's
show/hide policy, or process exit. Those belong to whatever shell
embeds the controller. The standalone tray (:class:`AndrewTrayApp`)
is one such shell; an external project (e.g. a desktop widget host)
that wants to embed :class:`ChatPanel` as a child widget is another.

Wire-up::

    controller = TrayController(panel=panel, config=config, parent=some_qobject)
    controller.start()           # event bus, poll timer
    ...
    controller.shutdown()        # event bus, poll timer, worker

The shell is responsible for showing the panel, surfacing event
notifications visually (toast / raise its host widget), and quitting
the process. The optional ``on_event_notification`` callback is the
hook for the second of those: it fires every time a background event
is observed, with the :class:`Event` instance as its only argument.
The default is a no-op so embedders that don't care can ignore it.
"""
from __future__ import annotations

import asyncio
import logging
import queue
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional, TYPE_CHECKING

from PyQt6.QtCore import QObject, QTimer

from src.core.andrew import AndrewCore, CommandResult
from src.core.event import Event
from src.core.llm import ToolEvent, RouteEvent, format_tool_status
from src.core.registry import registry
from src.core.server import server
from src.tray.worker import StreamWorker, get_event_loop

if TYPE_CHECKING:
    from src.shared.config import Config
    from src.tray.panel import ChatPanel

log = logging.getLogger("src.tray.controller")


@dataclass(eq=False)
class _Turn:
    """Something shown in the panel as one exchange: a user message or an event."""

    text: str
    sid: Optional[str] = None                 # HTTP bridge session to mirror into
    result: Optional[CommandResult] = None    # set when the command already ran
    # Event turns only: what the event produced so far, None marking its end.
    is_event: bool = False
    items: deque = field(default_factory=deque)


class TrayController:
    """Orchestrate domain, event bus, and StreamWorker for a panel.

    See module docstring for the ownership boundary. All Qt objects
    are created with the injected ``parent`` (or the panel as a
    fallback) so they're cleaned up by Qt when the parent is
    destroyed - the controller does not own a top-level Qt object
    of its own.

    **Queue.** The panel shows one turn at a time. Messages submitted while
    another turn is running (typed, or injected over HTTP) wait in
    ``_turns`` and run in order; so do event responses, whose output is
    buffered until the panel is free. Stopping ends only the current turn.
    All queue state is touched on the Qt main thread only.
    """

    def __init__(
        self,
        *,
        panel: "ChatPanel",
        config: "Config",
        parent: Optional[QObject] = None,
        on_event_notification: Optional[Callable[[Event], None]] = None,
    ) -> None:
        self._panel = panel
        self._config = config
        # QTimer needs a QObject parent for proper cleanup. The panel
        # itself is always a safe default (it's a QWidget = QObject)
        # if the embedder didn't pass one. Embedders typically pass
        # their QApplication so timers get torn down with the app.
        self._parent: QObject = parent if parent is not None else panel
        self._on_event_notification = on_event_notification or (lambda _e: None)

        self._loop = get_event_loop()
        self._domain_name = config.domain
        self.domain = self._create_domain(self._domain_name)

        self._worker: Optional[StreamWorker] = None
        self._old_worker: Optional[StreamWorker] = None
        self._active: Optional[_Turn] = None
        self._turns: deque[_Turn] = deque()
        self._event_turns: dict[str, _Turn] = {}  # events still producing output
        self._closed = False

        # (instance id, item) pairs from the asyncio event bus to the Qt main
        # thread. An item is an (event, dispatches) tuple when the event
        # fires, then its tokens, then None.
        self._event_queue: queue.SimpleQueue = queue.SimpleQueue()

        # Shared event bus / log / dispatch / command logic. It runs on the
        # background asyncio loop; calls from Qt go through _on_loop.
        self._core = AndrewCore()
        self._core._on_event_notify = self._queue_event
        self._core._on_event_token = lambda iid, tok: self._event_queue.put((iid, tok))
        self._core._on_event_done = lambda iid: self._event_queue.put((iid, None))

        self._event_poll_timer = QTimer(self._parent)
        self._event_poll_timer.setInterval(100)
        self._event_poll_timer.timeout.connect(self._poll_event_queues)

    # -- public state ---------------------------------------------------------

    @property
    def domain_name(self) -> str:
        return self._domain_name

    @property
    def is_streaming(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    # -- lifecycle ------------------------------------------------------------

    def start(self) -> None:
        """Wire panel signals, start the poll timer, and activate the domain."""
        self._panel.submitted.connect(self.submit)
        self._panel.stop_requested.connect(self.stop)
        self._panel.clear_requested.connect(self.clear)
        self._panel.queue_clear_requested.connect(self.clear_queue)
        self._panel.domain_switch.connect(self.switch_domain)
        self._panel.set_domain_name(self._domain_name)

        self._event_poll_timer.start()
        self._activate_domain()
        self._notices = asyncio.run_coroutine_threadsafe(self._core.pump_notices(), self._loop)

    def shutdown(self) -> None:
        """Stop everything the controller owns. Idempotent."""
        try:
            self._event_poll_timer.stop()
        except Exception:
            pass
        self._closed = True
        self.clear_queue()
        self._cancel_worker()
        notices = getattr(self, "_notices", None)
        if notices is not None:
            notices.cancel()
        try:
            self._on_loop(self._core.shutdown)
        except Exception:
            pass

    # -- public actions (panel signal slots) ----------------------------------

    def submit(self, message: str, sid: Optional[str] = None) -> None:
        """Run *message* now, or queue it if another turn is running.

        With *sid*, the response is mirrored into that HTTP bridge session.
        """
        turn = _Turn(message, sid)
        cmd = message.strip()
        if self._active is not None:
            # These two act on what is running now, so they can't wait for it.
            if cmd == "/stop" or cmd.startswith("/stop "):
                turn.result = self._execute(cmd, sid)
            elif cmd == "/clear":
                self._panel._on_clear()
        self._turns.append(turn)
        self._run_next()

    def stop(self) -> None:
        """Cancel the generation in progress. Queued messages still run."""
        turn = self._active
        if self._worker is None or turn is None:
            return
        self._cancel_worker()
        if turn.sid is not None:
            server.finish(turn.sid, error="Stopped")
        self._active = None
        self._panel.on_stream_done()
        # Deferred: the panel or a domain switch may still be mid-update.
        QTimer.singleShot(0, self._run_next)

    def clear(self) -> None:
        self.clear_queue()
        self.stop()

    def clear_queue(self) -> None:
        """Discard the messages waiting for their turn. Event output is kept."""
        dropped = [turn for turn in self._turns if not turn.is_event]
        self._turns = deque(turn for turn in self._turns if turn.is_event)
        for turn in dropped:
            # A command that already ran has finished its session itself.
            if turn.sid is not None and turn.result is None:
                server.finish(turn.sid, error="Removed from the queue")
        self._show_queue()

    # -- turns ----------------------------------------------------------------

    def _show_queue(self) -> None:
        self._panel.set_queue([turn.text for turn in self._turns if not turn.is_event])

    def _run_next(self) -> None:
        """Start queued turns until one keeps running."""
        while self._active is None and self._turns and not self._closed:
            turn = self._active = self._turns.popleft()
            if turn.is_event:
                self._panel.start_event_response(turn.text)
                self._show_event_items(turn)
                continue
            self._panel.show_user_message(turn.text)
            if turn.result is None and not turn.text.strip().startswith("/"):
                self._start_worker(turn.text, turn.sid)
                continue
            cmd = turn.text.strip()
            result = turn.result or self._execute(cmd, turn.sid)
            if result.stream is not None:
                self._start_worker(result.stream, turn.sid)
                continue
            if cmd == "/clear":
                self._panel._on_clear()
            if result.error:
                self._panel.on_error(result.text)
            else:
                self._panel.append_token(result.text)
                self._panel.on_stream_done()
            self._active = None
        self._show_queue()

    def _execute(self, cmd: str, sid: Optional[str]) -> CommandResult:
        """Run a slash command, reporting a plain-text result to bridge session *sid*."""
        try:
            result = self._on_loop(lambda: self._core.run_command(cmd, bridge_sid=sid))
        except Exception as exc:
            log.exception("command failed: %s", cmd)
            result = CommandResult(f"Command failed: {exc}", error=True)
        if sid is not None and result.stream is None:
            server.put_token(sid, result.text)
            if not result.holds_session:
                server.finish(sid)
        return result

    def _start_worker(self, source, sid: Optional[str]) -> None:
        """Stream a user turn (``str``) or a workflow (async generator)."""
        worker = StreamWorker(source, self.domain)
        worker.token_received.connect(self._panel.append_token)
        worker.tool_status.connect(self._panel.on_tool_status)
        if sid is not None:
            worker.token_received.connect(lambda t: server.put_token(sid, t))
        worker.finished.connect(lambda: self._on_worker_end(worker, sid))
        worker.error.connect(lambda e: self._on_worker_end(worker, sid, e))
        self._worker = worker
        worker.start()

    def _on_worker_end(self, worker: StreamWorker, sid: Optional[str], error: Optional[str] = None) -> None:
        if worker is not self._worker:
            return
        self._retire_worker()
        if error is None:
            self._panel.on_stream_done()
        else:
            self._panel.on_error(error)
        if sid is not None:
            server.finish(sid, error=error)
        self._active = None
        self._run_next()

    def _cancel_worker(self) -> None:
        worker = self._worker
        if worker is None:
            return
        worker.cancel()
        worker.token_received.disconnect()
        worker.tool_status.disconnect()
        worker.finished.disconnect()
        worker.error.disconnect()
        self._retire_worker()

    def _retire_worker(self) -> None:
        # Keep a reference: destroying a QThread from its own signal, or
        # before its thread has returned, crashes the process.
        self._worker.wait(5000)
        self._old_worker, self._worker = self._worker, None

    def switch_domain(self) -> None:
        domains = registry.domains()
        if len(domains) <= 1:
            return
        try:
            idx = domains.index(self._domain_name)
            next_name = domains[(idx + 1) % len(domains)]
        except ValueError:
            next_name = domains[0]
        self.stop()
        try:
            domain = self._create_domain(next_name)
        except ValueError as exc:
            # Keep the current domain alive rather than leaving the
            # controller half-switched. Logged, not surfaced: the
            # ``on_event_notification`` hook is for events only.
            log.warning("domain switch failed: %s", exc)
            return
        self.domain = domain
        self._domain_name = next_name
        self._panel.set_domain_name(next_name)
        self._activate_domain()

    def _activate_domain(self) -> None:
        """Hand ``self.domain`` to the core (running events keep running) and arm automations."""
        try:
            armed, errors = self._on_loop(lambda: self._core.set_domain(self.domain))
        except Exception:
            log.exception("failed to activate domain %s", self._domain_name)
            return
        if armed:
            log.info("automations armed: %s", ", ".join(armed))
        for error in errors:
            log.warning("automation skipped: %s", error)

    def _on_loop(self, fn):
        """Run *fn* on the background asyncio loop and return its result.

        The core and its event bus (``asyncio.create_task``,
        ``Task.cancel``) are only safe on the loop's own thread.
        """
        try:
            if asyncio.get_running_loop() is self._loop:
                return fn()
        except RuntimeError:
            pass

        async def _call():
            return fn()

        return asyncio.run_coroutine_threadsafe(_call(), self._loop).result(timeout=10)

    # -- Qt main thread: poll queues every 100 ms ----------------------------

    def _queue_event(self, event: Event) -> None:
        """Bus hook, called on the asyncio loop when a visible event fires."""
        dispatches = bool(event.message or event.system_message or event.command)
        self._event_queue.put((getattr(event, "_instance_id", event.name), (event, dispatches)))

    def _poll_event_queues(self) -> None:
        while not self._event_queue.empty():
            iid, item = self._event_queue.get_nowait()
            if isinstance(item, tuple):
                event, dispatches = item
                # Hand off the surface-level reaction (toast, raise host
                # widget, ring a bell, ...) to the embedder. The default
                # is a no-op for headless / pure-embed scenarios.
                try:
                    self._on_event_notification(event)
                except Exception:
                    log.exception("on_event_notification callback raised")
                if dispatches:
                    turn = _Turn(event.name, is_event=True)
                    self._event_turns[iid] = turn
                    self._turns.append(turn)
                continue
            turn = self._event_turns.get(iid)
            if turn is None:
                continue
            turn.items.append(item)
            if item is None:
                del self._event_turns[iid]
            if turn is self._active:
                self._show_event_items(turn)

        # Bridge inbox: messages injected via the HTTP server.
        while not server.inbox.empty():
            try:
                sid, message = server.inbox.get_nowait()
            except Exception:
                break
            self.submit(message, sid)

        self._run_next()

    def _show_event_items(self, turn: _Turn) -> None:
        """Render the buffered output of the active event *turn*."""
        while turn.items:
            item = turn.items.popleft()
            if item is None:
                self._panel.on_stream_done()
                self._active = None
            elif isinstance(item, (RouteEvent, ToolEvent)):
                status = format_tool_status(item)
                if status is not None:
                    self._panel.on_tool_status(status)
            elif isinstance(item, str):
                self._panel.append_token(item)

    # -- domain ---------------------------------------------------------------

    def _create_domain(self, name: str):
        # Built on the loop so the knowledge base can start its indexer.
        return self._on_loop(lambda: registry.load_domain(name))
