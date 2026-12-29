"""Input typed while a response is streaming, queued to run afterwards."""
import codecs
import re
import shutil
import sys
from collections import deque

# Arrow and function keys arrive as one of these; a lone ESC means "stop".
_KEY_SEQUENCE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|O.)")


class TypeAhead:
    """Collects lines typed during a response and shows them on the bottom row.

    The row is only taken from the output once the user starts typing: the
    scrolling region then ends one line higher, so streamed text and the
    typed text never mix. All methods run on the asyncio loop's thread, so
    each write is atomic with respect to the streamed tokens.
    """

    def __init__(self) -> None:
        self.queue: deque[str] = deque()
        self.text = ""  # the line being typed
        self._row = 0   # reserved row, 0 when none
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")

    def feed(self, data: bytes) -> bool:
        """Handle raw terminal input. Returns True when ESC was pressed."""
        text = self._decoder.decode(data)
        if text == "\x1b":
            return True
        for ch in _KEY_SEQUENCE.sub("", text):
            if ch in "\r\n":
                if self.text.strip():
                    self.queue.append(self.text)
                self.text = ""
            elif ch in "\x7f\x08":
                if self.text:
                    self.text = self.text[:-1]
                elif self.queue:  # take the last queued message back to edit it
                    self.text = self.queue.pop()
            elif ch >= " ":
                self.text += ch
        self.draw()
        return False

    def take_text(self) -> str:
        """Return the unfinished line and forget it."""
        text, self.text = self.text, ""
        return text

    def draw(self) -> None:
        """Show the queue and the typed text, if there is anything to show."""
        if not self._row and not self.text and not self.queue:
            return
        columns, rows = shutil.get_terminal_size((80, 24))
        out = ""
        if self._row != rows:
            # Make sure the cursor is above the last row, then exclude that
            # row from scrolling. Setting the region moves the cursor.
            if not self._row:
                out += "\033D\033[A"
            out += f"\0337\033[1;{rows - 1}r\0338"
            self._row = rows
        prefix = f"({len(self.queue)} queued) > " if self.queue else "> "
        room = max(columns - len(prefix) - 1, 1)
        out += f"\0337\033[{rows};1H\033[0m\033[K\033[90m{prefix}\033[0m{self.text[-room:]}\0338"
        sys.stdout.write(out)
        sys.stdout.flush()

    def release(self) -> None:
        """Give the reserved row back to the output."""
        if self._row:
            sys.stdout.write(f"\0337\033[{self._row};1H\033[K\033[r\0338")
            sys.stdout.flush()
            self._row = 0
