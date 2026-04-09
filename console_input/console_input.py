"""Console input module for reading typed user messages in a background thread."""

from collections.abc import Callable
from threading import Thread


class ConsoleInput(Thread):
    """Console input class for reading typed user input."""

    def __init__(self) -> None:
        """Initialize the console input reader."""
        self._on_input: Callable[[str], None] | None = None
        super().__init__(daemon=True)

    def run(self) -> None:
        """Continuously read console input and emit it via callback."""
        while True:
            try:
                text = input()
            except EOFError:
                break

            if self._on_input:
                self._on_input(text)

    def on_input(self, callback: Callable[[str], None]) -> None:
        """Set the callback called when input text was entered."""
        self._on_input = callback
