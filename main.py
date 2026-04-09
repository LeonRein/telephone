"""Main module for the Telephone application.

This module initializes and runs the Telephone app, which uses speech-to-text (STT),
text-to-speech (TTS), and an assistant for interactive conversations.
"""

from queue import Queue
from pathlib import Path
from threading import Thread
from typing import Literal

from rich import print  # noqa: A004

from assistant import OllamaAssistant as Assistant
from console_input import ConsoleInput
from stt import STT
from tts import TTS

EventType = Literal["assistant_finished", "tts_finished", "voice_input", "voice_listener_done", "console_input"]
Event = tuple[EventType, int, str]


def read_system_prompt() -> str:
    """Read the system prompt from a file."""
    with Path("system_prompt.txt").open() as file:
        return file.read().strip()


class Telephone:
    """Main class for the Telephone application."""

    def __init__(self) -> None:
        """Initialize the Telephone application."""
        self.assistant = Assistant(read_system_prompt())
        self.tts = TTS()
        self.stt = STT()
        self.console_input = ConsoleInput()
        self._events: Queue[Event] = Queue()
        self._waiting_for_user_input = False
        self._input_turn = 0
        self._voice_listener_turn: int | None = None

        self.assistant.on_partial_response(lambda text: print(text, end="", flush=True))
        self.assistant.on_sentence_response(lambda text: self.tts.speak(text))
        self.assistant.on_finish(lambda: self._events.put(("assistant_finished", 0, "")))
        self.tts.on_finish(lambda: self._events.put(("tts_finished", 0, "")))
        self.console_input.on_input(lambda text: self._events.put(("console_input", 0, text)))

        self.console_input.start()

    def _start_voice_listener(self, turn: int) -> None:
        """Start one STT pass for the given turn in a background thread."""
        self._voice_listener_turn = turn

        def listen_once() -> None:
            self.stt.on_recognize(lambda text: self._events.put(("voice_input", turn, text)))
            self.stt.run_once()
            self._events.put(("voice_listener_done", turn, ""))

        Thread(target=listen_once, daemon=True).start()

    def _request_user_input(self) -> None:
        """Enter user-input mode and start voice capture for the current turn."""
        self._waiting_for_user_input = True
        self._input_turn += 1
        print("\n[green]You: [/green]", end="", flush=True)

        if self._voice_listener_turn is None:
            self._start_voice_listener(self._input_turn)

    def _on_user_input(self, text: str, *, echo: bool = True) -> None:
        """Handle an accepted user input from any source."""
        self._waiting_for_user_input = False
        self.tts.abort()
        self.assistant.abort()
        if echo:
            print(f"[green]{text}[/green]")
        self.assistant.chat(text)

    def _handle_event(self, event: Event) -> None:
        """Route a single event produced by callbacks or input threads."""
        event_type, turn, text = event

        if event_type in {"assistant_finished", "tts_finished"}:
            if not self._waiting_for_user_input and self.assistant.is_finished() and self.tts.is_finished():
                self._request_user_input()
            return

        if event_type == "voice_listener_done":
            if self._voice_listener_turn == turn:
                self._voice_listener_turn = None
            if self._waiting_for_user_input and self._voice_listener_turn is None:
                self._start_voice_listener(self._input_turn)
            return

        if event_type == "voice_input":
            if not self._waiting_for_user_input or turn != self._input_turn:
                return
            if text.strip():
                self._on_user_input(text.strip())
            return

        if event_type == "console_input":
            if self._waiting_for_user_input and text.strip():
                self._on_user_input(text.strip(), echo=False)

    def run(self) -> None:
        """Start the Telephone application."""
        self.tts.start()
        self.assistant.start()

        self.assistant.chat(None)

        while True:
            event = self._events.get()
            self._handle_event(event)


if __name__ == "__main__":
    telephone = Telephone()
    telephone.run()
