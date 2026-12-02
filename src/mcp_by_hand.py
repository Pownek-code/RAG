"""An MCP server written by hand, without the ``mcp`` library.

Learning code only: it lives on the ``learn/mcp-by-hand`` branch and is
never merged. It rebuilds, one step at a time, what ``MCPServer`` does.

Step 1: the transport. Messages travel over the process's standard
streams, one per line. This step only moves lines in and out; it does
not understand them yet, so it echoes each line back.

Run it by hand and type lines into it:

    uv run python -m src.mcp_by_hand
"""

import sys
from collections.abc import Iterator
from typing import TextIO


class StdioTransport:
    """Moves lines between this process and the process that started it.

    The parent writes requests into our stdin and reads our replies from
    stdout, so stdout must carry protocol lines and nothing else. Every
    human-readable trace goes to the log stream (stderr).
    """

    def __init__(self, reader: TextIO, writer: TextIO, log: TextIO) -> None:
        """Store the three streams.

        They are passed in rather than read from ``sys``, so a test can
        give in-memory streams (``io.StringIO``) instead of real pipes.

        Args:
            reader: Where incoming lines arrive (stdin).
            writer: Where outgoing lines are sent (stdout).
            log: Where traces are written (stderr).
        """
        self._reader = reader
        self._writer = writer
        self._log = log

    def incoming_lines(self) -> Iterator[str]:
        """Yield each non-empty incoming line, without its newline.

        The loop ends when the reader reaches end of file: the parent
        closed its end of the pipe, so no line will ever come again.
        """
        for line in self._reader:
            line = line.rstrip("\r\n")

            if not line.strip():
                continue

            self._trace("<-", line)
            yield line

    def send_line(self, line: str) -> None:
        """Send one line to the parent.

        A newline inside the line would split it into two messages, so it
        is refused. The stream is flushed at once: a pipe is buffered, and
        a reply stuck in the buffer would leave the parent waiting.

        Args:
            line: The text to send, without a trailing newline.

        Raises:
            ValueError: If the line contains a newline.
        """
        if "\n" in line or "\r" in line:
            raise ValueError("A message must fit on a single line.")

        self._writer.write(line + "\n")
        self._writer.flush()
        self._trace("->", line)

    def _trace(self, direction: str, line: str) -> None:
        """Write one traced line to the log stream."""
        self._log.write(f"{direction} {line}\n")
        self._log.flush()


def main() -> None:
    """Echo every incoming line until the parent closes stdin."""
    transport = StdioTransport(
        reader=sys.stdin,
        writer=sys.stdout,
        log=sys.stderr,
    )

    for line in transport.incoming_lines():
        transport.send_line(line)


if __name__ == "__main__":
    main()
