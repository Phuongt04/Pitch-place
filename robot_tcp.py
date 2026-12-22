"""Test a ControlStudio TCP client or contact a PING/RUN server."""

import argparse
import logging
import math
import re
import socket
import sys
from time import perf_counter


LOG = logging.getLogger(__name__)


def exchange(host: str, port: int, timeout: float, run: bool) -> None:
    started = perf_counter()
    if run:
        command = b"RUN\n"
        expected = b"DONE"
    else:
        command = b"PING\n"
        expected = b"PONG"

    with socket.create_connection((host, port), timeout=timeout) as connection:
        try:
            LOG.debug("TX %r", command)
            connection.sendall(command)
            with connection.makefile("rb") as replies:
                deadline = perf_counter() + timeout
                line = bytearray()
                while len(line) < 129:
                    remaining = deadline - perf_counter()
                    if remaining <= 0:
                        raise TimeoutError("Controller reply deadline exceeded")
                    connection.settimeout(remaining)
                    byte = replies.read(1)
                    if not byte:
                        raise ValueError("Controller closed before reply delimiter")
                    line += byte
                    if byte == b"\n":
                        break
                LOG.debug("RX %r", bytes(line))
                if not line.endswith(b"\n"):
                    raise ValueError("Missing reply delimiter or oversized reply")
                reply = bytes(line[:-1]).removesuffix(b"\r")
            if reply != expected:
                raise ValueError(f"Unexpected controller reply: {reply!r}")
            LOG.debug("TCP round trip %.2f ms", (perf_counter() - started) * 1000)
        except (OSError, ValueError) as error:
            if run:
                raise RuntimeError(
                    "Motion outcome unknown. Check the controller before sending RUN again."
                ) from error
            raise


def xyzr_packet(fields: bytes) -> tuple[bytes, bytes]:
    """Kiểm bốn trường XYZR rồi tạo gói và phản hồi mong đợi."""
    values = fields.split(b",")
    if (
        len(values) != 4
        or len(fields) >= 96
        or any(not re.fullmatch(rb"-?[0-9]+(?:\.[0-9]+)?", v) for v in values)
    ):
        raise ValueError("Expected four numeric fields X,Y,Z,Roll")
    return fields + b";", b"I got " + fields


def serve_test(listener: socket.socket, timeout: float, sample=b"550.20,-96.30,50.00,0.00") -> None:
    """Send one four-field sample to the print-only client and verify its echo."""
    packet, expected = xyzr_packet(sample)
    connection, peer = listener.accept()
    with connection:
        print(f"Connected: {peer}")
        connection.settimeout(timeout)
        connection.sendall(packet)
        print("TX", sample.decode("ascii") + ";")
        deadline = perf_counter() + timeout
        reply = bytearray()
        while len(reply) < len(expected):
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise TimeoutError("Echo timeout")
            connection.settimeout(remaining)
            chunk = connection.recv(256)
            if not chunk:
                raise ValueError(f"Incomplete echo: {reply!r}")
            reply.extend(chunk)
            if not expected.startswith(reply) and reply.rstrip(b"\r\n") != expected:
                raise ValueError(f"Unexpected echo: {reply!r}")
        print("RX", expected.decode("ascii"))


def serve_ready_test(listener: socket.socket, timeout: float) -> None:
    """Respond to repeated READY requests with display-only test data."""
    sample = b"1,585.16,-246.61,-164.50,-3.10;"
    connection, peer = listener.accept()
    with connection:
        print(f"Connected: {peer} | TEST DATA ONLY", flush=True)
        token = bytearray()
        while True:
            connection.settimeout(timeout if token else None)
            byte = connection.recv(1)
            if not byte:
                if token:
                    raise ValueError(f"Incomplete request: {token!r}")
                return
            if not token and byte.isspace():
                continue
            token.extend(byte)
            if not b"READY".startswith(token):
                raise ValueError(f"Expected READY, received {token!r}")
            if token == b"READY":
                print("RX READY", flush=True)
                connection.settimeout(timeout)
                connection.sendall(sample)
                print("TX", sample.decode("ascii"), flush=True)
                token.clear()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", help="Local PC IP for server tests, remote host otherwise")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=15)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Request one motion cycle")
    mode.add_argument("--serve-test", action="store_true", help="Legacy four-field echo test")
    mode.add_argument(
        "--serve-ready-test", action="store_true", help="Five-field READY test without camera"
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")

    try:
        if args.serve_test or args.serve_ready_test:
            with socket.create_server((args.host, args.port)) as listener:
                print(f"Listening on {args.host}:{args.port}", flush=True)
                if args.serve_ready_test:
                    serve_ready_test(listener, args.timeout)
                else:
                    serve_test(listener, args.timeout)
            return 0
        exchange(args.host, args.port, args.timeout, args.run)
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    print("DONE" if args.run else "PONG")
    return 0


if __name__ == "__main__":
    sys.exit(main())
