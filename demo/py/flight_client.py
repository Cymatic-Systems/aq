"""Minimal Arrow Flight client for the aq demo.

    flight_client.py ls            list the server's flights
    flight_client.py get TICKET    stream a flight to stdout as an Arrow IPC stream
    flight_client.py rewind        restart the server's live replay

Set FLIGHT_URL to point elsewhere (default grpc://localhost:8815).
The stream on stdout is LZ4-compressed, which aq reads directly; that is ~4x fewer bytes
through the pipe. Set FLIGHT_COMPRESSION=zstd, or =none for a plain stream.
"""

import os
import sys

import pyarrow as pa
import pyarrow.flight as fl

USAGE = "usage: flight ls | flight get TICKET | flight rewind"


def main(args):
    client = fl.connect(os.environ.get("FLIGHT_URL", "grpc://localhost:8815"))
    cmd = args[0] if args else ""
    if cmd == "ls":
        for f in client.list_flights():
            name = b"/".join(f.descriptor.path).decode()
            print(f"{name:<6} {f.total_records:>10,} rows  {f.total_bytes / 2**20:7.1f} MiB  "
                  f"{len(f.schema)} columns")
    elif cmd == "get" and len(args) == 2:
        reader = client.do_get(fl.Ticket(args[1]))
        codec = os.environ.get("FLIGHT_COMPRESSION", "lz4")
        opts = pa.ipc.IpcWriteOptions(compression=None if codec == "none" else codec)
        # The IPC writer makes many small writes; a big buffer keeps pipes fast.
        with open(sys.stdout.fileno(), "wb", buffering=1 << 20, closefd=False) as stdout:
            with pa.ipc.new_stream(stdout, reader.schema, options=opts) as out:
                for chunk in reader:
                    out.write_batch(chunk.data)
    elif cmd == "rewind":
        for r in client.do_action(fl.Action("rewind", b"")):
            print(r.body.to_pybytes().decode())
    else:
        sys.exit(USAGE)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except BrokenPipeError:
        sys.stderr.close()
    except fl.FlightUnavailableError:
        sys.exit("flight: server not reachable - is the aq-flight container running?")
