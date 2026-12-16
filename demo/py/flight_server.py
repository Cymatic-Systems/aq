"""Arrow Flight server for the aq demo.

    python flight_server.py [/data/trips.arrow]

Serves two flights on grpc://0.0.0.0:8815:

    trips   the whole table
    live    January 2024 replayed in accelerated time: only the trips picked up "so far".
            The clock starts on the first `live` request (or the `rewind` action) and runs
            LIVE_SPEED simulated seconds per real second (default 2880: a day every 30 s).

Every request is logged, so the audience can watch the server side.
"""

import datetime as dt
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import pyarrow.flight as fl

PORT = int(os.environ.get("FLIGHT_PORT", "8815"))
SPEED = float(os.environ.get("LIVE_SPEED", "2880"))
JAN = dt.datetime(2024, 1, 1)
FEB = dt.datetime(2024, 2, 1)


def to_us(t):
    """A naive datetime as microseconds since the epoch, like the pickup_at column."""
    return (t - dt.datetime(1970, 1, 1)) // dt.timedelta(microseconds=1)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


class TripServer(fl.FlightServerBase):
    def __init__(self, path):
        super().__init__(f"grpc://0.0.0.0:{PORT}")
        t = time.time()
        self.trips = feather.read_table(path)
        # Sort by pickup time, then keep only January (the raw data has stray 2002/2009 rows).
        order = pc.sort_indices(self.trips["pickup_at"])
        us = self.trips["pickup_at"].take(order).cast(pa.int64()).to_numpy()
        lo, hi = np.searchsorted(us, [to_us(JAN), to_us(FEB)])
        self.jan = self.trips.take(order[lo:hi]).combine_chunks()
        self.jan_us = us[lo:hi]
        self.started = None
        log(f"loaded {self.trips.num_rows:,} trips from {path} in {time.time() - t:.1f}s")
        log(f"serving grpc://0.0.0.0:{PORT}: flights 'trips' and 'live' "
            f"(1 simulated day every {86400 / SPEED:g}s)")

    # --- the live replay -------------------------------------------------------------
    def now(self):
        """The simulated clock, starting at 2024-01-01 00:00 on the first live request."""
        if self.started is None:
            self.started = time.monotonic()
        sim = JAN + dt.timedelta(seconds=(time.monotonic() - self.started) * SPEED)
        return min(sim, FEB)

    def live(self):
        sim = self.now()
        n = int(np.searchsorted(self.jan_us, to_us(sim), side="right"))
        return self.jan.slice(0, n), sim

    # --- Flight RPCs ---------------------------------------------------------------
    def _info(self, name):
        if name == "trips":
            table = self.trips
        elif self.started is None:  # listing must not start the live clock
            table = self.jan.slice(0, 0)
        else:
            table = self.live()[0]
        return fl.FlightInfo(
            table.schema,
            fl.FlightDescriptor.for_path(name),
            [fl.FlightEndpoint(name, [])],
            table.num_rows,
            table.nbytes,
        )

    def list_flights(self, context, criteria):
        log(f"list_flights from {context.peer()}")
        for name in ("trips", "live"):
            yield self._info(name)

    def get_flight_info(self, context, descriptor):
        return self._info(descriptor.path[0].decode())

    def do_get(self, context, ticket):
        name = ticket.ticket.decode()
        if name == "trips":
            table, note = self.trips, ""
        elif name == "live":
            table, sim = self.live()
            note = f"  (clock {sim:%a %d %b %H:%M})"
        else:
            raise fl.FlightServerError(f"unknown ticket {name!r}: try 'trips' or 'live'")
        batches = table.to_batches(max_chunksize=64 * 1024)
        log(f"do_get {name:<5} -> {table.num_rows:>9,} rows in {len(batches):>3} batches "
            f"to {context.peer()}{note}")
        return fl.RecordBatchStream(pa.Table.from_batches(batches, table.schema))

    def list_actions(self, context):
        return [("rewind", "restart the live replay at 2024-01-01 00:00")]

    def do_action(self, context, action):
        if action.type != "rewind":
            raise fl.FlightServerError(f"unknown action {action.type!r}")
        self.started = time.monotonic()
        log("rewind: live clock back to Mon 01 Jan 00:00")
        return iter([fl.Result(b"rewound")])


if __name__ == "__main__":
    server = TripServer(sys.argv[1] if len(sys.argv) > 1 else "/data/trips.arrow")
    server.serve()
