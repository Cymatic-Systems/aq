"""Turn the raw NYC TLC download into the Arrow files the demo queries.

    py prepare.py

Reads  /data/yellow_tripdata_2024-01.parquet and /data/taxi_zone_lookup.csv.
Writes the same table with three different writers and encodings:

    trips.arrow         pyarrow, Feather v2 / IPC file, default settings (LZ4-compressed)
    trips.arrows        pyarrow, IPC stream, uncompressed
    trips-polars.arrow  Polars (its own Rust writer), IPC file, ZSTD-compressed
    zones.arrow         the 265-row taxi zone lookup table

Rows keep their original order: the zone names are added by ID lookup, not a join.
"""

import os
import time

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv
import pyarrow.feather as feather
import pyarrow.parquet as pq

D = "/data"
t0 = time.time()

raw = pq.read_table(f"{D}/yellow_tripdata_2024-01.parquet")
zones = pcsv.read_csv(f"{D}/taxi_zone_lookup.csv")
print(f"read {raw.num_rows:,} trips, {zones.num_rows} zones")


def lookup(ids, keys, values):
    """values[keys == id] for every id, as a dictionary-encoded column."""
    size = pc.max(keys).as_py() + 1
    dense = [None] * size
    for k, v in zip(keys.to_pylist(), values.to_pylist()):
        dense[k] = v
    out = pa.array(dense, pa.string()).take(pc.cast(ids, pa.int32()))
    return pc.dictionary_encode(out)


zid, borough, zone = zones["LocationID"], zones["Borough"], zones["Zone"]
payment_ids = pa.array([0, 1, 2, 3, 4, 5, 6])
payment_names = pa.array(
    ["Flex fare", "Credit card", "Cash", "No charge", "Dispute", "Unknown", "Voided"]
)

trips = (
    raw.rename_columns(
        {"tpep_pickup_datetime": "pickup_at", "tpep_dropoff_datetime": "dropoff_at"}
    )
    .append_column("pickup_borough", lookup(raw["PULocationID"], zid, borough))
    .append_column("pickup_zone", lookup(raw["PULocationID"], zid, zone))
    .append_column("dropoff_borough", lookup(raw["DOLocationID"], zid, borough))
    .append_column("dropoff_zone", lookup(raw["DOLocationID"], zid, zone))
    .append_column("payment", lookup(raw["payment_type"], payment_ids, payment_names))
    .combine_chunks()
)


def write(name, fn):
    t = time.time()
    fn(f"{D}/{name}")
    size = os.path.getsize(f"{D}/{name}") / 2**20
    print(f"wrote {name:<20} {size:7.1f} MiB  in {time.time() - t:4.1f}s")


# pyarrow defaults: Feather v2 is the IPC file format, compressed with LZ4.
write("trips.arrow", lambda p: feather.write_feather(trips, p))


def write_stream(p):
    with pa.ipc.new_stream(p, trips.schema) as w:
        w.write_table(trips, max_chunksize=64 * 1024)


write("trips.arrows", write_stream)

# Polars converts to its own in-memory format and writes with its own Rust IPC writer.
write(
    "trips-polars.arrow",
    lambda p: pl.from_arrow(trips).write_ipc(p, compression="zstd"),
)
write("zones.arrow", lambda p: feather.write_feather(zones, p, compression="uncompressed"))

print(f"done in {time.time() - t0:.1f}s")
