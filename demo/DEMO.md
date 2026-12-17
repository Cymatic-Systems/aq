# aq live demo: real Arrow data, real Arrow tools

`aq` runs on the host and queries files written by real Apache Arrow tooling. The day before,
**pyarrow** and **Polars** (in a Docker image) write one month of real NYC taxi trips, about
3 million rows, as Arrow IPC files. Each writer uses its own settings: LZ4, ZSTD and no
compression, plus dictionary, large-string and string-view columns. On the day it's one
terminal, a data folder and `aq`.

Rehearsed on a 14-vCPU Linux VM. On that machine:
- `aq` reads 3M rows from any of the files in about 1.4 s.
- A `group_by` over all 3M rows takes about 4 s, including the read.

## 1. The day before

Needs Docker and Rust. The downloads are about 50 MB of data and 400 MB of Python packages.

```sh
cd ~/aq
cargo build --release
source demo/env.sh                                    # sets $DEMO, $DATA and the helpers
docker build -t aq-demo-py $DEMO                      # pyarrow + Polars image, ~4 min

mkdir -p $DATA && cd $DATA
curl -fO https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet
curl -fO https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv
py prepare.py
```

`prepare.py` adds borough, zone and payment names by ID, renames the two timestamp columns to
`pickup_at`/`dropoff_at`, and writes the same table three times:

| File | Written by | Encoding | Size |
|---|---|---|---|
| `trips.arrow` | pyarrow `write_feather`, default settings | IPC file, **LZ4** | 119 MB |
| `trips-polars.arrow` | Polars `write_ipc` (its own Rust writer) | IPC file, **ZSTD**, string views | 61 MB |
| `trips.arrows` | pyarrow `new_stream` | IPC stream, uncompressed | 456 MB |
| `zones.arrow` | pyarrow | IPC file, 265 rows | 15 KB |

After that, nothing needs the internet or Docker. Rehearse the whole of section 2 once.

## 2. The demo

One terminal:

```sh
cd ~/aq/demo/data && source ../env.sh
```

**Start small: the zone lookup table.** With only a file name, `aq` prints every row as JSON.

```sh
aq zones.arrow | head -12
aq -t 'select(.Zone | contains("Airport"))' zones.arrow
aq -t 'group_by(.Borough) | {Borough, zones: count} | sort_by(.zones; desc)' zones.arrow
```

**The big file: what's in it?**

```sh
ls -lh trips*.arrow*
aq --schema -t trips.arrow
aq length trips.arrow                       # 2964624
```

**Real questions.**

```sh
aq -t 'head(5) | {pickup_at, pickup_zone, dropoff_zone, trip_distance, total_amount}' trips.arrow

# Busiest pickup zones, and what they pay
time aq -t 'group_by(.pickup_zone) | {pickup_zone, trips: count, avg_fare: (mean(.fare_amount) * 100 | round) / 100} | sort_by(.trips; desc) | head(10)' trips.arrow
```

Expected: JFK Airport is first with 145,240 trips at an average fare of $59.40, just ahead of
Midtown Center (143,471, $15.21). LaGuardia is 9th. This takes about 4 s.

```sh
# Who tips? (In this data, cash tips aren't recorded.)
aq -t 'group_by(.payment) | {payment, trips: count, avg_tip: (mean(.tip_amount) * 100 | round) / 100} | sort_by(.trips; desc)' trips.arrow
```

Expected: Credit card 2,319,046 trips at $4.17; Cash 439,191 at $0.00.

```sh
# JFK to Manhattan: what do people pay?
aq -t 'select(.pickup_zone == "JFK Airport" and .dropoff_borough == "Manhattan") | group_by(.fare_amount) | {fare_amount, trips: count} | sort_by(.trips; desc) | head(3)' trips.arrow
```

Expected: `70.0` with 69,864 trips, then `-70.0` (677 refunds).

**Real data is dirty.**

```sh
# January data... from 2002 and 2009?
aq -t 'select(.pickup_at < "2024-01-01" or .pickup_at >= "2024-02-01") | {pickup_at, dropoff_at, pickup_zone, total_amount} | sort_by(.pickup_at) | head(5)' trips.arrow

# A 312,722-mile taxi ride for $22.15
aq -t 'select(.trip_distance > 1000) | {pickup_zone, dropoff_zone, trip_distance, total_amount} | sort_by(.trip_distance; desc) | head(5)' trips.arrow

aq 'select(.total_amount < 0) | length' trips.arrow          # 35504 refunds/voids
aq 'select(.passenger_count == null) | length' trips.arrow   # 140162
```

**Same data, three writers.** Run the same query on each file:

```sh
for f in trips.arrow trips-polars.arrow trips.arrows; do
  aq -c 'select(.pickup_zone == "JFK Airport") | {trips: count, avg_tip: mean(.tip_amount)}' $f
done
```

All three print `{"trips":145240,"avg_tip":8.86350240980447}`.

**Streams on stdin.** The stream format is what pipes, sockets and Arrow Flight carry, so aq
reads it from stdin like any Unix filter:

```sh
cat trips.arrows | aq length                # 2964624
```

**Optional: try the audience's question.** The column names are in `aq --schema -t trips.arrow`.

## Likely questions

- **Why not just use DuckDB, Polars or pandas?** Use them for analysis. aq is for the shell: it's
  one binary with no runtime and starts instantly, and you already know the language from
  jq. It's for looking at a file, piping a stream, or a one-line check in a script.
- **Why not convert to JSON and use jq?** 3M rows as JSON is gigabytes, and jq would parse every
  row into objects. aq keeps the data columnar until it prints, and only prints what's left.
- **How big can the input be?** It has to fit in memory: the 119 MB LZ4 file used about 1 GB.
  Streaming evaluation is on the list.
- **Parquet?** Not yet. Arrow IPC only; `prepare.py` converts the Parquet download.
- **Joins?** Not yet, so `prepare.py` adds the zone names for us.
- **Does it work with Arrow Flight or other services?** Through a pipe. Flight sends the same
  IPC stream format as the `.arrows` file, so a client that writes the record batches it
  receives to stdout (a few lines of pyarrow) pipes straight into aq. aq has no network client
  of its own.
- **Does it handle dictionaries, nested data and timestamps?** Yes. Dictionary columns are
  decoded automatically. `.a.b` reaches into structs and `.tags[0]` into lists. Temporal types
  print as ISO 8601 and compare with strings.

## 3. Afterwards

```sh
# optional: everything the demo downloaded or built
docker rmi aq-demo-py; rm -rf ~/aq/demo/data
```

## Notes

- The image uses `polars[rtcompat]` because the rehearsal VM has no AVX2. The standard Polars
  build crashes on such CPUs.
- Pipes on the rehearsal VM are slow (about 100 MB/s), so `cat trips.arrows | aq length` takes
  5–6 s there, against 1 s for `aq length trips.arrows`. A laptop with normal pipes is faster.
