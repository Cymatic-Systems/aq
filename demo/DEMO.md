# aq live demo: real Arrow data, real Arrow tools

`aq` runs on the host. Everything else is real Apache Arrow tooling:

- **pyarrow** and **Polars** (in a Docker image) write one month of real NYC taxi trips, about
  3 million rows, as Arrow IPC files. Each writer uses its own settings: LZ4, ZSTD and no
  compression, plus dictionary, large-string and string-view columns.
- An **Arrow Flight** server (pyarrow, in a container) serves the same data over gRPC, along
  with a "live" feed that replays January in fast-forward.
- A small Flight client on the host pipes what it receives into `aq` as an Arrow IPC stream.

Rehearsed on a 14-vCPU Linux VM. On that machine:
- `aq` reads 3M rows from any of the files in about 1.4 s.
- A `group_by` over all 3M rows takes about 4 s, including the read.
- Pulling the whole table over Flight into `aq` takes 5–6 s. Most of that is the VM's slow pipes,
  not Flight or `aq`.

## The talk: how it works

About five minutes before the live part. Each heading is one point to make.

**The problem.** More and more data moves around as Apache Arrow: pandas/pyarrow, Polars,
DuckDB and Spark all use it, and Arrow Flight serves it over the network. It is a binary columnar
format, so you can't `cat` it or `grep` it. To look at it you start a Python REPL and write code.

**Arrow in one minute.**
- Data is stored **by column**: each column is one contiguous typed buffer (plus a validity
  bitmap for nulls), not a sequence of row objects.
- The **IPC format** writes those buffers almost as they sit in memory, so reading is mostly
  copying (or memory-mapping). There is no parsing.
- There are two flavours. The **file** format (`.arrow`, also called Feather v2) has a footer for
  random access. The **stream** format (`.arrows`) is what goes down a pipe or a socket, and it is
  what Arrow Flight sends.
- Buffers can be compressed with LZ4 or ZSTD, and many tools do that by default.

**aq is jq for Arrow.**
- `aq FILTER FILE`, with a jq-style filter language: `select`, `{a, b}`, `sort_by`,
  `group_by`, `count`/`sum`/`mean`, string functions and so on.
- It reads either IPC format, from files or stdin, and detects which one it got. It reads
  compressed buffers, dictionary columns, large strings and string views: whatever the writer
  chose.
- Filters run **column by column on Arrow compute kernels**. `select(.fare > 50)` is one
  comparison over a column of 3M floats, not 3M little JSON objects. Rows become JSON (or a
  table) only when printed.

**Honest limits.**
- The whole input is loaded into memory: the 119 MB file becomes about 1 GB of RAM.
- There are no joins yet, no `[...]` arrays, no variables or `reduce`, and no Parquet or Arrow
  output.
- Missing columns are errors, not `null` as in jq. That's deliberate, to catch typos.

## 1. The day before

Needs Docker and Rust. The downloads are about 50 MB of data and 400 MB of Python packages.

```sh
cd ~/aq
cargo build --release
source demo/env.sh                                    # sets $DEMO, $DATA and the helpers
docker build -t aq-demo-py $DEMO                      # pyarrow + Polars image, ~4 min
python3 -m venv $DEMO/.venv && $DEMO/.venv/bin/pip install pyarrow==26.0.1   # host Flight client
docker network create aq-demo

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

After that, nothing needs the internet. Rehearse the whole of section 3 once.

## 2. Reset (before the demo, and between rehearsals)

```sh
cd ~/aq/demo && source env.sh
docker rm -f aq-flight 2>/dev/null; docker network create aq-demo 2>/dev/null
flight_up
```

`flight_up` starts the Flight server container and waits for it. It prints:

```
01:50:39  loaded 2,964,624 trips from /data/trips.arrow in 2.3s
01:50:39  serving grpc://0.0.0.0:8815: flights 'trips' and 'live' (1 simulated day every 30s)
```

The live clock starts on the first `flight get live`, not at reset.

## 3. The demo

Open three terminals and run `cd ~/aq/demo/data && source ../env.sh` in each. In terminal 2, run
`docker logs -f aq-flight` and leave it running: it shows every request the server answers.

### Files from real Arrow writers (terminal 1)

**Start small: the zone lookup table.** With only a file name, `aq` prints every row as JSON.

```sh
aq zones.arrow | head -12
aq -t 'select(.Zone | contains("Airport"))' zones.arrow
aq -t 'group_by(.Borough) | {Borough, zones: count} | sort_by(.zones; desc)' zones.arrow
```

> Say: "This is a binary columnar file. Normally I'd open Python to look inside. aq is jq for it:
> the same filter language, but it works on columns."

**The big file: what's in it?**

```sh
ls -lh trips*.arrow*
aq --schema -t trips.arrow
aq length trips.arrow                       # 2964624
```

> Say: "3 million real taxi trips from January 2024, written by pyarrow with its default settings,
> which means LZ4-compressed. The zone columns are dictionary-encoded. aq doesn't care: it reads
> what the writer chose."

**Real questions.**

```sh
aq -t 'head(5) | {pickup_at, pickup_zone, dropoff_zone, trip_distance, total_amount}' trips.arrow

# Busiest pickup zones, and what they pay
time aq -t 'group_by(.pickup_zone) | {pickup_zone, trips: count, avg_fare: (mean(.fare_amount) * 100 | round) / 100} | sort_by(.trips; desc) | head(10)' trips.arrow
```

Expected: JFK Airport is first with 145,240 trips at an average fare of $59.40, just ahead of
Midtown Center (143,471, $15.21). LaGuardia is 9th. This takes about 4 s.

> Say: "That's a group-by over 3 million rows on a laptop, in one line, straight from the file.
> Each step is an Arrow compute kernel over a whole column."

```sh
# Who tips? (In this data, cash tips aren't recorded.)
aq -t 'group_by(.payment) | {payment, trips: count, avg_tip: (mean(.tip_amount) * 100 | round) / 100} | sort_by(.trips; desc)' trips.arrow
```

Expected: Credit card 2,319,046 trips at $4.17; Cash 439,191 at $0.00.

**Real data is dirty.** This gets a laugh, and it shows why you want to look at your data.

```sh
# January data... from 2002 and 2009?
aq -t 'select(.pickup_at < "2024-01-01" or .pickup_at >= "2024-02-01") | {pickup_at, dropoff_at, pickup_zone, total_amount} | sort_by(.pickup_at) | head(5)' trips.arrow

# A 312,722-mile taxi ride for $22.15
aq -t 'select(.trip_distance > 1000) | {pickup_zone, dropoff_zone, trip_distance, total_amount} | sort_by(.trip_distance; desc) | head(5)' trips.arrow

aq 'select(.total_amount < 0) | length' trips.arrow          # 35504 refunds/voids
aq 'select(.passenger_count == null) | length' trips.arrow   # 140162
```

> Say: "Comparing a string with a timestamp column parses the string as a timestamp. Nulls
> behave as in jq."

**Same data, three writers.** Run the same query on each file:

```sh
for f in trips.arrow trips-polars.arrow trips.arrows; do
  aq -c 'select(.pickup_zone == "JFK Airport") | {trips: count, avg_tip: mean(.tip_amount)}' $f
done
```

All three print `{"trips":145240,"avg_tip":8.86350240980447}`.

> Say: "pyarrow with LZ4, Polars' own Rust writer with ZSTD and string views, and an
> uncompressed stream. Three different files, the same answer to the last digit. (In rehearsal we
> also diffed the full 3-million-row output of pyarrow's file against Polars'.) Streams work on
> stdin too:" `cat trips.arrows | aq length`

### Arrow Flight (terminals 1 and 2)

**What is the server offering?**

```sh
flight ls
```

```
trips   2,964,624 rows    455.6 MiB  24 columns
live            0 rows      0.0 MiB  24 columns
```

> Say: "Arrow Flight is Arrow's RPC protocol over gRPC. The server sends record batches in the
> IPC stream format, the same bytes as the `.arrows` file. Our client writes that stream to stdout,
> so it pipes straight into aq. Terminal 2 shows the server's side."

```sh
flight get trips | aq length
flight get trips | aq -t 'select(.pickup_zone == "JFK Airport" and .dropoff_borough == "Manhattan") | group_by(.fare_amount) | {fare_amount, trips: count} | sort_by(.trips; desc) | head(3)'
```

Expected: `70.0` with 69,864 trips, then `-70.0` (677 refunds). Each command takes 5–6 s, and
terminal 2 logs `do_get trips -> 2,964,624 rows in 46 batches`.

> Say: "JFK to Manhattan is a flat $70 fare, and the data shows it, along with the refunds.
> That's 3 million rows over gRPC, straight into aq, without a file in between."

### Live (terminal 3)

The `live` flight replays January in fast-forward: one simulated day every 30 s. Each request
returns all trips picked up so far.

```sh
every 3 'flight get live | aq -t "{trips: count, revenue: sum(.total_amount) | round, avg_tip: (mean(.tip_amount) * 100 | round) / 100, clock: (.pickup_at | max)}"'
```

The counts climb: about 26,000 trips by 04:20 on New Year's morning, then about 58,000 by 16:20.
Terminal 2 logs each request with the simulated clock. Leave it running while you answer
questions. `flight rewind` (in terminal 1) restarts the replay at midnight on 1 January.

> Say: "Every 3 seconds: a Flight request, an Arrow stream, a filter, an answer. You can point
> aq at whatever a service is serving right now and ask it questions, without writing a client."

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
- **Is the Flight part real Flight?** Yes. The server is pyarrow's `FlightServerBase`, and the
  client calls `do_get` and re-emits the record batches as an IPC stream (LZ4-compressed, which aq
  reads). `do_get` works the same way on any Flight server. Flight SQL servers such as Dremio and
  InfluxDB 3 need a query call first to get the ticket. Authentication would be the client's
  job.
- **Does it handle dictionaries, nested data and timestamps?** Yes. Dictionary columns are
  decoded automatically. `.a.b` reaches into structs and `.tags[0]` into lists. Temporal types
  print as ISO 8601 and compare with strings.

## 4. Afterwards

```sh
docker rm -f aq-flight; docker network rm aq-demo
# optional: everything the demo downloaded or built
docker rmi aq-demo-py; rm -rf ~/aq/demo/data ~/aq/demo/.venv
```

## Notes

- The image uses `polars[rtcompat]` because the rehearsal VM has no AVX2. The standard Polars
  build crashes on such CPUs.
- **Pipes on the rehearsal VM are slow,** about 100 MB/s. The `flight` client therefore sends an
  LZ4-compressed stream by default (124 MB instead of 456 MB), which made `flight get trips | aq`
  about 40% faster. Set `FLIGHT_COMPRESSION=none` to compare, or `=zstd`. A laptop with normal
  pipes should be faster.
- `every` stands in for `watch`, so it can call the shell functions from `env.sh`. Stop it with
  Ctrl-C.
- To fast-forward the live feed, restart the server with a different speed:
  `docker rm -f aq-flight; LIVE_SPEED=8640 flight_up` (a day every 10 s).
- The live feed tops out at the full month (about 2.96M rows), when each refresh takes as long as
  `flight get trips`. Run `flight rewind` before it gets there.
