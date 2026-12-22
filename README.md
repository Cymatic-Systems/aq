# aq

`aq` is like `jq`, but for [Apache Arrow IPC](https://arrow.apache.org/docs/python/ipc.html) data. It reads files in both the IPC **file** format (`.arrow`, Feather v2) and the IPC **stream** format (`.arrows`), uncompressed or LZ4/ZSTD-compressed, and JSON rows (NDJSON or arrays of objects). It runs a jq-flavoured filter over the rows and prints the result as JSON or as a table.

Filters run **column by column** using Arrow compute kernels. Rows are never converted to JSON objects until output.

```sh
aq . data.arrow                                   # every row as JSON
aq -t 'select(.age > 30) | {name, age} | sort_by(.age; desc) | head(10)' people.arrow
aq -r '.name | ascii_upcase' people.arrows        # raw strings, one per line
aq 'group_by(.country) | {country, n: count, avg_age: mean(.age)}' people.arrow
cat people.arrows | aq length                     # read from stdin
aq -r '"\(.name) (\(.age))"' people.arrow           # string interpolation
aq -o csv 'select(.age > 30) | {name, age}' people.arrow > people.csv
aq -o arrow 'select(.country == "IE")' people.arrow | aq -o arrow 'sort_by(.age)' | aq -t .   # chains
aq --schema people.arrow                          # column names / types
aq -t describe people.arrow                       # counts, nulls, min and max of every column
aq -t 'sort_by(.age)' people.ndjson               # JSON in, types inferred
aq -o arrow --input-schema 'age: Int32, joined: Date32' . people.json > people.arrows
```

To create sample data to play with:

```sh
cargo run --example make_sample -- /tmp/aq-demo
```

For a live demo on 3 million real NYC taxi trips written by pyarrow and Polars, see [demo/DEMO.md](demo/DEMO.md).

## Usage

```
aq [OPTIONS] [FILTER] [FILE...]
```

| Option | Meaning |
|---|---|
| `-c`, `--compact` | one JSON value per line |
| `-r`, `--raw-output` | print strings without quotes |
| `-o`, `--output FORMAT` | `json` (default), `table`, `csv`, `tsv`, `arrow` (IPC stream) or `arrow-file` (IPC file) |
| `-t`, `--table` | same as `-o table` |
| `-s`, `--slurp` | print all results as one JSON array |
| `-C`, `--color-output` / `-M`, `--monochrome-output` | colour JSON output, or don't (default: colour on a terminal unless `NO_COLOR` is set) |
| `--schema` | same as the `schema` filter |
| `--input-schema SPEC` | column types for JSON input, e.g. `'age: Int32, joined: Date32'` (see below) |

- `-c`, `-r` and `-s` only apply to JSON output.
- `-o csv` / `-o tsv` write a header row; nulls are empty and nested values are JSON (TSV escapes as jq's `@tsv`).
- `-o arrow` / `-o arrow-file` keep everything Arrow knows about the result: column types, nullability, field metadata and schema metadata, so `aq -o arrow … | aq …` chains lose nothing. Table operations (`select`, `sort_by`, `head`, ...) keep all of it; a column read unchanged or converted keeps its field metadata and nullability, whether alone (`.name`, `.address.city`, `.age | cast("Int8")`) or in an object (`{name, n: .score}`); computed values (`.score * 2`, `max(.score)`) start without any. A bare column becomes a one-column table. See [Metadata](#metadata) for showing and changing it. Arrow output refuses to write to a terminal.
- With several input files, schema metadata comes from the first one.
- The filter defaults to `.`. If the only argument names an existing file, `aq` treats it as the input (`aq data.arrow` is the same as `aq . data.arrow`).
- With no files, or with `-`, `aq` reads stdin. The format (Arrow file, Arrow stream or JSON) is detected automatically for each input.
- If you pass several files, `aq` joins them into one table. Arrow inputs must all have the same schema.
- Exit codes: `2` for usage errors, `3` for filter syntax errors, `5` for runtime and I/O errors. Errors go to stderr; a failed run writes nothing to stdout, whatever the format. A reader that stops early (`aq . big.arrow | head`) is not an error.
- A filter that starts with `-` (`-.x`) needs `--` before it: `aq -- '-.x' data.arrow`.

## JSON input

Input that starts with `{` or `[` is read as JSON: one object per row, as NDJSON, objects separated by any whitespace, or arrays of objects (or a mix). Nested objects become struct columns and arrays become list columns.

Column types are inferred from all the JSON rows together: whole numbers become `Int64`, numbers with a fraction (or a mix of both) `Float64`, `true`/`false` `Boolean`, a column that mixes strings with other scalars `Utf8`, and a column that is always `null` or missing `Null`. Columns appear in the order they are first seen; a key missing from a row is `null`. A field that holds an object in some rows and a scalar or array in others is an error.

`--input-schema` replaces the inferred types of the columns it names; the rest are still inferred. Types are written as `aq --schema` prints them, so dates and timestamps can be read from strings or numbers:

```sh
aq --input-schema 'age: Int32, joined: Date32, last_login: Timestamp(ms, "UTC"), country: Dictionary(Int32, Utf8)' . people.ndjson
```

Quote a column name with a comma or colon in it as a JSON string: `'"a, b": Int64'`. A value that doesn't fit its column's type is an error that names the column.

When JSON and Arrow inputs are given together, the JSON rows are read with the Arrow schema; `--input-schema` only applies when every input is JSON.

## Data model

The input is a **table**, which behaves like jq's array of row objects. `aq` applies row-wise expressions to every row, as if they were wrapped in `.[] | ...`:

| Input | Filter | Result |
|---|---|---|
| table | `.name` | a column: one value per row |
| table | `{name, age}` | a new table |
| table | `select(.x > 1)`, `sort_by(.x)`, `head(5)` ... | a table |
| table | `length`, `count`, `sum(.x)` | a single value |
| table | `group_by(.k)` | groups (jq's array of arrays) |

## Language reference

**Paths:** `.`, `.col`, `."col with spaces"`, `.["col"]`, `.a.b` (struct fields), `.tags[0]` / `.tags[-1]` (list elements), `.[n]` (the nth row), `.[a:b]` (a slice of rows), `.[]` (on a table: the rows; on a list column: the flattened elements).

**Literals and operators:** numbers, `"strings"` (with jq interpolation: `"\(.name) is \(.age)"`; values convert as with `tostring`, `null` as `"null"`), `true`, `false`, `null`; `+ - * / %` (`+` also joins strings, and `/` always returns a float, as in jq); `== != < <= > >=`; `and`, `or`, `not`; `a // b` (alternative); `if c then a elif d then b else e end`; `|`; parentheses.

**Table operations:**

| | |
|---|---|
| `select(cond)` | keep rows where `cond` is truthy |
| `map(f)` | apply `f` to each row; aggregates inside are *broadcast* to every row |
| `sort_by(.a, .b)`, `sort_by(.a; desc)`, `sort` | stable sort, nulls first |
| `group_by(.k, ...)` | group rows, ordered by key |
| `unique_by(.k)`, `unique` | first row for each distinct key |
| `min_by(f)`, `max_by(f)` | the row with the smallest / largest `f` (first / last on ties, as in jq) |
| `head(n)`, `limit(n)`, `limit(n; f)`, `tail(n)` | first or last `n` rows |
| `first`, `last`, `first(f)`, `last(f)`, `reverse` | |
| `length` | number of rows |
| `keys` (sorted), `keys_unsorted`, `columns` (schema order) | column names, as a JSON array |
| `schema` | a table of `name`, `type`, `nullable`, `metadata` (field metadata) |
| `describe` | a table with one row per column: `name`, `type`, `count` (non-null values), `nulls`, `min`, `max` |
| `rename({old: "new", ...})` | rename columns, keeping the others, the column order, types and metadata; the names change all at once, so `rename({a: "b", b: "a"})` swaps them |
| `rename(f)` | rename every column to `f` applied to its name: `rename(ascii_downcase)`, `rename(gsub(" "; "_"))`, `rename("raw_" + .)` |

**Aggregates:** `count`, `count(f)` (non-null values), `sum(f)`, `min(f)`, `max(f)`, `mean(f)` / `avg(f)`, `count_distinct(f)`, `any(f)`, `all(f)` (jq truthiness; over no rows `any` is false and `all` is true). On a column, the argument can be left out: `.age | max`.

- An expression that contains an aggregate is evaluated **once**: `{n: count, total: sum(.x)}` returns a single row. Any plain paths in it take the value from the first row.
- Inside `select` and `sort_by`, and with `map`, aggregates are broadcast to every row instead: `select(.score > mean(.score))`.

**After `group_by`:**

- `{k, n: count, avg: mean(.v)}` or `map(f)` produces one result per group.
- `length` is the number of groups.
- `select(f)` filters groups.
- `head`, `first`, `.[n]` and similar pick groups.
- `rename(...)` and `cast({...})` change the columns and keep the groups.

The jq idiom `group_by(.k) | map({k: .[0].k, n: length})` also works.

**Value functions:** `length` (characters in a string, elements in a list), `ascii_downcase`, `ascii_upcase`, `trim`, `ltrim`, `rtrim`, `ltrimstr(s)`, `rtrimstr(s)`, `startswith(s)`, `endswith(s)`, `contains(s)`, `test(re; flags)`, `sub(re; repl; flags)`, `gsub(re; repl)`, `split(sep)`, `join(sep)`, `tostring` (objects and arrays as JSON), `tonumber`, `floor`, `ceil`, `round`, `abs`, `sqrt`, `type`, `not`, `has(key)` (a field of an object, or an index of an array).

**Types:** `cast(T)` converts a value to the Arrow type `T`, written as `aq --schema` prints it: `.age | cast("Int8")`, `.joined | cast("Utf8")`, `.when | cast("Timestamp(ms, \"UTC\")")`, `.price | cast("Decimal128(10, 2)")`, `.country | cast("Dictionary(Int32, Utf8)")`. It works anywhere a value does: in objects, `select`, `sort_by` and aggregates (`sum(.cents | cast("Int64"))`). A value that can't be converted (`"abc"` to `Int32`, `300` to `Int8`) is an error that names it; `try_cast(T)` gives `null` for it instead. Any conversion Arrow supports works: between numbers (floats are truncated towards zero), strings, booleans, dates, times, timestamps, durations, decimals, dictionaries, and lists of these; objects and arrays cast to a string become their JSON text, as with `tostring`. `cast({age: "Int8", joined: "Utf8"})` converts the named columns of a table (or fields of an object) and keeps the rest, along with their order and metadata. `rename` works on objects too: `.address | rename({zip: "postcode"})`. A cast or renamed column keeps its name, so `aq -o arrow '.age | cast("Int16")'` writes a column called `age`.

**Dates and times:** `year`, `month`, `day`, `hour`, `minute`, `second`, `weekday` (0 = Sunday), `dayofyear` on date and timestamp columns: `group_by(.pickup_at | hour)`. Time-zone-aware timestamps give the parts in their own zone. `strftime(fmt)` formats dates, timestamps, and numbers as epoch seconds, as in jq: `.joined | strftime("%d %b %Y")`. `todate` (alias `date`) gives ISO 8601 in UTC. Dates count as midnight.

## describe

`describe` summarises every column (or, as `.age | describe`, one column) in a table:

```
$ aq -t describe people.arrow
+------------+-----------------------------------+-------+-------+---------------------------------+-------------------------------+
| name       | type                              | count | nulls | min                             | max                           |
+------------+-----------------------------------+-------+-------+---------------------------------+-------------------------------+
| id         | Int32                             | 6     | 0     | 1                               | 6                             |
| name       | Utf8                              | 5     | 1     | Alice                           | Eve                           |
| tags       | List(Utf8)                        | 6     | 0     | []                              | ["sales"]                     |
| address    | Struct("city": Utf8, "zip": Utf8) | 6     | 0     | {"city":"Austin","zip":"73301"} | {"city":"Lyon","zip":"69001"} |
| joined     | Date32                            | 6     | 0     | 2019-04-14                      | 2024-03-18                    |
...
```

- `min` and `max` work for every type, ordered as `sort_by` orders them: numbers, strings, booleans, dates, times, timestamps, durations, decimals and binary (shown as hex), dictionaries by their values, and lists, structs and maps element by element. `NaN` counts as the largest float.
- They are text, as `tostring` would give them (nested values as JSON), so that one column can hold every type. A column with no values has null `min` and `max`.
- The result is an ordinary table: `aq -o csv describe`, `aq 'describe | select(.nulls > 0) | .name'`.
- `min(f)` and `max(f)` use the same ordering, so they also work on structs and on columns that are all null.

## Metadata

Arrow keeps string key/value metadata on the schema (the whole table) and on each field (column). `aq` shows it, changes it, and keeps it through every operation (see `-o arrow` above).

| | |
|---|---|
| `metadata` | a table's schema metadata, or a column's field metadata, as an object: `aq metadata data.arrow`, `aq '.score \| metadata' data.arrow` |
| `set_metadata({k: "v", old: null})` | add or change keys, and remove the ones set to `null`; on a table or a column (`.score \| set_metadata({unit: "points"})`) |
| `clear_metadata` | remove all of a table's (or column's) metadata |
| `field_metadata` | each column's field metadata: `{"score": {"unit": "points"}, ...}` |
| `set_field_metadata({score: {unit: "points"}, name: null})` | change the field metadata of the named columns: keys set to `null` are removed, and a column set to `null` loses all of it |
| `clear_field_metadata` | remove the field metadata of every column |

- `schema` (and `--schema`) shows each field's metadata in its `metadata` column.
- Values are strings: numbers and booleans are stored as their text (`{version: 2}` stores `"2"`).
- The `*_field_metadata` functions also work on a column of objects, for its fields: `.address | set_field_metadata({city: {lang: "en"}})`.
- After `group_by`, they apply to the grouped table and keep the groups.

```sh
aq -o arrow 'set_metadata({source: "sensor-3"}) | set_field_metadata({temp: {unit: "C"}})' raw.arrow > tagged.arrows
aq -t schema tagged.arrows
```

## Semantics

- **Nulls:** comparisons follow jq. `null == null` is true, and `null` sorts before every other value, so `select(.age < 30)` *includes* rows where `age` is null. Write `select(.age != null and .age < 30)` to exclude them. Arithmetic on null gives null, and `select` treats null as false.
- **Types:** integers are widened to `Int64`, and mixed integer/float arithmetic produces `Float64`. A string compared with a date or timestamp column is parsed as that type: `select(.joined >= "2024-01-01")`. Dictionary columns are decoded automatically.
- **Missing columns are errors**, not `null` as in jq. This catches typos.
- **JSON output:** dates and timestamps are printed as ISO 8601 strings, decimals as numbers, maps as objects (when the keys are strings), and binary data as hex.

## Not supported yet

- Streaming or lazy evaluation: the whole input is loaded into memory.
- Comma (multiple outputs) and array construction `[...]`.
- Variables, `reduce`, and user-defined functions.
