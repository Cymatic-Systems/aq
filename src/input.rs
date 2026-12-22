//! Reading input from files or stdin: Arrow IPC (file or stream format) or
//! JSON (one object per row: NDJSON, concatenated objects, or arrays of
//! objects). The format is detected from the first bytes of each input.

use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use arrow::array::{RecordBatch, RecordBatchOptions};
use arrow::compute::{cast, concat_batches};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::ipc::reader::{FileReader, StreamReader};
use arrow::json::reader::{ReaderBuilder, infer_json_schema_from_iterator};
use serde_json::Value as Json;

/// Magic bytes at the start of the IPC *file* format (`.arrow`, Feather v2).
const FILE_MAGIC: &[u8; 6] = b"ARROW1";

/// Column types given on the command line (`--input-schema`), used in place
/// of the types inferred from JSON input.
pub type TypeOverrides = Vec<(String, DataType)>;

/// One input, as read.
enum Input {
    Arrow(SchemaRef, Vec<RecordBatch>),
    /// The rows of a JSON input, each an object.
    Json(Vec<Json>),
}

/// Read all inputs (`-` means stdin) and concatenate them into one batch.
///
/// All Arrow inputs must share the same schema. JSON inputs are read with the
/// schema of the first Arrow input if there is one; otherwise their column
/// types are inferred from all JSON rows together, then `overrides` replace
/// the inferred types of the columns they name.
pub fn read_inputs(paths: &[String], overrides: &TypeOverrides) -> Result<RecordBatch> {
    let stdin = ["-".to_string()];
    let paths = if paths.is_empty() { &stdin[..] } else { paths };

    let mut inputs = Vec::with_capacity(paths.len());
    for path in paths {
        let input = read_one(path).with_context(|| format!("reading {}", display(path)))?;
        inputs.push((path, input));
    }

    let mut arrow_schema: Option<(&SchemaRef, &str)> = None;
    for (path, input) in &inputs {
        if let Input::Arrow(s, _) = input {
            match arrow_schema {
                None => arrow_schema = Some((s, path)),
                Some((first, first_path)) => {
                    if first.fields() != s.fields() {
                        bail!(
                            "schema of {} does not match schema of {}",
                            display(path),
                            display(first_path)
                        );
                    }
                }
            }
        }
    }

    let schema = match arrow_schema {
        Some((s, _)) => {
            if !overrides.is_empty() {
                bail!("--input-schema only applies to JSON input, and Arrow input was given");
            }
            s.clone()
        }
        None => Arc::new(json_schema(&inputs, overrides)?),
    };

    let mut batches = Vec::new();
    for (path, input) in inputs {
        match input {
            Input::Arrow(_, bs) => batches.extend(bs),
            Input::Json(mut rows) => batches.push(
                decode_json(&mut rows, &schema)
                    .with_context(|| format!("reading {}", display(path)))?,
            ),
        }
    }
    Ok(concat_batches(&schema, &batches)?)
}

/// Parse an `--input-schema` spec: `name: Type, name: Type, ...`. Types use
/// Arrow's names as `aq --schema` prints them (`Int32`, `Utf8`, `Date32`,
/// `Timestamp(ms, "UTC")`, `List(Int64)`, ...). A column name may be written
/// as a JSON string, e.g. `"a, b": Int64`.
pub fn parse_type_overrides(spec: &str) -> Result<TypeOverrides> {
    let mut out: TypeOverrides = Vec::new();
    for part in split_top_level(spec) {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (name, ty) = if part.starts_with('"') {
            let mut it = serde_json::Deserializer::from_str(part).into_iter::<String>();
            let name = it
                .next()
                .context("missing column name")?
                .with_context(|| format!("bad column name in `{part}`"))?;
            let rest = part[it.byte_offset()..].trim_start();
            let ty = rest
                .strip_prefix(':')
                .with_context(|| format!("expected `name: Type`, found `{part}`"))?;
            (name, ty)
        } else {
            let (name, ty) = part
                .split_once(':')
                .with_context(|| format!("expected `name: Type`, found `{part}`"))?;
            (name.trim().to_string(), ty)
        };
        if name.is_empty() {
            bail!("missing column name in `{part}`");
        }
        let ty: DataType = ty
            .trim()
            .parse()
            .map_err(|e| anyhow::anyhow!("bad type for column `{name}`: {e}"))?;
        if out.iter().any(|(n, _)| *n == name) {
            bail!("column `{name}` is given more than once");
        }
        out.push((name, ty));
    }
    if out.is_empty() {
        bail!("no columns given");
    }
    Ok(out)
}

/// Split at commas that are not inside brackets or a quoted string.
fn split_top_level(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let (mut depth, mut in_str, mut escaped, mut start) = (0i32, false, false, 0);
    for (i, c) in s.char_indices() {
        if in_str {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(&s[start..]);
    parts
}

/// Infer one schema from the rows of every JSON input, then apply `overrides`.
fn json_schema(inputs: &[(&String, Input)], overrides: &TypeOverrides) -> Result<Schema> {
    let rows = inputs.iter().flat_map(|(_, input)| match input {
        Input::Json(rows) => rows.iter(),
        Input::Arrow(..) => [].iter(),
    });
    let inferred = infer_json_schema_from_iterator(rows.map(Ok)).map_err(|e| {
        let e = e.to_string();
        let e = e.strip_prefix("Json error: ").unwrap_or(&e);
        if e.contains("Expected") || e.contains("Incompatible type") {
            anyhow::anyhow!(
                "cannot infer column types from the JSON input: a field holds an object in some rows and a scalar or array in others"
            )
        } else {
            anyhow::anyhow!("cannot infer column types from the JSON input: {e}")
        }
    })?;

    let mut fields: Vec<Field> = inferred
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    for (name, ty) in overrides {
        let Some(field) = fields.iter_mut().find(|f| f.name() == name) else {
            let known: Vec<&str> = fields.iter().map(|f| f.name().as_str()).collect();
            bail!(
                "--input-schema names column `{name}`, which is not in the JSON input (columns: {})",
                known.join(", ")
            );
        };
        *field = field.clone().with_data_type(ty.clone());
    }
    Ok(Schema::new(fields))
}

/// Read JSON rows into a batch with `schema`. The JSON reader has no
/// dictionary support, so dictionary columns are read as their value type
/// and then dictionary-encoded.
fn decode_json(rows: &mut [Json], schema: &SchemaRef) -> Result<RecordBatch> {
    let fields = DataType::Struct(schema.fields().clone());
    for (i, row) in rows.iter_mut().enumerate() {
        if let Some(key) = row
            .as_object()
            .and_then(|o| o.keys().find(|k| schema.column_with_name(k).is_none()))
        {
            bail!("row {} has key `{key}`, which is not a column", i + 1);
        }
        for f in schema.fields().iter().filter(|f| !f.is_nullable()) {
            if row.get(f.name()).is_none_or(Json::is_null) {
                bail!(
                    "row {} has no value for column `{}`, which cannot be null",
                    i + 1,
                    f.name()
                );
            }
        }
        conform(row, &fields);
    }
    let plain: Vec<Field> = schema
        .fields()
        .iter()
        .map(|f| {
            f.as_ref()
                .clone()
                .with_data_type(undictionary(f.data_type()))
        })
        .collect();
    let plain = Arc::new(Schema::new(plain));
    let mut decoder = ReaderBuilder::new(plain.clone())
        // Numbers and booleans read into a string column become strings
        // (inference picks Utf8 when a column mixes them with strings).
        .with_coerce_primitive(true)
        // A key that is not a column is an error, not silently dropped.
        .with_strict_mode(true)
        .with_batch_size(rows.len().max(1))
        .build_decoder()?;
    decoder.serialize(rows)?;
    let batch = match decoder.flush()? {
        Some(batch) => batch,
        None => RecordBatch::new_empty(plain),
    };
    let columns = batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(col, f)| {
            if col.data_type() == f.data_type() {
                Ok(col.clone())
            } else {
                cast(col, f.data_type()).with_context(|| {
                    format!("converting column `{}` to {}", f.name(), f.data_type())
                })
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new_with_options(
        schema.clone(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

/// Inference gives a column that holds both scalars and lists a list type,
/// but the JSON reader only reads arrays into lists: wrap the scalars.
fn conform(v: &mut Json, t: &DataType) {
    match (t, v) {
        (DataType::Struct(fields), Json::Object(map)) => {
            for f in fields {
                if let Some(v) = map.get_mut(f.name()) {
                    conform(v, f.data_type());
                }
            }
        }
        (
            DataType::List(f)
            | DataType::LargeList(f)
            | DataType::ListView(f)
            | DataType::LargeListView(f)
            | DataType::FixedSizeList(f, _),
            v,
        ) => match v {
            Json::Null => {}
            Json::Array(items) => items.iter_mut().for_each(|v| conform(v, f.data_type())),
            scalar => {
                let mut item = scalar.take();
                conform(&mut item, f.data_type());
                *scalar = Json::Array(vec![item]);
            }
        },
        _ => {}
    }
}

/// `t` with any top-level dictionary encoding removed.
fn undictionary(t: &DataType) -> DataType {
    match t {
        DataType::Dictionary(_, v) => undictionary(v),
        t => t.clone(),
    }
}

fn display(path: &str) -> String {
    if path == "-" {
        "<stdin>".to_string()
    } else {
        path.to_string()
    }
}

fn read_one(path: &str) -> Result<Input> {
    if path == "-" {
        let mut buf = Vec::new();
        std::io::stdin().lock().read_to_end(&mut buf)?;
        if first_byte(&buf).is_none() {
            bail!("no input on stdin");
        }
        if looks_like_json(&buf) {
            return read_json(&buf);
        }
        return read_arrow(Cursor::new(buf));
    }
    let mut file = BufReader::new(File::open(Path::new(path))?);
    let mut head = [0u8; 64];
    let n = read_up_to(&mut file, &mut head)?;
    file.seek(SeekFrom::Start(0))?;
    if first_byte(&head[..n]).is_none() {
        // Empty, or (rarely) more than 64 bytes of leading whitespace.
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;
        if first_byte(&buf).is_none() {
            bail!("the file is empty");
        }
        return if looks_like_json(&buf) {
            read_json(&buf)
        } else {
            read_arrow(Cursor::new(buf))
        };
    }
    if looks_like_json(&head[..n]) {
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;
        return read_json(&buf);
    }
    read_arrow(file)
}

/// The first byte that isn't a byte-order mark or whitespace.
fn first_byte(head: &[u8]) -> Option<u8> {
    head.strip_prefix(b"\xEF\xBB\xBF")
        .unwrap_or(head)
        .iter()
        .copied()
        .find(|b| !b.is_ascii_whitespace())
}

/// JSON input starts (after any whitespace) with `{` or `[`. Neither can
/// start Arrow data: a file begins with `ARROW1`, a stream with 0xFFFFFFFF
/// or a message length.
fn looks_like_json(head: &[u8]) -> bool {
    matches!(first_byte(head), Some(b'{' | b'['))
}

/// Read a sequence of JSON values (NDJSON, or values separated by any
/// whitespace). Each value is a row (an object) or an array of rows.
fn read_json(buf: &[u8]) -> Result<Input> {
    let buf = buf.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(buf);
    let mut rows = Vec::new();
    let mut values = serde_json::Deserializer::from_slice(buf).into_iter::<Json>();
    while let Some(v) = values.next() {
        let v = v.context("invalid JSON")?;
        match v {
            Json::Object(_) => rows.push(v),
            Json::Array(items) => {
                for (i, item) in items.into_iter().enumerate() {
                    if !item.is_object() {
                        bail!(
                            "JSON rows must be objects, but element {i} of the array ending on line {} is {}",
                            line_at(buf, values.byte_offset()),
                            kind(&item)
                        );
                    }
                    rows.push(item);
                }
            }
            other => bail!(
                "JSON rows must be objects, but the value ending on line {} is {}",
                line_at(buf, values.byte_offset()),
                kind(&other)
            ),
        }
    }
    Ok(Input::Json(rows))
}

fn line_at(buf: &[u8], offset: usize) -> usize {
    1 + buf[..offset].iter().filter(|&&b| b == b'\n').count()
}

fn kind(v: &Json) -> &'static str {
    match v {
        Json::Null => "null",
        Json::Bool(_) => "a boolean",
        Json::Number(_) => "a number",
        Json::String(_) => "a string",
        Json::Array(_) => "an array",
        Json::Object(_) => "an object",
    }
}

fn read_arrow<R: Read + Seek>(mut r: R) -> Result<Input> {
    let mut magic = [0u8; 6];
    let n = read_up_to(&mut r, &mut magic)?;
    r.seek(SeekFrom::Start(0))?;
    if n == FILE_MAGIC.len() && &magic == FILE_MAGIC {
        let reader = FileReader::try_new(r, None).context("invalid Arrow IPC file")?;
        let schema = reader.schema();
        let batches = reader.collect::<Result<Vec<_>, _>>()?;
        Ok(Input::Arrow(schema, batches))
    } else {
        let reader =
            StreamReader::try_new(r, None).context("not JSON, or an Arrow IPC file or stream")?;
        let schema = reader.schema();
        let batches = reader.collect::<Result<Vec<_>, _>>()?;
        Ok(Input::Arrow(schema, batches))
    }
}

fn read_up_to(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..])? {
            0 => break,
            k => n += k,
        }
    }
    Ok(n)
}
