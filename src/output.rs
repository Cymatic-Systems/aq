//! Rendering results as JSON or as a pretty table.

use std::io::Write;
use std::sync::Arc;

use anyhow::Result;
use arrow::array::{
    Array, ArrayRef, AsArray, GenericListArray, OffsetSizeTrait, RecordBatch, RecordBatchOptions,
};
use arrow::compute::{cast, take};
use arrow::datatypes::*;
use arrow::ipc::writer::{FileWriter, StreamWriter};
use arrow::util::display::{ArrayFormatter, FormatOptions};
use arrow::util::pretty::pretty_format_batches;
use serde::Serialize;
use serde_json::ser::{CompactFormatter, PrettyFormatter, Serializer};
use serde_json::{Map, Value as J};

use crate::color::ColorFormatter;
use crate::eval::Value;

/// What to write (`-o FORMAT`; the doc comments are the `--help` text).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Format {
    /// JSON, one value per result (default)
    #[default]
    Json,
    /// Pretty ASCII table
    Table,
    /// Comma-separated values with a header row
    Csv,
    /// Tab-separated values with a header row (escaped as jq's @tsv)
    Tsv,
    /// Arrow IPC stream, keeping types and metadata: pipe it into aq, pyarrow, Polars, ...
    Arrow,
    /// Arrow IPC file (Feather v2), keeping types and metadata
    ArrowFile,
}

impl Format {
    /// The name used with `-o`.
    pub fn name(self) -> String {
        use clap::ValueEnum;
        self.to_possible_value()
            .map(|v| v.get_name().to_string())
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct OutputOptions {
    pub format: Format,
    /// One JSON value per line.
    pub compact: bool,
    /// Print strings without quotes.
    pub raw: bool,
    /// Collect all rows into a single JSON array.
    pub slurp: bool,
    /// Colour JSON output, as jq does on a terminal.
    pub color: bool,
}

/// Rows are converted to JSON in chunks to bound memory use.
const CHUNK: usize = 8192;

pub fn write_value(v: &Value, opts: OutputOptions, w: &mut impl Write) -> Result<()> {
    match opts.format {
        Format::Table => return write_table(v, opts, w),
        Format::Csv | Format::Tsv => return write_delimited(v, opts.format == Format::Tsv, w),
        Format::Arrow => return write_arrow(v, w, false),
        Format::ArrowFile => return write_arrow(v, w, true),
        Format::Json => {}
    }
    match v {
        Value::Table { rows, .. } | Value::Column { array: rows, .. } => {
            if opts.slurp {
                write_json(&J::Array(to_json(rows)?), opts, w)
            } else {
                for start in (0..rows.len()).step_by(CHUNK) {
                    let len = CHUNK.min(rows.len() - start);
                    for j in to_json(&rows.slice(start, len))? {
                        write_json(&j, opts, w)?;
                    }
                }
                Ok(())
            }
        }
        Value::Grouped { rows, groups } => {
            let rows = rows.rows().expect("table or column");
            let mut all = Vec::new();
            for g in groups {
                let group = J::Array(to_json(&take(rows.as_ref(), g, None)?)?);
                if opts.slurp {
                    all.push(group);
                } else {
                    write_json(&group, opts, w)?;
                }
            }
            if opts.slurp {
                write_json(&J::Array(all), opts, w)?;
            }
            Ok(())
        }
        Value::Json(j) => write_json(j, opts, w),
    }
}

fn write_json(j: &J, opts: OutputOptions, w: &mut impl Write) -> Result<()> {
    match j {
        J::String(s) if opts.raw => w.write_all(s.as_bytes())?,
        _ if opts.color && opts.compact => {
            j.serialize(&mut Serializer::with_formatter(
                &mut *w,
                ColorFormatter::new(CompactFormatter),
            ))?;
        }
        _ if opts.color => {
            j.serialize(&mut Serializer::with_formatter(
                &mut *w,
                ColorFormatter::new(PrettyFormatter::new()),
            ))?;
        }
        _ if opts.compact => serde_json::to_writer(&mut *w, j)?,
        _ => serde_json::to_writer_pretty(&mut *w, j)?,
    }
    w.write_all(b"\n")?;
    Ok(())
}

/// CSV or TSV: a header row of column names, then one line per row. Values
/// are rendered as in JSON output (null is empty, nested values are JSON).
fn write_delimited(v: &Value, tsv: bool, w: &mut impl Write) -> Result<()> {
    let line = |w: &mut dyn Write, fields: &mut dyn Iterator<Item = String>| -> Result<()> {
        let sep = if tsv { "\t" } else { "," };
        let mut first = true;
        for f in fields {
            if !first {
                w.write_all(sep.as_bytes())?;
            }
            first = false;
            w.write_all(escape_field(&f, tsv).as_bytes())?;
        }
        w.write_all(b"\n")?;
        Ok(())
    };
    match v {
        Value::Table { rows, .. } => {
            let st = rows.as_struct();
            line(w, &mut st.fields().iter().map(|f| f.name().clone()))?;
            for start in (0..rows.len()).step_by(CHUNK) {
                let len = CHUNK.min(rows.len() - start);
                let cols = st
                    .columns()
                    .iter()
                    .map(|c| to_json(&c.slice(start, len)))
                    .collect::<Result<Vec<_>>>()?;
                for i in 0..len {
                    line(w, &mut cols.iter().map(|c| field_text(&c[i])))?;
                }
            }
        }
        Value::Column { array, name, .. } => {
            line(w, &mut std::iter::once(name.clone()))?;
            for start in (0..array.len()).step_by(CHUNK) {
                let len = CHUNK.min(array.len() - start);
                for j in to_json(&array.slice(start, len))? {
                    line(w, &mut std::iter::once(field_text(&j)))?;
                }
            }
        }
        // `keys`, a literal, ...: an object is a header and a row, an array
        // one row, anything else one field.
        Value::Json(J::Object(m)) => {
            line(w, &mut m.keys().cloned())?;
            line(w, &mut m.values().map(field_text))?;
        }
        Value::Json(J::Array(a)) => line(w, &mut a.iter().map(field_text))?,
        Value::Json(j) => line(w, &mut std::iter::once(field_text(j)))?,
        Value::Grouped { .. } => anyhow::bail!(
            "CSV/TSV output needs a table: after group_by, use an object like {{k, n: count}} or map(...)"
        ),
    }
    Ok(())
}

fn field_text(j: &J) -> String {
    match j {
        J::Null => String::new(),
        J::String(s) => s.clone(),
        j => j.to_string(),
    }
}

/// CSV: quote fields containing the separator, quotes or line breaks
/// (RFC 4180). TSV: backslash-escape tabs, line breaks and backslashes, as
/// jq's `@tsv` does.
fn escape_field(f: &str, tsv: bool) -> std::borrow::Cow<'_, str> {
    if tsv {
        if f.contains(['\\', '\t', '\n', '\r']) {
            let mut out = String::with_capacity(f.len() + 2);
            for c in f.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\t' => out.push_str("\\t"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    c => out.push(c),
                }
            }
            return out.into();
        }
    } else if f.contains([',', '"', '\n', '\r']) {
        return format!("\"{}\"", f.replace('"', "\"\"")).into();
    }
    f.into()
}

/// A table or column as a record batch (a column becomes one field named by
/// its label). A table keeps its fields (types, nullability, field metadata)
/// and its schema metadata.
fn to_batch(v: &Value) -> Result<RecordBatch> {
    let (fields, columns, n) = match v {
        Value::Table { rows, .. } => {
            let st = rows.as_struct();
            (st.fields().clone(), st.columns().to_vec(), st.len())
        }
        Value::Column { array, name, field } => (
            Fields::from(vec![crate::eval::column_field(name, array, field.as_ref())]),
            vec![array.clone()],
            array.len(),
        ),
        _ => unreachable!("to_batch needs a table or column"),
    };
    let opts = RecordBatchOptions::new().with_row_count(Some(n));
    Ok(RecordBatch::try_new_with_options(
        Arc::new(Schema::new(fields).with_metadata(v.meta())),
        columns,
        &opts,
    )?)
}

/// Rows per record batch in Arrow output.
const ARROW_BATCH: usize = 64 * 1024;

/// Arrow IPC (stream or file format), keeping the columns' types
/// (dictionaries, timestamps, nested values) and metadata as they are.
fn write_arrow(v: &Value, w: &mut impl Write, file: bool) -> Result<()> {
    let batch = match v {
        Value::Table { .. } | Value::Column { .. } => to_batch(v)?,
        Value::Grouped { .. } => anyhow::bail!(
            "Arrow output needs a table: after group_by, use an object like {{k, n: count}} or map(...)"
        ),
        Value::Json(_) => {
            anyhow::bail!("Arrow output needs a table or a column, not a single JSON value")
        }
    };
    let slices = (0..batch.num_rows())
        .step_by(ARROW_BATCH)
        .map(|start| batch.slice(start, ARROW_BATCH.min(batch.num_rows() - start)));
    if file {
        let mut out = FileWriter::try_new(w, &batch.schema())?;
        for b in slices {
            out.write(&b)?;
        }
        out.finish()?;
    } else {
        let mut out = StreamWriter::try_new(w, &batch.schema())?;
        for b in slices {
            out.write(&b)?;
        }
        out.finish()?;
    }
    Ok(())
}

fn write_table(v: &Value, opts: OutputOptions, w: &mut impl Write) -> Result<()> {
    match v {
        Value::Table { .. } | Value::Column { .. } => {
            writeln!(w, "{}", pretty_format_batches(&[to_batch(v)?])?)?;
        }
        Value::Grouped { rows, groups } => {
            for (i, g) in groups.iter().enumerate() {
                if i > 0 {
                    writeln!(w)?;
                }
                let r = rows.rows().expect("table or column");
                let part = rows.with_rows(take(r.as_ref(), g, None)?);
                write_table(&part, opts, w)?;
            }
        }
        Value::Json(j) => write_json(j, opts, w)?,
    }
    Ok(())
}

fn float_json(f: f64) -> J {
    serde_json::Number::from_f64(f).map_or(J::Null, J::Number)
}

macro_rules! prim {
    ($a:expr, $t:ty, $f:expr) => {
        $a.as_primitive::<$t>()
            .iter()
            .map(|v| v.map($f).unwrap_or(J::Null))
            .collect()
    };
}

/// Convert every element of `a` into a JSON value.
pub fn to_json(a: &ArrayRef) -> Result<Vec<J>> {
    let n = a.len();
    let out: Vec<J> = match a.data_type() {
        DataType::Null => vec![J::Null; n],
        DataType::Boolean => a
            .as_boolean()
            .iter()
            .map(|v| v.map_or(J::Null, J::Bool))
            .collect(),
        DataType::Int8 => prim!(a, Int8Type, J::from),
        DataType::Int16 => prim!(a, Int16Type, J::from),
        DataType::Int32 => prim!(a, Int32Type, J::from),
        DataType::Int64 => prim!(a, Int64Type, J::from),
        DataType::UInt8 => prim!(a, UInt8Type, J::from),
        DataType::UInt16 => prim!(a, UInt16Type, J::from),
        DataType::UInt32 => prim!(a, UInt32Type, J::from),
        DataType::UInt64 => prim!(a, UInt64Type, J::from),
        // Go through the shortest decimal representation so that 0.1f32
        // prints as 0.1 rather than 0.10000000149011612.
        DataType::Float16 => prim!(a, Float16Type, |v| float_json(
            v.to_f32().to_string().parse().unwrap_or(f64::NAN)
        )),
        DataType::Float32 => prim!(a, Float32Type, |v: f32| float_json(
            v.to_string().parse().unwrap_or(f64::NAN)
        )),
        DataType::Float64 => prim!(a, Float64Type, float_json),
        DataType::Utf8 => strs(a.as_string::<i32>().iter()),
        DataType::LargeUtf8 => strs(a.as_string::<i64>().iter()),
        DataType::Utf8View => strs(a.as_string_view().iter()),
        DataType::Decimal32(..)
        | DataType::Decimal64(..)
        | DataType::Decimal128(..)
        | DataType::Decimal256(..) => {
            let f = cast(a.as_ref(), &DataType::Float64)?;
            prim!(f, Float64Type, float_json)
        }
        DataType::List(_) => lists(a.as_list::<i32>())?,
        DataType::LargeList(_) => lists(a.as_list::<i64>())?,
        DataType::FixedSizeList(f, _) | DataType::ListView(f) | DataType::LargeListView(f) => {
            let l = cast(a.as_ref(), &DataType::LargeList(f.clone()))?;
            lists(l.as_list::<i64>())?
        }
        DataType::Struct(fields) => {
            let s = a.as_struct();
            let mut children: Vec<_> = s
                .columns()
                .iter()
                .map(|c| to_json(c).map(Vec::into_iter))
                .collect::<Result<_>>()?;
            (0..n)
                .map(|i| {
                    let mut obj = Map::with_capacity(fields.len());
                    for (f, c) in fields.iter().zip(children.iter_mut()) {
                        obj.insert(f.name().clone(), c.next().unwrap_or(J::Null));
                    }
                    if s.is_null(i) {
                        J::Null
                    } else {
                        J::Object(obj)
                    }
                })
                .collect()
        }
        DataType::Map(..) => {
            let m = a.as_map();
            let keys = to_json(m.keys())?;
            let values = to_json(m.values())?;
            let offsets = m.value_offsets();
            (0..n)
                .map(|i| {
                    if m.is_null(i) {
                        return J::Null;
                    }
                    let range = offsets[i] as usize..offsets[i + 1] as usize;
                    if keys[range.clone()].iter().all(J::is_string) {
                        J::Object(
                            range
                                .map(|j| (keys[j].as_str().unwrap().to_string(), values[j].clone()))
                                .collect(),
                        )
                    } else {
                        J::Array(
                            range
                                .map(|j| {
                                    let mut o = Map::new();
                                    o.insert("key".into(), keys[j].clone());
                                    o.insert("value".into(), values[j].clone());
                                    J::Object(o)
                                })
                                .collect(),
                        )
                    }
                })
                .collect()
        }
        DataType::Dictionary(_, v) => {
            let v = v.as_ref().clone();
            to_json(&cast(a.as_ref(), &v)?)?
        }
        DataType::RunEndEncoded(_, v) => to_json(&cast(a.as_ref(), v.data_type())?)?,
        // Temporal, binary, intervals, ...: use Arrow's display formatting
        // (ISO 8601 for dates and timestamps, hex for binary).
        _ => {
            let opts = FormatOptions::default();
            let fmt = ArrayFormatter::try_new(a.as_ref(), &opts)?;
            (0..n)
                .map(|i| {
                    if a.is_null(i) {
                        J::Null
                    } else {
                        J::String(fmt.value(i).to_string())
                    }
                })
                .collect()
        }
    };
    Ok(out)
}

fn strs<'a>(it: impl Iterator<Item = Option<&'a str>>) -> Vec<J> {
    it.map(|v| v.map_or(J::Null, |s| J::String(s.to_string())))
        .collect()
}

fn lists<O: OffsetSizeTrait>(l: &GenericListArray<O>) -> Result<Vec<J>> {
    // Only convert the referenced slice of the child array.
    let offsets = l.value_offsets();
    let (first, last) = (
        offsets.first().map_or(0, |o| o.as_usize()),
        offsets.last().map_or(0, |o| o.as_usize()),
    );
    let values: Arc<dyn Array> = l.values().slice(first, last - first);
    let mut values = to_json(&values)?.into_iter();
    let mut cursor = first;
    Ok((0..l.len())
        .map(|i| {
            let (start, end) = (offsets[i].as_usize(), offsets[i + 1].as_usize());
            // Offsets are monotonic, so skip any gap and take this row's run.
            for _ in cursor..start {
                values.next();
            }
            let items: Vec<J> = values.by_ref().take(end - start).collect();
            cursor = end;
            if l.is_null(i) {
                J::Null
            } else {
                J::Array(items)
            }
        })
        .collect())
}
