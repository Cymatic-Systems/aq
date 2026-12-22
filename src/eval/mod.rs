//! Pipeline evaluation.
//!
//! The value flowing through a pipeline is a [`Value`]: a table of rows, a
//! column of values, a grouped table, or a plain JSON value. Table-level
//! operations (`select`, `sort_by`, `group_by`, ...) are handled here; all
//! row-wise expressions are delegated to the vectorized evaluator in
//! [`expr`].

pub mod agg;
pub mod expr;
mod metadata;

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Int64Array, Int64Builder, MapBuilder, RecordBatch,
    StringArray, StringBuilder, StructArray, UInt32Array,
};
use arrow::compute::{concat, filter, take};
use arrow::datatypes::{DataType, Field, FieldRef, Fields};

use crate::ast::{Expr, Lit, keeps_name};
use agg::{contains_agg, eval_agg, eval_rowwise, group_indices, sort_indices};
use expr::{const_int, const_value, list_explode, truthy};

/// Schema-level metadata of a table (Arrow `Schema::metadata`). It follows
/// the table through every operation that keeps it a table.
pub type Meta = arrow::datatypes::Metadata;

/// The value flowing through a pipeline.
#[derive(Debug, Clone)]
pub enum Value {
    /// A table: one row per element of the struct array.
    Table { rows: ArrayRef, meta: Meta },
    /// A stream of plain values (e.g. the result of `.name`). `field` is the
    /// input field it reads (`.name`, `.address.city`, possibly converted by
    /// `cast` or `rename`), whose metadata and nullability it keeps; computed
    /// values have none.
    Column {
        array: ArrayRef,
        name: String,
        field: Option<FieldRef>,
    },
    /// The result of `group_by`: `rows` (a Table or Column) split into groups.
    Grouped {
        rows: Box<Value>,
        groups: Vec<UInt32Array>,
    },
    /// A JSON value (from literals, `keys`, out-of-range indexing, ...).
    Json(serde_json::Value),
}

impl Value {
    pub fn from_batch(batch: RecordBatch) -> Value {
        let meta = batch.schema().metadata().clone();
        // A column of Arrow's Null type has no validity buffer, so writers
        // can mark it non-nullable although every value is null. Arrow then
        // refuses to rebuild a struct with it (`{nul}`, `rename`), so say it
        // is nullable from the start.
        let fields: Fields = batch
            .schema()
            .fields()
            .iter()
            .zip(batch.columns())
            .map(|(f, c)| {
                if !f.is_nullable() && c.logical_null_count() > 0 {
                    Arc::new(f.as_ref().clone().with_nullable(true))
                } else {
                    f.clone()
                }
            })
            .collect();
        let rows = StructArray::try_new_with_length(
            fields,
            batch.columns().to_vec(),
            None,
            batch.num_rows(),
        )
        .expect("the batch's own columns fit its fields");
        Value::Table {
            rows: Arc::new(rows),
            meta,
        }
    }

    /// The schema metadata of a table; empty for other values.
    pub fn meta(&self) -> Meta {
        match self {
            Value::Table { meta, .. } => meta.clone(),
            Value::Grouped { rows, .. } => rows.meta(),
            _ => Meta::default(),
        }
    }

    /// The row array of a Table or Column.
    pub fn rows(&self) -> Option<&ArrayRef> {
        match self {
            Value::Table { rows: a, .. } | Value::Column { array: a, .. } => Some(a),
            _ => None,
        }
    }

    fn is_table(&self) -> bool {
        matches!(self, Value::Table { .. })
    }

    /// Same kind of value (Table/Column) with different rows.
    pub fn with_rows(&self, rows: ArrayRef) -> Value {
        match self {
            Value::Column { name, field, .. } => Value::Column {
                array: rows,
                name: name.clone(),
                field: field.clone(),
            },
            _ => Value::Table {
                rows,
                meta: self.meta(),
            },
        }
    }
}

/// Names of functions that operate on a whole table / stream of rows.
const TABLE_OPS: &[&str] = &[
    "select",
    "map",
    "sort_by",
    "sort",
    "group_by",
    "unique_by",
    "unique",
    "min_by",
    "max_by",
    "head",
    "limit",
    "tail",
    "reverse",
    "first",
    "last",
    "keys",
    "keys_unsorted",
    "columns",
    "schema",
    "describe",
];

pub fn is_table_op(name: &str) -> bool {
    TABLE_OPS.contains(&name) || metadata::is_metadata_op(name)
}

/// The field of a column in Arrow output: named by its label, with the
/// metadata (and nullability) of the input field it reads, if any.
pub fn column_field(name: &str, array: &ArrayRef, source: Option<&FieldRef>) -> Field {
    match source {
        Some(f) => Field::new(
            name,
            array.data_type().clone(),
            f.is_nullable() || array.logical_null_count() > 0,
        )
        .with_metadata(f.metadata().clone()),
        None => Field::new(name, array.data_type().clone(), true),
    }
}

/// Evaluate a filter against an input value.
pub fn eval(e: &Expr, input: Value) -> Result<Value> {
    eval_value(e, input, false)
}

/// `force_agg`: evaluate row-wise expressions in aggregate mode (one result
/// per input). Used inside groups.
fn eval_value(e: &Expr, input: Value, force_agg: bool) -> Result<Value> {
    match input {
        Value::Json(j) => eval_json(e, j, force_agg),
        Value::Grouped { rows, groups } => eval_grouped(e, *rows, groups),
        rows => eval_rows(e, rows, force_agg),
    }
}

fn eval_rows(e: &Expr, v: Value, force_agg: bool) -> Result<Value> {
    let rows = v.rows().expect("table or column").clone();
    let is_table = v.is_table();
    match e {
        Expr::Identity => Ok(v),
        Expr::Pipe(a, b) => {
            let mid = eval_value(a, v, force_agg)?;
            eval_value(b, mid, force_agg)
        }
        Expr::Literal(l) => Ok(Value::Json(lit_json(l))),
        Expr::Iterate(base) if matches!(base.as_ref(), Expr::Identity) => {
            if is_table {
                // A table already is a stream of rows.
                Ok(v)
            } else {
                // The elements are not the list column: no field.
                Ok(Value::Column {
                    array: list_explode(&rows)?,
                    name: e.label(),
                    field: None,
                })
            }
        }
        Expr::Index(base, idx) if matches!(base.as_ref(), Expr::Identity) => {
            match const_value(idx)? {
                Lit::Int(i) => Ok(nth_row(&v, &rows, i)),
                Lit::Str(_) => eval_rowwise_value(e, v, force_agg),
                _ => bail!("index must be an integer literal"),
            }
        }
        Expr::Slice(base, from, to) if matches!(base.as_ref(), Expr::Identity) => {
            let n = rows.len() as i64;
            let resolve = |x: &Option<Box<Expr>>, default: i64| -> Result<usize> {
                let i = match x {
                    Some(x) => const_int(x)?,
                    None => default,
                };
                let i = if i < 0 { n + i } else { i };
                Ok(i.clamp(0, n) as usize)
            };
            let from = resolve(from, 0)?;
            let to = resolve(to, n)?.max(from);
            Ok(v.with_rows(rows.slice(from, to - from)))
        }
        Expr::Call(name, args) if metadata::is_metadata_op(name) => {
            metadata::metadata_op(name, args, v)
        }
        Expr::Call(name, args) if is_table_op(name) => table_op(name, args, v, force_agg),
        // `cast({col: "Type"})` and `rename(...)` change a table's columns in
        // place: the result is still the table, with its schema metadata.
        Expr::Call(name, args) if is_table && changes_columns(name, args) => {
            Ok(v.with_rows(eval_rowwise(e, &rows, true)?))
        }
        Expr::Call(name, args) if name == "length" && args.is_empty() && is_table => {
            Ok(scalar_column(rows.len() as i64, "length"))
        }
        Expr::Comma(..) => {
            bail!("`,` (multiple outputs) is only supported inside sort_by/group_by/unique_by")
        }
        _ => eval_rowwise_value(e, v, force_agg),
    }
}

/// Calls that change the columns of a table (the fields of an object) and
/// keep the rest of it.
fn changes_columns(name: &str, args: &[Expr]) -> bool {
    match name {
        "rename" => true,
        "cast" | "try_cast" => matches!(args, [Expr::Object(_)]),
        _ => false,
    }
}

/// Evaluate a row-wise expression, in aggregate mode when it contains
/// aggregates (or `force_agg`).
fn eval_rowwise_value(e: &Expr, v: Value, force_agg: bool) -> Result<Value> {
    let rows = v.rows().expect("table or column");
    let is_table = v.is_table();
    let out = if force_agg || contains_agg(e, is_table) {
        eval_agg(e, rows, is_table)?
    } else {
        eval_rowwise(e, rows, is_table)?
    };
    match (e, &v) {
        // A converted column keeps its name and field.
        (Expr::Call(n, _), Value::Column { name, field, .. }) if keeps_name(n) => {
            Ok(Value::Column {
                array: out,
                name: name.clone(),
                field: field.clone(),
            })
        }
        _ => Ok(wrap_result(e, out, &v)),
    }
}

/// The result of row-wise `e` on `input`: an object expression makes a table
/// (keeping the input's schema metadata); anything else a column, which
/// keeps the field it reads, if any.
fn wrap_result(e: &Expr, out: ArrayRef, input: &Value) -> Value {
    if matches!(e, Expr::Object(_)) {
        Value::Table {
            rows: out,
            meta: input.meta(),
        }
    } else {
        Value::Column {
            array: out,
            name: e.label(),
            field: input
                .rows()
                .and_then(|r| expr::source_field(e, r.data_type())),
        }
    }
}

fn scalar_column(n: i64, name: &str) -> Value {
    Value::Column {
        array: Arc::new(Int64Array::from(vec![n])),
        name: name.to_string(),
        field: None,
    }
}

fn nth_row(v: &Value, rows: &ArrayRef, i: i64) -> Value {
    let n = rows.len() as i64;
    let k = if i < 0 { n + i } else { i };
    if (0..n).contains(&k) {
        v.with_rows(rows.slice(k as usize, 1))
    } else {
        Value::Json(serde_json::Value::Null)
    }
}

fn lit_json(l: &Lit) -> serde_json::Value {
    match l {
        Lit::Null => serde_json::Value::Null,
        Lit::Bool(b) => (*b).into(),
        Lit::Int(i) => (*i).into(),
        Lit::Float(f) => serde_json::Number::from_f64(*f)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        Lit::Str(s) => s.clone().into(),
    }
}

fn arity(name: &str, args: &[Expr], allowed: &[usize]) -> Result<()> {
    ensure!(
        allowed.contains(&args.len()),
        "`{name}` takes {} argument(s), got {}",
        allowed
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(" or "),
        args.len()
    );
    Ok(())
}

/// Evaluate sort/group keys (`.a, .b`) for every row.
fn eval_keys(arg: &Expr, rows: &ArrayRef, is_table: bool) -> Result<Vec<ArrayRef>> {
    arg.flatten_comma()
        .into_iter()
        .map(|k| eval_rowwise(k, rows, is_table))
        .collect()
}

fn sort_direction(arg: Option<&Expr>) -> Result<bool> {
    match arg {
        None => Ok(false),
        Some(Expr::Call(n, a)) if a.is_empty() && n == "desc" => Ok(true),
        Some(Expr::Call(n, a)) if a.is_empty() && n == "asc" => Ok(false),
        Some(Expr::Literal(Lit::Str(s))) if s == "desc" => Ok(true),
        Some(Expr::Literal(Lit::Str(s))) if s == "asc" => Ok(false),
        Some(_) => bail!("sort direction must be `asc` or `desc`"),
    }
}

fn take_rows(v: &Value, rows: &ArrayRef, idx: &UInt32Array) -> Result<Value> {
    Ok(v.with_rows(take(rows.as_ref(), idx, None)?))
}

fn table_op(name: &str, args: &[Expr], v: Value, force_agg: bool) -> Result<Value> {
    let rows = v.rows().expect("table or column").clone();
    let is_table = v.is_table();
    let n = rows.len();
    match name {
        "select" => {
            arity(name, args, &[1])?;
            let pred = eval_rowwise(&args[0], &rows, is_table)?;
            let mask = truthy(&pred)?;
            Ok(v.with_rows(filter(rows.as_ref(), &mask)?))
        }
        "map" => {
            arity(name, args, &[1])?;
            eval_map(&args[0], v)
        }
        "sort_by" | "sort" => {
            let (key, dir) = if name == "sort" {
                arity(name, args, &[0, 1])?;
                (&Expr::Identity, args.first())
            } else {
                arity(name, args, &[1, 2])?;
                (&args[0], args.get(1))
            };
            let desc = sort_direction(dir)?;
            let keys = eval_keys(key, &rows, is_table)?;
            take_rows(&v, &rows, &sort_indices(&keys, desc)?)
        }
        "group_by" => {
            arity(name, args, &[1])?;
            let keys = eval_keys(&args[0], &rows, is_table)?;
            let groups = group_indices(&keys)?;
            Ok(Value::Grouped {
                rows: Box::new(v),
                groups,
            })
        }
        "unique_by" | "unique" => {
            let key = if name == "unique" {
                arity(name, args, &[0])?;
                &Expr::Identity
            } else {
                arity(name, args, &[1])?;
                &args[0]
            };
            let keys = eval_keys(key, &rows, is_table)?;
            let firsts: UInt32Array = group_indices(&keys)?
                .iter()
                .map(|g| g.value(0))
                .collect::<Vec<_>>()
                .into();
            take_rows(&v, &rows, &firsts)
        }
        "min_by" | "max_by" => {
            // As in jq: the first row with the smallest key, or the last row
            // with the largest (null is the smallest value).
            arity(name, args, &[1])?;
            if n == 0 {
                return Ok(Value::Json(serde_json::Value::Null));
            }
            let keys = eval_keys(&args[0], &rows, is_table)?;
            let order = sort_indices(&keys, false)?;
            let i = order.value(if name == "min_by" { 0 } else { n - 1 });
            Ok(v.with_rows(rows.slice(i as usize, 1)))
        }
        "head" | "limit" => {
            arity(name, args, &[if name == "head" { 0 } else { 1 }, 1, 2])?;
            let k = match args.first() {
                Some(a) => count_arg(name, a)?,
                None => 10,
            };
            let v = match args.get(1) {
                Some(f) => eval_value(f, v, force_agg)?,
                None => v,
            };
            match v.rows() {
                Some(rows) => Ok(v.with_rows(rows.slice(0, k.min(rows.len())))),
                None => eval_value(&Expr::Call(name.into(), args[..1].to_vec()), v, force_agg),
            }
        }
        "tail" => {
            arity(name, args, &[1])?;
            let k = count_arg(name, &args[0])?.min(n);
            Ok(v.with_rows(rows.slice(n - k, k)))
        }
        "reverse" => {
            arity(name, args, &[0])?;
            let idx: UInt32Array = (0..n as u32).rev().collect::<Vec<_>>().into();
            take_rows(&v, &rows, &idx)
        }
        "first" | "last" => {
            arity(name, args, &[0, 1])?;
            let v = match args.first() {
                Some(f) => eval_value(f, v, force_agg)?,
                None => v,
            };
            let i = if name == "first" { 0 } else { -1 };
            match v.rows() {
                Some(rows) => Ok(nth_row(&v, &rows.clone(), i)),
                None => eval_value(&Expr::Call(name.into(), vec![]), v, force_agg),
            }
        }
        "keys" | "keys_unsorted" | "columns" => {
            arity(name, args, &[0])?;
            let DataType::Struct(fields) = rows.data_type() else {
                bail!(
                    "`{name}` requires a table, got a column of type {}",
                    rows.data_type()
                );
            };
            let mut names: Vec<String> = fields.iter().map(|f| f.name().clone()).collect();
            if name == "keys" {
                names.sort();
            }
            Ok(Value::Json(names.into()))
        }
        "schema" => {
            arity(name, args, &[0])?;
            let fields: Vec<_> = match (rows.data_type(), &v) {
                (DataType::Struct(fields), _) => fields.iter().cloned().collect(),
                (_, Value::Column { name, field, .. }) => {
                    vec![Arc::new(column_field(name, &rows, field.as_ref()))]
                }
                (dt, _) => vec![Arc::new(Field::new("value", dt.clone(), true))],
            };
            let names: StringArray = fields.iter().map(|f| Some(f.name().as_str())).collect();
            let types: StringArray = fields
                .iter()
                .map(|f| Some(f.data_type().to_string()))
                .collect();
            let nullable: BooleanArray = fields.iter().map(|f| Some(f.is_nullable())).collect();
            let mut metadata = MapBuilder::new(None, StringBuilder::new(), StringBuilder::new());
            for f in &fields {
                for (k, v) in f.metadata() {
                    metadata.keys().append_value(k);
                    metadata.values().append_value(v);
                }
                metadata.append(true)?;
            }
            let batch = RecordBatch::try_from_iter([
                ("name", Arc::new(names) as ArrayRef),
                ("type", Arc::new(types) as ArrayRef),
                ("nullable", Arc::new(nullable) as ArrayRef),
                ("metadata", Arc::new(metadata.finish()) as ArrayRef),
            ])?;
            Ok(Value::from_batch(batch))
        }
        "describe" => {
            arity(name, args, &[0])?;
            describe(&v)
        }
        _ => unreachable!("not a table op: {name}"),
    }
}

/// `describe`: one row per column (or one for a column), with its type, how
/// many values it has and how many are null, and its smallest and largest
/// value as text (as `tostring` gives it; nested values as JSON). Values are
/// ordered as `sort` orders them; a column whose values cannot be ordered
/// (maps, unions) has null `min` and `max`.
fn describe(v: &Value) -> Result<Value> {
    let rows = v.rows().expect("table or column");
    let columns: Vec<(String, ArrayRef)> = match (rows.data_type(), v) {
        (DataType::Struct(fields), Value::Table { .. }) => fields
            .iter()
            .zip(rows.as_struct().columns())
            .map(|(f, c)| (f.name().clone(), c.clone()))
            .collect(),
        (_, Value::Column { name, .. }) => vec![(name.clone(), rows.clone())],
        _ => unreachable!("describe needs a table or column"),
    };
    let mut names = StringBuilder::new();
    let mut types = StringBuilder::new();
    let mut counts = Int64Builder::new();
    let mut nulls = Int64Builder::new();
    let mut mins = StringBuilder::new();
    let mut maxs = StringBuilder::new();
    for (name, col) in &columns {
        let null_count = if col.data_type() == &DataType::Null {
            col.len()
        } else {
            col.logical_null_count()
        };
        names.append_value(name);
        types.append_value(col.data_type().to_string());
        counts.append_value((col.len() - null_count) as i64);
        nulls.append_value(null_count as i64);
        for (max, out) in [(false, &mut mins), (true, &mut maxs)] {
            match agg::extreme(col, max).ok().flatten() {
                Some(value) => {
                    let text = expr::tostring(&value)?;
                    out.append_option(text.as_string::<i32>().iter().next().flatten());
                }
                None => out.append_null(),
            }
        }
    }
    let batch = RecordBatch::try_from_iter([
        ("name", Arc::new(names.finish()) as ArrayRef),
        ("type", Arc::new(types.finish()) as ArrayRef),
        ("count", Arc::new(counts.finish()) as ArrayRef),
        ("nulls", Arc::new(nulls.finish()) as ArrayRef),
        ("min", Arc::new(mins.finish()) as ArrayRef),
        ("max", Arc::new(maxs.finish()) as ArrayRef),
    ])?;
    Ok(Value::from_batch(batch))
}

fn count_arg(name: &str, e: &Expr) -> Result<usize> {
    let k = const_int(e).with_context(|| format!("argument of `{name}`"))?;
    ensure!(k >= 0, "`{name}` expects a non-negative count, got {k}");
    Ok(k as usize)
}

/// `map(f)`: apply `f` to every row. Aggregates inside `f` are broadcast
/// rather than collapsing the table to one row.
fn eval_map(f: &Expr, v: Value) -> Result<Value> {
    match f {
        Expr::Identity => Ok(v),
        Expr::Pipe(a, b) => {
            let mid = eval_map(a, v)?;
            if mid.rows().is_some() {
                eval_map(b, mid)
            } else {
                eval(b, mid)
            }
        }
        Expr::Call(name, _) if name == "select" => eval(f, v),
        _ => {
            let rows = v.rows().expect("table or column");
            let out = eval_rowwise(f, rows, v.is_table())?;
            Ok(wrap_result(f, out, &v))
        }
    }
}

/// Operations on the output of `group_by`. Mirrors jq's array-of-arrays
/// semantics: `length` counts groups, `map(f)` / `{...}` produce one result
/// per group, `select(f)` filters groups.
fn eval_grouped(e: &Expr, rows: Value, groups: Vec<UInt32Array>) -> Result<Value> {
    let regroup = |groups: Vec<UInt32Array>| Value::Grouped {
        rows: Box::new(rows.clone()),
        groups,
    };
    let group_value = |g: &UInt32Array| -> Result<Value> {
        let r = rows.rows().expect("table or column");
        Ok(rows.with_rows(take(r.as_ref(), g, None)?))
    };
    match e {
        Expr::Identity | Expr::Iterate(_) => Ok(regroup(groups)),
        Expr::Pipe(a, b) => {
            let mid = eval_grouped(a, rows, groups)?;
            eval(b, mid)
        }
        Expr::Literal(l) => Ok(Value::Json(lit_json(l))),
        Expr::Call(name, args) if name == "length" && args.is_empty() => {
            Ok(scalar_column(groups.len() as i64, "length"))
        }
        Expr::Call(name, args) if name == "map" && args.len() == 1 => {
            per_group(&args[0], &groups, group_value)
        }
        // Metadata belongs to the grouped table, and changing it keeps the groups.
        Expr::Call(name, args) if metadata::is_metadata_op(name) => {
            let out = metadata::metadata_op(name, args, rows)?;
            Ok(match out {
                Value::Json(_) => out,
                out => Value::Grouped {
                    rows: Box::new(out),
                    groups,
                },
            })
        }
        // Changing columns keeps every row where it was, so the groups stay.
        Expr::Call(name, args) if rows.is_table() && changes_columns(name, args) => {
            Ok(Value::Grouped {
                rows: Box::new(eval_rows(e, rows, false)?),
                groups,
            })
        }
        Expr::Call(name, args) if name == "select" && args.len() == 1 => {
            let mut keep = Vec::new();
            for g in groups {
                let r = eval_value(&args[0], group_value(&g)?, true)?;
                let r = r
                    .rows()
                    .context("`select` condition on a group must produce a value")?;
                if r.len() == 1 && truthy(r)?.value(0) {
                    keep.push(g);
                }
            }
            Ok(regroup(keep))
        }
        Expr::Call(name, args) if matches!(name.as_str(), "head" | "limit") && args.len() <= 1 => {
            let k = match args.first() {
                Some(a) => count_arg(name, a)?,
                None => 10,
            };
            Ok(regroup(groups.into_iter().take(k).collect()))
        }
        Expr::Call(name, args) if name == "tail" && args.len() == 1 => {
            let k = count_arg(name, &args[0])?;
            let skip = groups.len().saturating_sub(k);
            Ok(regroup(groups.into_iter().skip(skip).collect()))
        }
        Expr::Call(name, args) if name == "reverse" && args.is_empty() => {
            Ok(regroup(groups.into_iter().rev().collect()))
        }
        Expr::Call(name, args) if matches!(name.as_str(), "first" | "last") && args.is_empty() => {
            let g = if name == "first" {
                groups.first()
            } else {
                groups.last()
            };
            match g {
                Some(g) => group_value(g),
                None => Ok(Value::Json(serde_json::Value::Null)),
            }
        }
        Expr::Index(base, idx) if matches!(base.as_ref(), Expr::Identity) => {
            let i = const_int(idx)?;
            let n = groups.len() as i64;
            let k = if i < 0 { n + i } else { i };
            if (0..n).contains(&k) {
                group_value(&groups[k as usize])
            } else {
                Ok(Value::Json(serde_json::Value::Null))
            }
        }
        Expr::Call(name, _) if is_table_op(name) => {
            bail!(
                "`{name}` is not supported after `group_by` (use `map(...)` to apply it to each group)"
            )
        }
        _ => per_group(e, &groups, group_value),
    }
}

/// Apply `f` to each group in aggregate mode and concatenate the results.
fn per_group(
    f: &Expr,
    groups: &[UInt32Array],
    group_value: impl Fn(&UInt32Array) -> Result<Value>,
) -> Result<Value> {
    let mut outs: Vec<ArrayRef> = Vec::with_capacity(groups.len());
    let mut kind: Option<Value> = None;
    for g in groups {
        let r = eval_value(f, group_value(g)?, true)?;
        let Some(arr) = r.rows() else {
            bail!("the expression applied to each group must produce table or column values");
        };
        if let Some(k) = &kind {
            ensure!(
                k.is_table() == r.is_table(),
                "groups produced different kinds of results"
            );
        }
        outs.push(arr.clone());
        kind.get_or_insert(r);
    }
    let Some(kind) = kind else {
        let empty = Value::Column {
            array: Arc::new(arrow::array::NullArray::new(0)),
            name: "value".into(),
            field: None,
        };
        return Ok(wrap_result(f, empty.rows().unwrap().clone(), &empty));
    };
    let refs: Vec<&dyn Array> = outs.iter().map(|a| a.as_ref()).collect();
    let all = concat(&refs).context("groups produced results of different types")?;
    Ok(kind.with_rows(all))
}

/// Minimal evaluation over JSON values (results of `keys`, literals, ...).
fn eval_json(e: &Expr, j: serde_json::Value, force_agg: bool) -> Result<Value> {
    use serde_json::Value as J;
    match e {
        Expr::Identity => Ok(Value::Json(j)),
        Expr::Pipe(a, b) => {
            let mid = eval_json(a, j, force_agg)?;
            eval_value(b, mid, force_agg)
        }
        Expr::Literal(l) => Ok(Value::Json(lit_json(l))),
        Expr::Call(name, args) if name == "length" && args.is_empty() => {
            Ok(Value::Json(match &j {
                J::Null => 0.into(),
                J::Array(a) => a.len().into(),
                J::Object(o) => o.len().into(),
                J::String(s) => s.chars().count().into(),
                J::Number(n) => n
                    .as_i64()
                    .map(|i| J::from(i.abs()))
                    .unwrap_or_else(|| n.as_f64().map(f64::abs).into()),
                J::Bool(_) => bail!("boolean has no length"),
            }))
        }
        Expr::Call(name, _) if metadata::is_metadata_op(name) => {
            bail!("`{name}` needs a table or a column, not a JSON value")
        }
        Expr::Iterate(base) if matches!(base.as_ref(), Expr::Identity) => match j {
            J::Array(items) if items.iter().all(|x| x.is_string() || x.is_null()) => {
                let arr: StringArray = items.iter().map(|x| x.as_str()).collect();
                Ok(Value::Column {
                    array: Arc::new(arr),
                    name: "value".into(),
                    field: None,
                })
            }
            _ => bail!("`.[]` is only supported on arrays of strings here"),
        },
        Expr::Field(..) | Expr::Index(..) => Ok(Value::Json(json_path(e, &j)?)),
        _ => {
            // Treat JSON scalars as a one-row column so ordinary expressions work.
            let arr: ArrayRef = match &j {
                J::Null => Arc::new(arrow::array::NullArray::new(1)),
                J::Bool(b) => Arc::new(BooleanArray::from(vec![*b])),
                J::Number(n) if n.is_i64() => Arc::new(Int64Array::from(vec![n.as_i64()])),
                J::Number(n) => Arc::new(arrow::array::Float64Array::from(vec![n.as_f64()])),
                J::String(s) => Arc::new(StringArray::from(vec![s.as_str()])),
                _ => match e {
                    Expr::Call(name, _) if is_table_op(name) => {
                        bail!("`{name}` needs a table or a column, not a JSON array or object")
                    }
                    _ => bail!("this operation is not supported on JSON arrays/objects"),
                },
            };
            eval_rows(
                e,
                Value::Column {
                    array: arr,
                    name: "value".into(),
                    field: None,
                },
                force_agg,
            )
        }
    }
}

fn json_path(e: &Expr, j: &serde_json::Value) -> Result<serde_json::Value> {
    use serde_json::Value as J;
    Ok(match e {
        Expr::Identity => j.clone(),
        Expr::Field(base, name) => match json_path(base, j)? {
            J::Object(o) => o.get(name).cloned().unwrap_or(J::Null),
            J::Null => J::Null,
            other => bail!("cannot get field {name:?} of {other}"),
        },
        Expr::Index(base, idx) => match json_path(base, j)? {
            J::Array(a) => {
                let i = const_int(idx)?;
                let k = if i < 0 { a.len() as i64 + i } else { i };
                usize::try_from(k)
                    .ok()
                    .and_then(|k| a.get(k).cloned())
                    .unwrap_or(J::Null)
            }
            J::Null => J::Null,
            other => bail!("cannot index {other} with a number"),
        },
        _ => bail!("unsupported expression on a JSON value"),
    })
}

#[cfg(test)]
mod tests;
