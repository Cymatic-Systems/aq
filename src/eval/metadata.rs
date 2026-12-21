//! Schema and field metadata: showing, setting and removing it.
//!
//! A table's own metadata is its schema metadata; a column's is the field
//! metadata of the input field it reads. `metadata`, `set_metadata` and
//! `clear_metadata` work on whichever the value is. The `*_field_metadata`
//! functions work on the fields (columns) of a table, or of a column of
//! objects.

use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use arrow::array::{Array, AsArray, StructArray};
use arrow::datatypes::{DataType, Field, Fields};
use serde_json::{Map, Value as J};

use super::{Meta, Value, arity, column_field};
use crate::ast::{Expr, Lit};
use crate::eval::expr::const_value;

pub const METADATA_OPS: &[&str] = &[
    "metadata",
    "set_metadata",
    "clear_metadata",
    "field_metadata",
    "set_field_metadata",
    "clear_field_metadata",
];

pub fn is_metadata_op(name: &str) -> bool {
    METADATA_OPS.contains(&name)
}

/// Changes to one set of metadata: `Some(value)` sets a key, `None` removes it.
type Changes = Vec<(String, Option<String>)>;

pub fn metadata_op(name: &str, args: &[Expr], v: Value) -> Result<Value> {
    ensure!(
        matches!(v, Value::Table { .. } | Value::Column { .. }),
        "`{name}` needs a table or a column"
    );
    match name {
        "metadata" => {
            arity(name, args, &[0])?;
            Ok(Value::Json(meta_json(&own_meta(&v))))
        }
        "set_metadata" => {
            arity(name, args, &[1])?;
            let changes = changes(name, &args[0])?;
            let meta = apply(own_meta(&v), &changes);
            Ok(with_own_meta(v, meta))
        }
        "clear_metadata" => {
            arity(name, args, &[0])?;
            Ok(with_own_meta(v, Meta::default()))
        }
        "field_metadata" => {
            arity(name, args, &[0])?;
            let fields = struct_fields(name, &v)?;
            Ok(Value::Json(J::Object(
                fields
                    .iter()
                    .map(|f| (f.name().clone(), meta_json(f.metadata())))
                    .collect(),
            )))
        }
        "set_field_metadata" => {
            arity(name, args, &[1])?;
            let Expr::Object(spec) = &args[0] else {
                bail!(
                    "`{name}` takes an object of columns, e.g. `{name}({{score: {{unit: \"points\"}}}})`"
                );
            };
            let fields = struct_fields(name, &v)?;
            let mut spec_changes: Vec<(&str, Option<Changes>)> = Vec::new();
            for (col, e) in spec {
                if fields.find(col).is_none() {
                    let names: Vec<&str> = fields.iter().map(|f| f.name().as_str()).collect();
                    bail!(
                        "`{name}`: no column named {col:?} (available: {})",
                        names.join(", ")
                    );
                }
                let c = match e {
                    Expr::Literal(Lit::Null) => None,
                    e => Some(changes(name, e).map_err(|err| {
                        anyhow::anyhow!(
                            "{err} (for column {col:?}; `{col}: null` removes all its metadata)"
                        )
                    })?),
                };
                spec_changes.push((col, c));
            }
            with_field_meta(v, |f| {
                match spec_changes.iter().find(|(c, _)| *c == f.name()) {
                    None => f.metadata().clone(),
                    Some((_, None)) => Meta::default(),
                    Some((_, Some(c))) => apply(f.metadata().clone(), c),
                }
            })
        }
        "clear_field_metadata" => {
            arity(name, args, &[0])?;
            struct_fields(name, &v)?;
            with_field_meta(v, |_| Meta::default())
        }
        _ => unreachable!("not a metadata op: {name}"),
    }
}

/// The metadata that belongs to `v` itself: a table's schema metadata, or
/// the field metadata of the input field a column reads.
fn own_meta(v: &Value) -> Meta {
    match v {
        Value::Column { field, .. } => field
            .as_ref()
            .map(|f| f.metadata().clone())
            .unwrap_or_default(),
        v => v.meta(),
    }
}

fn with_own_meta(v: Value, meta: Meta) -> Value {
    match v {
        Value::Table { rows, .. } => Value::Table { rows, meta },
        Value::Column { array, name, field } => {
            let f = column_field(&name, &array, field.as_ref()).with_metadata(meta);
            Value::Column {
                array,
                name,
                field: Some(Arc::new(f)),
            }
        }
        v => v,
    }
}

/// The fields of a table, or of a column of objects.
fn struct_fields(name: &str, v: &Value) -> Result<Fields> {
    let rows = v.rows().expect("table or column");
    match rows.data_type() {
        DataType::Struct(fields) => Ok(fields.clone()),
        dt => bail!("`{name}` needs a table or a column of objects, got a column of type {dt}"),
    }
}

/// `v` with the metadata of each of its fields replaced by `f(field)`.
fn with_field_meta(v: Value, f: impl Fn(&Field) -> Meta) -> Result<Value> {
    let rows = v.rows().expect("table or column").clone();
    let s = rows.as_struct();
    let fields: Fields = s
        .fields()
        .iter()
        .map(|field| Arc::new(field.as_ref().clone().with_metadata(f(field))))
        .collect();
    let out = StructArray::try_new(fields, s.columns().to_vec(), s.nulls().cloned())?;
    Ok(v.with_rows(Arc::new(out) as Arc<dyn Array>))
}

/// Parse `{key: "value", other: null}`. Numbers and booleans are stored as
/// their text, since Arrow metadata values are strings.
fn changes(name: &str, e: &Expr) -> Result<Changes> {
    let Expr::Object(pairs) = e else {
        bail!(
            "`{name}` takes an object of keys and string values, e.g. `{{source: \"sensor 3\", draft: null}}`"
        );
    };
    pairs
        .iter()
        .map(|(k, e)| {
            let value = match const_value(e) {
                Ok(Lit::Str(s)) => Some(s),
                Ok(Lit::Int(i)) => Some(i.to_string()),
                Ok(Lit::Float(f)) => Some(f.to_string()),
                Ok(Lit::Bool(b)) => Some(b.to_string()),
                Ok(Lit::Null) => None,
                Err(_) => bail!(
                    "`{name}`: the value of {k:?} must be a literal string, number or boolean, or null to remove the key"
                ),
            };
            Ok((k.clone(), value))
        })
        .collect()
}

fn apply(mut meta: Meta, changes: &Changes) -> Meta {
    for (k, v) in changes {
        match v {
            Some(v) => {
                meta.insert(k.as_str(), v.as_str());
            }
            None => {
                meta.remove(k);
            }
        }
    }
    meta
}

fn meta_json(meta: &Meta) -> J {
    J::Object(
        meta.iter()
            .map(|(k, v)| (k.clone(), J::String(v.clone())))
            .collect::<Map<_, _>>(),
    )
}
