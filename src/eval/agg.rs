//! Aggregates, grouping and sorting.
//!
//! Aggregates (`count`, `sum`, ...) are evaluated by *rewriting*: every
//! aggregate call in an expression is computed over the whole input and
//! replaced by an [`Expr::Const`]. The rewritten expression is then evaluated
//! row-wise (aggregates broadcast to every row, e.g. `select(.x > mean(.x))`)
//! or against the first row only (aggregate mode, e.g. `{n: count}` or the
//! per-group objects after `group_by`).

use std::collections::HashSet;
use std::sync::Arc;

use anyhow::{Result, bail};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Float64Array, Int64Array, LargeStringArray,
    PrimitiveArray, StringArray, UInt32Array, downcast_primitive_array, new_null_array,
};
use arrow::compute::kernels::aggregate;
use arrow::compute::{SortOptions, cast, filter, sort_to_indices};
use arrow::datatypes::{ArrowPrimitiveType, DataType, Float64Type, Int64Type};
use arrow::row::{RowConverter, SortField};

use crate::ast::Expr;
use crate::eval::expr::{const_int, eval_col, norm, truthy};

const AGGREGATES: &[&str] = &[
    "count",
    "sum",
    "min",
    "max",
    "mean",
    "avg",
    "count_distinct",
    "any",
    "all",
];

pub fn is_aggregate(name: &str) -> bool {
    AGGREGATES.contains(&name)
}

/// Functions that, when applied directly to a table (`dot_is_table`), refer to
/// the table as a whole rather than to each row.
fn is_table_reference(e: &Expr) -> bool {
    match e {
        Expr::Call(name, args) => {
            args.is_empty() && matches!(name.as_str(), "length" | "first" | "last")
        }
        Expr::Index(base, _) => matches!(base.as_ref(), Expr::Identity),
        _ => false,
    }
}

/// Does `e` contain an aggregate (or a whole-table reference when the current
/// input is a table)?
pub fn contains_agg(e: &Expr, dot_is_table: bool) -> bool {
    let rec = |x: &Expr| contains_agg(x, dot_is_table);
    match e {
        Expr::Call(name, args) => {
            is_aggregate(name) || (dot_is_table && is_table_reference(e)) || args.iter().any(rec)
        }
        Expr::Index(base, idx) => (dot_is_table && is_table_reference(e)) || rec(base) || rec(idx),
        Expr::Pipe(a, b) => {
            rec(a) || contains_agg(b, dot_is_table && matches!(a.as_ref(), Expr::Identity))
        }
        Expr::Field(base, _) | Expr::Iterate(base) | Expr::Neg(base) => rec(base),
        Expr::Slice(base, a, b) => {
            rec(base) || a.as_deref().is_some_and(rec) || b.as_deref().is_some_and(rec)
        }
        Expr::Binary(_, a, b) | Expr::Comma(a, b) => rec(a) || rec(b),
        Expr::Object(fields) => fields.iter().any(|(_, v)| rec(v)),
        Expr::Interp(parts) => parts.iter().any(rec),
        Expr::If(c, t, f) => rec(c) || rec(t) || f.as_deref().is_some_and(rec),
        Expr::Identity | Expr::Literal(_) | Expr::Const(_) => false,
    }
}

/// Replace every aggregate in `e` by its value computed over `dot`.
pub fn rewrite(e: &Expr, dot: &ArrayRef, dot_is_table: bool) -> Result<Expr> {
    if !contains_agg(e, dot_is_table) {
        return Ok(e.clone());
    }
    let rec = |x: &Expr| rewrite(x, dot, dot_is_table);
    let bx = |x: &Expr| rec(x).map(Box::new);
    Ok(match e {
        Expr::Call(name, args) if is_aggregate(name) => {
            Expr::Const(compute_aggregate(name, args, dot)?)
        }
        Expr::Call(name, _) if dot_is_table && is_table_reference(e) => {
            let n = dot.len();
            match name.as_str() {
                "length" => Expr::Const(Arc::new(Int64Array::from(vec![n as i64]))),
                "first" => Expr::Const(row_or_null(dot, 0)),
                _ => Expr::Const(row_or_null(dot, n as i64 - 1)),
            }
        }
        Expr::Index(_, idx) if dot_is_table && is_table_reference(e) => {
            Expr::Const(row_or_null(dot, const_int(idx)?))
        }
        Expr::Call(name, args) => {
            Expr::Call(name.clone(), args.iter().map(rec).collect::<Result<_>>()?)
        }
        Expr::Pipe(a, b) => {
            let a2 = rec(a)?;
            let b_on_table = dot_is_table && matches!(a.as_ref(), Expr::Identity);
            if contains_agg(b, b_on_table) {
                // Aggregates on the right-hand side see the left side's output.
                let lhs = eval_col(&a2, dot)?;
                let n = if lhs.is_scalar() { 1 } else { dot.len() };
                let lhs = lhs.into_array(n)?;
                Expr::Pipe(Box::new(a2), Box::new(rewrite(b, &lhs, b_on_table)?))
            } else {
                Expr::Pipe(Box::new(a2), b.clone())
            }
        }
        Expr::Field(base, name) => Expr::Field(bx(base)?, name.clone()),
        Expr::Index(base, idx) => Expr::Index(bx(base)?, bx(idx)?),
        Expr::Slice(base, a, b) => Expr::Slice(
            bx(base)?,
            a.as_deref().map(bx).transpose()?,
            b.as_deref().map(bx).transpose()?,
        ),
        Expr::Iterate(base) => Expr::Iterate(bx(base)?),
        Expr::Neg(x) => Expr::Neg(bx(x)?),
        Expr::Binary(op, a, b) => Expr::Binary(*op, bx(a)?, bx(b)?),
        Expr::Comma(a, b) => Expr::Comma(bx(a)?, bx(b)?),
        Expr::Object(fields) => Expr::Object(
            fields
                .iter()
                .map(|(k, v)| Ok((k.clone(), rec(v)?)))
                .collect::<Result<_>>()?,
        ),
        Expr::Interp(parts) => Expr::Interp(parts.iter().map(rec).collect::<Result<_>>()?),
        Expr::If(c, t, f) => Expr::If(bx(c)?, bx(t)?, f.as_deref().map(bx).transpose()?),
        Expr::Identity | Expr::Literal(_) | Expr::Const(_) => e.clone(),
    })
}

/// Row `i` (negative counts from the end) as a length-1 array, or a null of
/// the same type when out of range.
fn row_or_null(a: &ArrayRef, i: i64) -> ArrayRef {
    let n = a.len() as i64;
    let k = if i < 0 { n + i } else { i };
    if (0..n).contains(&k) {
        a.slice(k as usize, 1)
    } else {
        new_null_array(a.data_type(), 1)
    }
}

/// Evaluate `e` in aggregate mode over `rows`, producing exactly one value:
/// aggregates see all rows, plain paths see the first row.
pub fn eval_agg(e: &Expr, rows: &ArrayRef, is_table: bool) -> Result<ArrayRef> {
    let e = rewrite(e, rows, is_table)?;
    let first = row_or_null(rows, 0);
    eval_col(&e, &first)?.into_array(1)
}

/// Evaluate `e` once per row of `rows`, with aggregates broadcast.
pub fn eval_rowwise(e: &Expr, rows: &ArrayRef, is_table: bool) -> Result<ArrayRef> {
    let e = rewrite(e, rows, is_table)?;
    eval_col(&e, rows)?.into_array(rows.len())
}

fn compute_aggregate(name: &str, args: &[Expr], dot: &ArrayRef) -> Result<ArrayRef> {
    if args.len() > 1 {
        bail!("`{name}` takes at most one argument, got {}", args.len());
    }
    if name == "count" && args.is_empty() {
        return Ok(Arc::new(Int64Array::from(vec![dot.len() as i64])));
    }
    let col = match args.first() {
        Some(arg) => {
            // Aggregates nested inside aggregate arguments are not supported.
            if contains_agg(arg, false) {
                bail!("aggregates cannot be nested inside `{name}`");
            }
            eval_col(arg, dot)?.into_array(dot.len())?
        }
        None => dot.clone(),
    };
    let col = norm(&col)?;
    let dt = col.data_type().clone();
    Ok(match name {
        "count" => Arc::new(Int64Array::from(vec![
            (col.len() - col.logical_null_count()) as i64,
        ])),
        "count_distinct" => {
            let conv = RowConverter::new(vec![SortField::new(dt)])?;
            let rows = conv.convert_columns(std::slice::from_ref(&col))?;
            let distinct: HashSet<_> = (0..col.len())
                .filter(|&i| col.is_valid(i))
                .map(|i| rows.row(i))
                .collect();
            Arc::new(Int64Array::from(vec![distinct.len() as i64]))
        }
        "sum" => match &dt {
            DataType::Null => Arc::new(Int64Array::from(vec![None])),
            dt if dt.is_integer() => {
                let i = cast(col.as_ref(), &DataType::Int64)?;
                let s = aggregate::sum_checked(i.as_primitive::<Int64Type>())?;
                Arc::new(Int64Array::from(vec![s]))
            }
            dt if dt.is_numeric() => {
                let f = cast(col.as_ref(), &DataType::Float64)?;
                Arc::new(Float64Array::from(vec![aggregate::sum(
                    f.as_primitive::<Float64Type>(),
                )]))
            }
            dt => bail!("cannot sum values of type {dt}"),
        },
        "mean" | "avg" => match &dt {
            DataType::Null => Arc::new(Float64Array::from(vec![None])),
            dt if dt.is_numeric() => {
                let f = cast(col.as_ref(), &DataType::Float64)?;
                let f = f.as_primitive::<Float64Type>();
                let n = f.len() - f.null_count();
                let mean = aggregate::sum(f).filter(|_| n > 0).map(|s| s / n as f64);
                Arc::new(Float64Array::from(vec![mean]))
            }
            dt => bail!("cannot average values of type {dt}"),
        },
        "min" | "max" => match extreme(&col, name == "max")? {
            Some(v) => v,
            None => new_null_array(&dt, 1),
        },
        "any" | "all" => {
            // jq truthiness: null and false are false. `all` of nothing is true.
            let t = truthy(&col)?;
            let hit = if name == "any" {
                t.true_count() > 0
            } else {
                t.true_count() == t.len()
            };
            Arc::new(BooleanArray::from(vec![hit]))
        }
        _ => unreachable!("not an aggregate: {name}"),
    })
}

/// The smallest (or, with `max`, largest) non-null value of `col`, as a
/// one-element array of the same type, or `None` if it has no non-null
/// values. Values are ordered as `sort` orders them. Numbers, temporal values
/// and strings use Arrow's aggregate kernels, dictionaries look only at the
/// values in use, and anything else uses a top-1 sort or, for types Arrow
/// cannot sort (structs), Arrow's row format.
pub fn extreme(col: &ArrayRef, max: bool) -> Result<Option<ArrayRef>> {
    if col.data_type() == &DataType::Null || col.logical_null_count() == col.len() {
        return Ok(None);
    }
    let dt = col.data_type();
    if dt.is_primitive() {
        let out: ArrayRef = downcast_primitive_array!(
            col => primitive_extreme(col, max),
            _ => unreachable!("primitive type {dt}"),
        );
        return Ok(Some(out));
    }
    match dt {
        DataType::Utf8 => {
            let a = col.as_string::<i32>();
            let v = if max {
                aggregate::max_string(a)
            } else {
                aggregate::min_string(a)
            };
            return Ok(Some(Arc::new(StringArray::from(vec![v]))));
        }
        DataType::LargeUtf8 => {
            let a = col.as_string::<i64>();
            let v = if max {
                aggregate::max_string(a)
            } else {
                aggregate::min_string(a)
            };
            return Ok(Some(Arc::new(LargeStringArray::from(vec![v]))));
        }
        DataType::Dictionary(..) => {
            let d = col.as_any_dictionary();
            let mut used = vec![false; d.values().len()];
            for (i, k) in d.normalized_keys().into_iter().enumerate() {
                if d.keys().is_valid(i) {
                    used[k] = true;
                }
            }
            let used = filter(d.values().as_ref(), &BooleanArray::from(used))?;
            return match extreme(&used, max)? {
                Some(v) => Ok(Some(cast(v.as_ref(), dt)?)),
                None => Ok(None),
            };
        }
        _ => {}
    }
    let opts = SortOptions {
        descending: max,
        nulls_first: false,
    };
    let index = if let Ok(idx) = sort_to_indices(col.as_ref(), Some(opts), Some(1)) {
        idx.iter()
            .flatten()
            .map(|i| i as usize)
            .find(|&i| !col.is_null(i))
    } else {
        let converter = RowConverter::new(vec![SortField::new(dt.clone())])
            .map_err(|_| anyhow::anyhow!("cannot order values of type {dt}"))?;
        let rows = converter.convert_columns(std::slice::from_ref(col))?;
        let mut best: Option<usize> = None;
        for i in (0..col.len()).filter(|&i| !col.is_null(i)) {
            let better = match best {
                None => true,
                Some(b) if max => rows.row(i) > rows.row(b),
                Some(b) => rows.row(i) < rows.row(b),
            };
            if better {
                best = Some(i);
            }
        }
        best
    };
    Ok(index.map(|i| col.slice(i, 1)))
}

fn primitive_extreme<T: ArrowPrimitiveType>(a: &PrimitiveArray<T>, max: bool) -> ArrayRef {
    let v = if max {
        aggregate::max(a)
    } else {
        aggregate::min(a)
    };
    Arc::new(PrimitiveArray::<T>::from_iter([v]).with_data_type(a.data_type().clone()))
}

/// Stable sort order of rows by the given key columns.
pub fn sort_indices(keys: &[ArrayRef], descending: bool) -> Result<UInt32Array> {
    let n = keys.first().map_or(0, |k| k.len());
    let fields = keys
        .iter()
        .map(|k| {
            SortField::new_with_options(
                k.data_type().clone(),
                SortOptions {
                    descending,
                    // jq orders null before everything else.
                    nulls_first: !descending,
                },
            )
        })
        .collect();
    let conv = RowConverter::new(fields)?;
    let rows = conv.convert_columns(keys)?;
    let mut idx: Vec<u32> = (0..n as u32).collect();
    idx.sort_by(|&a, &b| rows.row(a as usize).cmp(&rows.row(b as usize)));
    Ok(UInt32Array::from(idx))
}

/// Partition rows into groups of equal keys, ordered by key (like jq's
/// `group_by`). Each group holds row indices in their original order.
pub fn group_indices(keys: &[ArrayRef]) -> Result<Vec<UInt32Array>> {
    let order = sort_indices(keys, false)?;
    let conv = RowConverter::new(
        keys.iter()
            .map(|k| SortField::new(k.data_type().clone()))
            .collect(),
    )?;
    let rows = conv.convert_columns(keys)?;
    let mut groups: Vec<UInt32Array> = Vec::new();
    let mut current: Vec<u32> = Vec::new();
    for i in order.values().iter().copied() {
        if let Some(&prev) = current.last()
            && rows.row(prev as usize) != rows.row(i as usize)
        {
            groups.push(UInt32Array::from(std::mem::take(&mut current)));
        }
        current.push(i);
    }
    if !current.is_empty() {
        groups.push(UInt32Array::from(current));
    }
    Ok(groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;
    use arrow::array::StringArray;

    #[test]
    fn aggregates() {
        let a: ArrayRef = Arc::new(Int64Array::from(vec![Some(3), None, Some(1), Some(3)]));
        let run = |src: &str| eval_agg(&parse(src).unwrap(), &a, false).unwrap();
        assert_eq!(run("count").as_primitive::<Int64Type>().value(0), 4);
        assert_eq!(run("count(.)").as_primitive::<Int64Type>().value(0), 3);
        assert_eq!(run("sum").as_primitive::<Int64Type>().value(0), 7);
        assert_eq!(run("min").as_primitive::<Int64Type>().value(0), 1);
        assert_eq!(run("max").as_primitive::<Int64Type>().value(0), 3);
        assert_eq!(
            run("count_distinct").as_primitive::<Int64Type>().value(0),
            2
        );
        let mean = run("mean");
        assert!((mean.as_primitive::<Float64Type>().value(0) - 7.0 / 3.0).abs() < 1e-9);
        assert_eq!(
            run("sum / count").as_primitive::<Float64Type>().value(0),
            1.75
        );
    }

    #[test]
    fn groups_are_sorted_with_nulls_first() {
        let k: ArrayRef = Arc::new(StringArray::from(vec![
            Some("b"),
            None,
            Some("a"),
            Some("b"),
        ]));
        let g = group_indices(&[k]).unwrap();
        let g: Vec<Vec<u32>> = g.iter().map(|g| g.values().to_vec()).collect();
        assert_eq!(g, vec![vec![1], vec![2], vec![0, 3]]);
    }
}
