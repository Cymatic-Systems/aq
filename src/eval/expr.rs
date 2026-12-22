//! Vectorized (columnar) evaluation of row-wise expressions.
//!
//! `eval_col(expr, dot)` evaluates `expr` once for every element of `dot`
//! (the "current value" `.`), producing an array of the same length. Literals
//! and results computed only from literals stay as length-1 [`Col::Scalar`]s
//! so that kernels can broadcast them without allocating.

use std::fmt::Write as _;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Datum, Float64Array, GenericListArray, Int64Array,
    ListBuilder, NullArray, OffsetSizeTrait, Scalar, StringArray, StringBuilder, StructArray,
    UInt32Array, UInt64Array, make_array, new_null_array,
};
use arrow::buffer::NullBuffer;
use arrow::compute::kernels::comparison as like;
use arrow::compute::kernels::temporal::{DatePart, date_part};
use arrow::compute::kernels::{boolean, cmp, concat_elements, filter, numeric, zip};
use arrow::compute::{CastOptions, cast, cast_with_options, take};
use arrow::datatypes::{DataType, Field, FieldRef, Fields, Float64Type, Int64Type, TimeUnit};
use arrow::error::ArrowError;
use arrow::util::display::{ArrayFormatter, FormatOptions};
use regex::Regex;

use crate::ast::{BinOp, Expr, Lit, keeps_name};
use crate::eval::agg::is_aggregate;
use crate::eval::is_table_op;

/// The input field that `e` reads, when `e` is a path of plain field names
/// (`.name`, `.address.city`, `.address | .city`), possibly converted by
/// `cast`, `try_cast` or `rename`. Its metadata (and nullability) carry over
/// to the result; `dot` is the type of the input.
pub fn source_field(e: &Expr, dot: &DataType) -> Option<FieldRef> {
    match e {
        Expr::Field(base, name) => {
            let base_type = match base.as_ref() {
                Expr::Identity => dot.clone(),
                b => source_field(b, dot)?.data_type().clone(),
            };
            match base_type {
                DataType::Struct(fields) => fields.find(name).map(|(_, f)| f.clone()),
                _ => None,
            }
        }
        Expr::Pipe(a, b) if matches!(a.as_ref(), Expr::Identity) => source_field(b, dot),
        Expr::Pipe(a, b) => {
            let fa = source_field(a, dot)?;
            match b.as_ref() {
                Expr::Call(n, _) if keeps_name(n) => Some(fa),
                b => source_field(b, fa.data_type()),
            }
        }
        _ => None,
    }
}

/// Result of evaluating an expression over a column.
#[derive(Debug, Clone)]
pub enum Col {
    /// One value per row of the input.
    Array(ArrayRef),
    /// A single value that applies to every row (length-1 array).
    Scalar(ArrayRef),
}

impl Col {
    pub fn array(&self) -> &ArrayRef {
        match self {
            Col::Array(a) | Col::Scalar(a) => a,
        }
    }

    pub fn is_scalar(&self) -> bool {
        matches!(self, Col::Scalar(_))
    }

    /// Expand to an array with exactly `n` rows.
    pub fn into_array(self, n: usize) -> Result<ArrayRef> {
        match self {
            Col::Array(a) => {
                ensure!(
                    a.len() == n,
                    "internal error: expected {n} rows, got {}",
                    a.len()
                );
                Ok(a)
            }
            Col::Scalar(a) => broadcast(&a, n),
        }
    }

    fn datum(&self) -> Box<dyn Datum + '_> {
        match self {
            Col::Array(a) => Box::new(a),
            Col::Scalar(a) => Box::new(Scalar::new(a)),
        }
    }

    /// Wrap a kernel result, staying scalar only if all inputs were scalar.
    fn wrap(all_scalar: bool, a: ArrayRef) -> Col {
        if all_scalar {
            Col::Scalar(a)
        } else {
            Col::Array(a)
        }
    }

    fn map(self, f: impl FnOnce(&ArrayRef) -> Result<ArrayRef>) -> Result<Col> {
        let scalar = self.is_scalar();
        Ok(Col::wrap(scalar, f(self.array())?))
    }
}

/// Repeat a length-1 array `n` times.
pub fn broadcast(a: &ArrayRef, n: usize) -> Result<ArrayRef> {
    if a.len() == n {
        return Ok(a.clone());
    }
    ensure!(
        a.len() == 1,
        "internal error: cannot broadcast {} rows",
        a.len()
    );
    if a.data_type() == &DataType::Null {
        return Ok(Arc::new(NullArray::new(n)));
    }
    Ok(take(a.as_ref(), &UInt32Array::from(vec![0u32; n]), None)?)
}

pub fn lit_array(l: &Lit) -> ArrayRef {
    match l {
        Lit::Null => Arc::new(NullArray::new(1)),
        Lit::Bool(b) => Arc::new(BooleanArray::from(vec![*b])),
        Lit::Int(i) => Arc::new(Int64Array::from(vec![*i])),
        Lit::Float(f) => Arc::new(Float64Array::from(vec![*f])),
        Lit::Str(s) => Arc::new(StringArray::from(vec![s.as_str()])),
    }
}

/// Evaluate `e` for every element of `dot`.
pub fn eval_col(e: &Expr, dot: &ArrayRef) -> Result<Col> {
    match e {
        Expr::Identity => Ok(Col::Array(dot.clone())),
        Expr::Const(a) => Ok(Col::Scalar(a.clone())),
        Expr::Literal(l) => Ok(Col::Scalar(lit_array(l))),
        Expr::Field(base, name) => eval_col(base, dot)?.map(|a| struct_field(a, name)),
        Expr::Index(base, idx) => {
            let base = eval_col(base, dot)?;
            match const_value(idx)? {
                Lit::Int(i) => base.map(|a| list_index(a, i)),
                Lit::Str(s) => base.map(|a| struct_field(a, &s)),
                _ => bail!("index must be an integer or string literal"),
            }
        }
        Expr::Slice(..) => {
            bail!("slices `.[a:b]` are only supported at the top level of a pipeline")
        }
        Expr::Iterate(_) => {
            bail!("`.[]` is only supported at the top level of a pipeline")
        }
        Expr::Neg(inner) => eval_col(inner, dot)?.map(|a| {
            let a = norm(a)?;
            numeric::neg(a.as_ref()).map_err(|e| {
                unsupported(e, || {
                    format!("cannot negate a value of type {}", a.data_type())
                })
            })
        }),
        Expr::Binary(op, l, r) => {
            let l = eval_col(l, dot)?;
            let r = eval_col(r, dot)?;
            binary(*op, l, r)
        }
        Expr::Pipe(a, b) => {
            let a = eval_col(a, dot)?;
            match a {
                Col::Array(a) => eval_col(b, &a),
                Col::Scalar(a) => Ok(Col::Scalar(eval_col(b, &a)?.into_array(1)?)),
            }
        }
        Expr::Comma(..) => bail!("`,` (multiple outputs) is not supported here"),
        Expr::Object(fields) => {
            let cols = fields
                .iter()
                .map(|(_, v)| eval_col(v, dot))
                .collect::<Result<Vec<_>>>()?;
            let all_scalar = cols.iter().all(Col::is_scalar);
            let n = if all_scalar { 1 } else { dot.len() };
            let arrays = cols
                .into_iter()
                .map(|c| c.into_array(n))
                .collect::<Result<Vec<_>>>()?;
            let schema_fields: Fields = fields
                .iter()
                .zip(&arrays)
                .map(|((k, v), a)| match source_field(v, dot.data_type()) {
                    // `{name}`, `{n: .name}`, `{c: .address.city}`,
                    // `{a: (.age | cast("Int8"))}`: keep the field's metadata
                    // and nullability.
                    Some(f) => Field::new(
                        k,
                        a.data_type().clone(),
                        f.is_nullable() || a.logical_null_count() > 0,
                    )
                    .with_metadata(f.metadata().clone()),
                    None => Field::new(k, a.data_type().clone(), true),
                })
                .collect();
            let s = StructArray::try_new_with_length(schema_fields, arrays, None, n)?;
            Ok(Col::wrap(all_scalar, Arc::new(s)))
        }
        Expr::Interp(parts) => {
            let cols = parts
                .iter()
                .map(|p| eval_col(p, dot))
                .collect::<Result<Vec<_>>>()?;
            let all_scalar = cols.iter().all(Col::is_scalar);
            let n = if all_scalar { 1 } else { dot.len() };
            let mut acc: Option<StringArray> = None;
            for c in cols {
                let text = interp_text(&c.into_array(n)?)?;
                acc = Some(match acc {
                    None => text,
                    Some(a) => concat_elements::concat_elements_utf8(&a, &text)?,
                });
            }
            let out = acc.unwrap_or_else(|| StringArray::from(vec![""]));
            Ok(Col::wrap(all_scalar, Arc::new(out)))
        }
        Expr::If(c, t, f) => {
            let cond = eval_col(c, dot)?;
            let otherwise = |dot: &ArrayRef| match f {
                Some(f) => eval_col(f, dot),
                None => Ok(Col::Array(dot.clone())),
            };
            if let Col::Scalar(c) = &cond {
                // Constant condition: pick a branch without merging types.
                return if truthy(c)?.value(0) {
                    eval_col(t, dot)
                } else {
                    otherwise(dot)
                };
            }
            let then = eval_col(t, dot)?;
            let els = otherwise(dot)?;
            let mask = truthy(cond.array())?;
            select_where(&mask, then, els, dot.len())
        }
        Expr::Call(name, args) => call(name, args, dot),
    }
}

/// Evaluate an expression that must be a constant literal (e.g. `head(5)`).
pub fn const_value(e: &Expr) -> Result<Lit> {
    match e {
        Expr::Literal(l) => Ok(l.clone()),
        Expr::Neg(inner) => match const_value(inner)? {
            Lit::Int(i) => Ok(Lit::Int(-i)),
            Lit::Float(f) => Ok(Lit::Float(-f)),
            _ => bail!("expected a numeric literal"),
        },
        _ => bail!("expected a literal value"),
    }
}

pub fn const_int(e: &Expr) -> Result<i64> {
    match const_value(e)? {
        Lit::Int(i) => Ok(i),
        Lit::Float(f) if f.fract() == 0.0 => Ok(f as i64),
        _ => bail!("expected an integer literal"),
    }
}

fn const_str(e: &Expr, what: &str) -> Result<String> {
    match const_value(e) {
        Ok(Lit::Str(s)) => Ok(s),
        _ => bail!("{what} must be a string literal"),
    }
}

// ---------------------------------------------------------------------------
// Types and coercion

/// Normalize representation differences that kernels don't handle:
/// dictionaries are decoded and all string flavours become `Utf8`.
pub fn norm(a: &ArrayRef) -> Result<ArrayRef> {
    match a.data_type() {
        DataType::Dictionary(_, v) => {
            let v = v.as_ref().clone();
            norm(&cast(a.as_ref(), &v)?)
        }
        DataType::LargeUtf8 | DataType::Utf8View => Ok(cast(a.as_ref(), &DataType::Utf8)?),
        _ => Ok(a.clone()),
    }
}

fn is_int(dt: &DataType) -> bool {
    dt.is_integer()
}

fn is_float(dt: &DataType) -> bool {
    dt.is_floating()
        || matches!(
            dt,
            DataType::Decimal32(..)
                | DataType::Decimal64(..)
                | DataType::Decimal128(..)
                | DataType::Decimal256(..)
        )
}

fn is_number(dt: &DataType) -> bool {
    is_int(dt) || is_float(dt)
}

fn is_temporal(dt: &DataType) -> bool {
    dt.is_temporal()
}

/// Bring two arrays to a common type for comparison / selection.
pub fn coerce_pair(l: &ArrayRef, r: &ArrayRef) -> Result<(ArrayRef, ArrayRef)> {
    let l = norm(l)?;
    let r = norm(r)?;
    let (lt, rt) = (l.data_type().clone(), r.data_type().clone());
    if lt == rt {
        return Ok((l, r));
    }
    let cast_to = |a: &ArrayRef, t: &DataType| -> Result<ArrayRef> { Ok(cast(a.as_ref(), t)?) };
    match (&lt, &rt) {
        (DataType::Null, _) => Ok((new_null_array(&rt, l.len()), r)),
        (_, DataType::Null) => Ok((l.clone(), new_null_array(&lt, r.len()))),
        _ if is_int(&lt) && is_int(&rt) => Ok((
            cast_to(&l, &DataType::Int64)?,
            cast_to(&r, &DataType::Int64)?,
        )),
        _ if is_number(&lt) && is_number(&rt) => Ok((
            cast_to(&l, &DataType::Float64)?,
            cast_to(&r, &DataType::Float64)?,
        )),
        (DataType::Utf8, t) if is_temporal(t) => Ok((cast_strict(&l, t)?, r)),
        (t, DataType::Utf8) if is_temporal(t) => {
            let r = cast_strict(&r, t)?;
            Ok((l, r))
        }
        (DataType::Date32 | DataType::Date64, DataType::Timestamp(..)) => {
            Ok((cast_to(&l, &rt)?, r))
        }
        (DataType::Timestamp(..), DataType::Date32 | DataType::Date64) => {
            let r = cast_to(&r, &lt)?;
            Ok((l, r))
        }
        (DataType::Timestamp(_, _), DataType::Timestamp(_, _)) => {
            let r = cast_to(&r, &lt)?;
            Ok((l, r))
        }
        _ => bail!("cannot combine values of type {lt} and {rt}"),
    }
}

/// Cast that fails instead of producing nulls for unparseable values.
fn cast_strict(a: &ArrayRef, t: &DataType) -> Result<ArrayRef> {
    let opts = CastOptions {
        safe: false,
        ..Default::default()
    };
    cast_with_options(a.as_ref(), t, &opts)
        .with_context(|| format!("cannot convert {} to {t}", a.data_type()))
}

/// jq truthiness: everything except `null` and `false` is true.
pub fn truthy(a: &ArrayRef) -> Result<BooleanArray> {
    let a = norm(a)?;
    Ok(match a.data_type() {
        // (prep_null_mask_filter panics when the array has no null buffer.)
        DataType::Boolean if a.null_count() == 0 => a.as_boolean().clone(),
        DataType::Boolean => filter::prep_null_mask_filter(a.as_boolean()),
        DataType::Null => BooleanArray::from(vec![false; a.len()]),
        _ => boolean::is_not_null(a.as_ref())?,
    })
}

/// `mask ? a : b` element-wise.
fn select_where(mask: &BooleanArray, a: Col, b: Col, n: usize) -> Result<Col> {
    let a = a.into_array(n)?;
    let b = b.into_array(n)?;
    let mask = if mask.len() == n {
        mask.clone()
    } else {
        broadcast(&(Arc::new(mask.clone()) as ArrayRef), n)?
            .as_boolean()
            .clone()
    };
    let (a, b) = coerce_pair(&a, &b)?;
    Ok(Col::Array(zip::zip(&mask, &a, &b)?))
}

// ---------------------------------------------------------------------------
// Paths

/// `.name` on a struct array; rows where the struct is null yield null.
pub fn struct_field(a: &ArrayRef, name: &str) -> Result<ArrayRef> {
    match a.data_type() {
        DataType::Struct(fields) => {
            let s = a.as_struct();
            let Some(child) = s.column_by_name(name) else {
                let names: Vec<_> = fields.iter().map(|f| f.name().as_str()).collect();
                bail!("no field named {name:?} (available: {})", names.join(", "));
            };
            if s.null_count() == 0 {
                return Ok(child.clone());
            }
            let nulls = NullBuffer::union(s.nulls(), child.nulls());
            let data = child.to_data().into_builder().nulls(nulls).build()?;
            Ok(make_array(data))
        }
        DataType::Null => Ok(a.clone()),
        DataType::Dictionary(..) => struct_field(&norm(a)?, name),
        dt => bail!("cannot get field {name:?} of a value of type {dt}"),
    }
}

/// `.[i]` on a list array (negative indices count from the end).
pub fn list_index(a: &ArrayRef, idx: i64) -> Result<ArrayRef> {
    fn go<O: OffsetSizeTrait>(l: &GenericListArray<O>, idx: i64) -> Result<ArrayRef> {
        let offsets = l.value_offsets();
        let indices: UInt64Array = (0..l.len())
            .map(|i| {
                if l.is_null(i) {
                    return None;
                }
                let start = offsets[i].as_usize() as i64;
                let len = offsets[i + 1].as_usize() as i64 - start;
                let k = if idx < 0 { len + idx } else { idx };
                (0..len).contains(&k).then(|| (start + k) as u64)
            })
            .collect();
        Ok(take(l.values().as_ref(), &indices, None)?)
    }
    match a.data_type() {
        DataType::List(_) => go(a.as_list::<i32>(), idx),
        DataType::LargeList(_) => go(a.as_list::<i64>(), idx),
        DataType::FixedSizeList(f, _) | DataType::ListView(f) | DataType::LargeListView(f) => {
            let as_list = cast(a.as_ref(), &DataType::LargeList(f.clone()))?;
            list_index(&as_list, idx)
        }
        DataType::Null => Ok(a.clone()),
        dt => bail!("cannot index a value of type {dt} with a number"),
    }
}

/// Flatten a list column into its elements (`.[]`).
pub fn list_explode(a: &ArrayRef) -> Result<ArrayRef> {
    fn go<O: OffsetSizeTrait>(l: &GenericListArray<O>) -> Result<ArrayRef> {
        let offsets = l.value_offsets();
        let indices: UInt64Array = (0..l.len())
            .filter(|&i| l.is_valid(i))
            .flat_map(|i| offsets[i].as_usize() as u64..offsets[i + 1].as_usize() as u64)
            .map(Some)
            .collect();
        Ok(take(l.values().as_ref(), &indices, None)?)
    }
    match a.data_type() {
        DataType::List(_) => go(a.as_list::<i32>()),
        DataType::LargeList(_) => go(a.as_list::<i64>()),
        DataType::FixedSizeList(f, _) | DataType::ListView(f) | DataType::LargeListView(f) => {
            list_explode(&cast(a.as_ref(), &DataType::LargeList(f.clone()))?)
        }
        dt => bail!("cannot iterate over a value of type {dt}"),
    }
}

// ---------------------------------------------------------------------------
// Operators

fn binary(op: BinOp, l: Col, r: Col) -> Result<Col> {
    let all_scalar = l.is_scalar() && r.is_scalar();
    let n = l.array().len().max(r.array().len());
    match op {
        BinOp::And | BinOp::Or => {
            let la = l.into_array(n)?;
            let ra = r.into_array(n)?;
            let lb = truthy(&la)?;
            let rb = truthy(&ra)?;
            let res = if op == BinOp::And {
                boolean::and(&lb, &rb)?
            } else {
                boolean::or(&lb, &rb)?
            };
            Ok(Col::wrap(all_scalar, Arc::new(res)))
        }
        BinOp::Alt => {
            let mask = truthy(l.array())?;
            let res = select_where(&mask, l, r, n)?;
            Ok(Col::wrap(all_scalar, res.array().clone()))
        }
        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
            let (la, ra) = coerce_pair(l.array(), r.array())?;
            let lc = Col::wrap(l.is_scalar(), la);
            let rc = Col::wrap(r.is_scalar(), ra);
            let res = compare(op, &lc, &rc).map_err(|e| match e.downcast::<ArrowError>() {
                Ok(e) => unsupported(e, || {
                    format!(
                        "cannot compare values of type {} with `{}`",
                        lc.array().data_type(),
                        op_symbol(op)
                    )
                }),
                Err(e) => e,
            })?;
            Ok(Col::wrap(all_scalar, Arc::new(res)))
        }
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => {
            arith(op, l, r, n, all_scalar)
        }
    }
}

/// Comparisons with jq null semantics: `null == null` is true and `null`
/// sorts before every other value.
fn compare(op: BinOp, l: &Col, r: &Col) -> Result<BooleanArray> {
    let (ld, rd) = (l.datum(), r.datum());
    let (ld, rd) = (ld.as_ref(), rd.as_ref());
    let res = match op {
        BinOp::Eq => return Ok(cmp::not_distinct(ld, rd)?),
        BinOp::Ne => return Ok(cmp::distinct(ld, rd)?),
        BinOp::Lt => cmp::lt(ld, rd)?,
        BinOp::Le => cmp::lt_eq(ld, rd)?,
        BinOp::Gt => cmp::gt(ld, rd)?,
        BinOp::Ge => cmp::gt_eq(ld, rd)?,
        _ => unreachable!(),
    };
    if res.null_count() == 0 {
        return Ok(res);
    }
    // Fill in rows where either side was null.
    let n = res.len();
    let ln = boolean::is_null(broadcast(l.array(), n)?.as_ref())?;
    let rn = boolean::is_null(broadcast(r.array(), n)?.as_ref())?;
    let fill = match op {
        BinOp::Lt => boolean::and(&ln, &boolean::not(&rn)?)?,
        BinOp::Le => ln,
        BinOp::Gt => boolean::and(&rn, &boolean::not(&ln)?)?,
        BinOp::Ge => rn,
        _ => unreachable!(),
    };
    let valid = boolean::is_not_null(&res)?;
    Ok(zip::zip(&valid, &res, &fill)?.as_boolean().clone())
}

fn arith(op: BinOp, l: Col, r: Col, n: usize, all_scalar: bool) -> Result<Col> {
    let la = norm(l.array())?;
    let ra = norm(r.array())?;
    let (lt, rt) = (la.data_type().clone(), ra.data_type().clone());

    // `null + x` is null (jq returns x; we follow Arrow null propagation).
    if lt == DataType::Null || rt == DataType::Null {
        let other = if lt == DataType::Null { &rt } else { &lt };
        let t = if other == &DataType::Null {
            DataType::Null
        } else {
            other.clone()
        };
        return Ok(Col::wrap(all_scalar, new_null_array(&t, n)));
    }

    // String concatenation.
    if op == BinOp::Add && lt == DataType::Utf8 && rt == DataType::Utf8 {
        let la = broadcast(&la, n)?;
        let ra = broadcast(&ra, n)?;
        let res =
            concat_elements::concat_elements_utf8(la.as_string::<i32>(), ra.as_string::<i32>())?;
        return Ok(Col::wrap(all_scalar, Arc::new(res)));
    }

    let (la, ra) = if is_number(&lt) && is_number(&rt) {
        // `/` always produces floats, like jq.
        let target = if op == BinOp::Div || is_float(&lt) || is_float(&rt) {
            DataType::Float64
        } else {
            DataType::Int64
        };
        (cast(la.as_ref(), &target)?, cast(ra.as_ref(), &target)?)
    } else {
        (la, ra)
    };
    let lc = Col::wrap(l.is_scalar(), la);
    let rc = Col::wrap(r.is_scalar(), ra);
    let (ld, rd) = (lc.datum(), rc.datum());
    let res = match op {
        BinOp::Add => numeric::add(ld.as_ref(), rd.as_ref()),
        BinOp::Sub => numeric::sub(ld.as_ref(), rd.as_ref()),
        BinOp::Mul => numeric::mul(ld.as_ref(), rd.as_ref()),
        BinOp::Div => numeric::div(ld.as_ref(), rd.as_ref()),
        BinOp::Rem => numeric::rem(ld.as_ref(), rd.as_ref()),
        _ => unreachable!(),
    }
    .map_err(|e| {
        let what = format!("cannot apply `{}` to {lt} and {rt}", op_symbol(op));
        match e {
            // The kernel's own message repeats the types and the operator.
            ArrowError::InvalidArgumentError(_) => anyhow!(what),
            e => anyhow::Error::new(e).context(what),
        }
    })?;
    Ok(Col::wrap(all_scalar, res))
}

fn op_symbol(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Rem => "%",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::And => "and",
        BinOp::Or => "or",
        BinOp::Alt => "//",
    }
}

/// An Arrow kernel refusing a type (as opposed to failing on a value, e.g.
/// overflow) becomes a plain message naming the operation.
fn unsupported(e: ArrowError, what: impl FnOnce() -> String) -> anyhow::Error {
    match e {
        ArrowError::InvalidArgumentError(_) | ArrowError::NotYetImplemented(_) => anyhow!(what()),
        e => e.into(),
    }
}

// ---------------------------------------------------------------------------
// Functions

fn arity(name: &str, args: &[Expr], allowed: &[usize]) -> Result<()> {
    if allowed.contains(&args.len()) {
        return Ok(());
    }
    let want = allowed
        .iter()
        .map(|n| n.to_string())
        .collect::<Vec<_>>()
        .join(" or ");
    bail!("`{name}` takes {want} argument(s), got {}", args.len())
}

fn strings(a: &ArrayRef) -> Result<ArrayRef> {
    let a = norm(a)?;
    match a.data_type() {
        DataType::Utf8 => Ok(a),
        DataType::Null => Ok(new_null_array(&DataType::Utf8, a.len())),
        dt => bail!("expected a string, got a value of type {dt}"),
    }
}

fn map_str<T>(a: &ArrayRef, f: impl Fn(&str) -> T) -> Result<impl Iterator<Item = Option<T>>> {
    let a = strings(a)?;
    let vals: Vec<Option<T>> = a.as_string::<i32>().iter().map(|v| v.map(&f)).collect();
    Ok(vals.into_iter())
}

fn str_to_str(a: &ArrayRef, f: impl Fn(&str) -> String) -> Result<ArrayRef> {
    Ok(Arc::new(map_str(a, f)?.collect::<StringArray>()))
}

fn regex_arg(args: &[Expr], i: usize) -> Result<Regex> {
    let pat = const_str(&args[i], "regex")?;
    let flags = match args.get(i + 1) {
        Some(e) => const_str(e, "regex flags")?,
        None => String::new(),
    };
    let mut prefix = String::new();
    for f in flags.chars() {
        match f {
            'i' | 'x' | 's' | 'm' => prefix.push(f),
            'g' | 'n' => {}
            other => bail!("unsupported regex flag {other:?}"),
        }
    }
    let full = if prefix.is_empty() {
        pat
    } else {
        format!("(?{prefix}){pat}")
    };
    Regex::new(&full).with_context(|| format!("invalid regex {full:?}"))
}

fn float_fn(a: &ArrayRef, name: &str, f: fn(f64) -> f64) -> Result<ArrayRef> {
    let a = norm(a)?;
    let dt = a.data_type();
    if is_int(dt) || dt == &DataType::Null {
        return Ok(a);
    }
    ensure!(is_float(dt), "`{name}` expects a number, got {dt}");
    let f64s = cast(a.as_ref(), &DataType::Float64)?;
    let out: Float64Array = f64s.as_primitive::<Float64Type>().unary(f);
    Ok(Arc::new(out))
}

fn call(name: &str, args: &[Expr], dot: &ArrayRef) -> Result<Col> {
    let arg = |i: usize| eval_col(&args[i], dot);
    let this = || Col::Array(dot.clone());
    match name {
        "length" => {
            arity(name, args, &[0])?;
            this().map(length)
        }
        "not" => {
            arity(name, args, &[0])?;
            this().map(|a| Ok(Arc::new(boolean::not(&truthy(a)?)?)))
        }
        "ascii_downcase" => {
            arity(name, args, &[0])?;
            this().map(|a| str_to_str(a, |s| s.to_ascii_lowercase()))
        }
        "ascii_upcase" => {
            arity(name, args, &[0])?;
            this().map(|a| str_to_str(a, |s| s.to_ascii_uppercase()))
        }
        "trim" | "ltrim" | "rtrim" => {
            arity(name, args, &[0])?;
            this().map(|a| {
                str_to_str(a, |s| match name {
                    "trim" => s.trim().to_string(),
                    "ltrim" => s.trim_start().to_string(),
                    _ => s.trim_end().to_string(),
                })
            })
        }
        "ltrimstr" | "rtrimstr" => {
            arity(name, args, &[1])?;
            let pat = const_str(&args[0], name)?;
            this().map(|a| {
                str_to_str(a, |s| {
                    let r = if name == "ltrimstr" {
                        s.strip_prefix(pat.as_str())
                    } else {
                        s.strip_suffix(pat.as_str())
                    };
                    r.unwrap_or(s).to_string()
                })
            })
        }
        "startswith" | "endswith" | "contains" => {
            arity(name, args, &[1])?;
            let needle = arg(0)?;
            let hay = Col::Array(strings(dot)?);
            let needle = Col::wrap(needle.is_scalar(), strings(needle.array())?);
            let (hd, nd) = (hay.datum(), needle.datum());
            let res = match name {
                "startswith" => like::starts_with(hd.as_ref(), nd.as_ref())?,
                "endswith" => like::ends_with(hd.as_ref(), nd.as_ref())?,
                _ => like::contains(hd.as_ref(), nd.as_ref())?,
            };
            Ok(Col::Array(Arc::new(res)))
        }
        "test" => {
            arity(name, args, &[1, 2])?;
            let re = regex_arg(args, 0)?;
            this().map(|a| {
                Ok(Arc::new(
                    map_str(a, |s| re.is_match(s))?.collect::<BooleanArray>(),
                ))
            })
        }
        "sub" | "gsub" => {
            arity(name, args, &[2, 3])?;
            let re = {
                let mut re_args = vec![args[0].clone()];
                if let Some(f) = args.get(2) {
                    re_args.push(f.clone());
                }
                regex_arg(&re_args, 0)?
            };
            let rep = const_str(&args[1], "replacement")?;
            let global = name == "gsub"
                || matches!(args.get(2).map(const_value), Some(Ok(Lit::Str(f))) if f.contains('g'));
            this().map(|a| {
                str_to_str(a, |s| {
                    if global {
                        re.replace_all(s, rep.as_str()).into_owned()
                    } else {
                        re.replace(s, rep.as_str()).into_owned()
                    }
                })
            })
        }
        "split" => {
            arity(name, args, &[1])?;
            let sep = const_str(&args[0], "separator")?;
            this().map(|a| {
                let a = strings(a)?;
                let mut b = ListBuilder::new(StringBuilder::new());
                for v in a.as_string::<i32>().iter() {
                    match v {
                        Some(s) => {
                            if !s.is_empty() {
                                for part in s.split(sep.as_str()) {
                                    b.values().append_value(part);
                                }
                            }
                            b.append(true);
                        }
                        None => b.append(false),
                    }
                }
                Ok(Arc::new(b.finish()))
            })
        }
        "join" => {
            arity(name, args, &[1])?;
            let sep = const_str(&args[0], "separator")?;
            this().map(|a| join(a, &sep))
        }
        "tostring" => {
            arity(name, args, &[0])?;
            this().map(tostring)
        }
        "tonumber" => {
            arity(name, args, &[0])?;
            this().map(tonumber)
        }
        "floor" => {
            arity(name, args, &[0])?;
            this().map(|a| float_fn(a, name, f64::floor))
        }
        "ceil" => {
            arity(name, args, &[0])?;
            this().map(|a| float_fn(a, name, f64::ceil))
        }
        "round" => {
            arity(name, args, &[0])?;
            this().map(|a| float_fn(a, name, f64::round))
        }
        "sqrt" => {
            arity(name, args, &[0])?;
            this().map(|a| {
                let a = norm(a)?;
                let dt = a.data_type();
                ensure!(
                    is_number(dt) || dt == &DataType::Null,
                    "`sqrt` expects a number, got {dt}"
                );
                let f = cast(a.as_ref(), &DataType::Float64)?;
                Ok(Arc::new(
                    f.as_primitive::<Float64Type>()
                        .unary::<_, Float64Type>(f64::sqrt),
                ) as ArrayRef)
            })
        }
        "abs" => {
            arity(name, args, &[0])?;
            this().map(|a| {
                let a = norm(a)?;
                let dt = a.data_type();
                if is_int(dt) {
                    let i = cast(a.as_ref(), &DataType::Int64)?;
                    Ok(Arc::new(
                        i.as_primitive::<Int64Type>()
                            .unary::<_, Int64Type>(i64::wrapping_abs),
                    ) as ArrayRef)
                } else {
                    float_fn(&a, name, f64::abs)
                }
            })
        }
        "type" => {
            arity(name, args, &[0])?;
            let t = json_type(dot.data_type());
            let out: StringArray = (0..dot.len())
                .map(|i| Some(if dot.is_null(i) { "null" } else { t }))
                .collect();
            Ok(Col::Array(Arc::new(out)))
        }
        "has" => {
            arity(name, args, &[1])?;
            has(dot, &const_value(&args[0])?)
        }
        "year" | "month" | "day" | "hour" | "minute" | "second" | "weekday" | "dayofyear" => {
            arity(name, args, &[0])?;
            this().map(|a| date_part_fn(a, name))
        }
        "strftime" => {
            arity(name, args, &[1])?;
            let fmt = const_str(&args[0], "the strftime format")?;
            this().map(|a| strftime(name, a, &fmt))
        }
        "todate" | "date" => {
            arity(name, args, &[0])?;
            this().map(|a| strftime(name, &in_utc(a)?, "%Y-%m-%dT%H:%M:%SZ"))
        }
        "cast" | "try_cast" => {
            arity(name, args, &[1])?;
            let strict = name == "cast";
            match &args[0] {
                Expr::Object(spec) => {
                    let spec = cast_spec(name, spec)?;
                    this().map(|a| cast_fields(a, &spec, strict))
                }
                e => {
                    let t = cast_type(name, e)?;
                    this().map(|a| cast_value(a, &t, strict))
                }
            }
        }
        "rename" => {
            arity(name, args, &[1])?;
            let how = match &args[0] {
                Expr::Object(spec) => Rename::Map(
                    spec.iter()
                        .map(|(k, e)| match const_value(e) {
                            Ok(Lit::Str(s)) => Ok((k.clone(), s)),
                            _ => bail!(
                                "`rename` takes an object of new names as strings, e.g. `rename({{{k}: \"new_name\"}})`"
                            ),
                        })
                        .collect::<Result<_>>()?,
                ),
                e => Rename::Each(e),
            };
            this().map(|a| rename_fields(a, &how))
        }
        "desc" | "asc" => bail!("`{name}` can only be used as the second argument of `sort_by`"),
        _ if is_aggregate(name) => bail!(
            "aggregate `{name}` cannot be used here (aggregates are allowed in top-level expressions, objects, select and sort_by)"
        ),
        _ if is_table_op(name) => bail!(
            "`{name}` operates on whole tables and can only be used at the top level of a pipeline"
        ),
        _ => bail!("unknown function `{name}/{}`", args.len()),
    }
}

/// The type argument of `cast`: an Arrow type name, as `aq --schema` prints it.
pub fn cast_type(name: &str, e: &Expr) -> Result<DataType> {
    let s = match const_value(e) {
        Ok(Lit::Str(s)) => s,
        _ => bail!(
            "`{name}` takes an Arrow type name as a string, e.g. `{name}(\"Int32\")`, or an object of them, e.g. `{name}({{age: \"Int32\"}})`"
        ),
    };
    s.trim().parse().map_err(|e: ArrowError| {
        let e = e.to_string();
        let e = e.strip_prefix("Parser error: ").unwrap_or(&e).to_string();
        anyhow!("`{name}`: {e}")
    })
}

/// The argument of `cast({name: "Type", ...})`.
pub fn cast_spec(name: &str, spec: &[(String, Expr)]) -> Result<Vec<(String, DataType)>> {
    spec.iter()
        .map(|(k, e)| {
            Ok((
                k.clone(),
                cast_type(name, e).with_context(|| format!("field `{k}`"))?,
            ))
        })
        .collect()
}

/// `cast(T)` / `try_cast(T)`: convert to the Arrow type `t`. `cast` fails on
/// a value that cannot be converted; `try_cast` makes it `null`.
pub fn cast_value(a: &ArrayRef, t: &DataType, strict: bool) -> Result<ArrayRef> {
    let from = a.data_type();
    if from == t {
        return Ok(a.clone());
    }
    // As with `tostring`: objects and arrays become their JSON text.
    if matches!(t, DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View) {
        let a = norm(a)?;
        if is_nested(a.data_type()) {
            let text: ArrayRef = Arc::new(json_text(&a)?);
            return cast_value(&text, t, strict);
        }
    }
    ensure!(
        arrow::compute::can_cast_types(from, t),
        "cannot cast {from} to {t}"
    );
    let opts = CastOptions {
        safe: !strict,
        ..Default::default()
    };
    cast_with_options(a.as_ref(), t, &opts).map_err(|e| {
        let e = e.to_string();
        let e = e.strip_prefix("Cast error: ").unwrap_or(&e).to_string();
        anyhow!("cannot cast {from} to {t}: {e} (try_cast gives null instead)")
    })
}

/// `cast({field: "Type", ...})` on objects (structs): convert the named
/// fields, keeping the others, the field order and each field's metadata.
pub fn cast_fields(a: &ArrayRef, spec: &[(String, DataType)], strict: bool) -> Result<ArrayRef> {
    let a = norm(a)?;
    let DataType::Struct(fields) = a.data_type() else {
        bail!(
            "`cast` with an object of types needs objects, got {}",
            a.data_type()
        );
    };
    for (k, _) in spec {
        if fields.find(k).is_none() {
            let names: Vec<_> = fields.iter().map(|f| f.name().as_str()).collect();
            bail!(
                "no field named {k:?} to cast (available: {})",
                names.join(", ")
            );
        }
    }
    let s = a.as_struct();
    let mut new_fields = Vec::with_capacity(fields.len());
    let mut columns = Vec::with_capacity(fields.len());
    for (f, col) in fields.iter().zip(s.columns()) {
        match spec.iter().find(|(k, _)| k == f.name()) {
            None => {
                new_fields.push(f.clone());
                columns.push(col.clone());
            }
            Some((_, t)) => {
                // Values under a null object are not data: don't let them fail.
                let child = struct_field(&a, f.name())?;
                let out = cast_value(&child, t, strict)
                    .with_context(|| format!("field `{}`", f.name()))?;
                let nullable = f.is_nullable() || out.logical_null_count() > 0;
                new_fields.push(Arc::new(
                    f.as_ref()
                        .clone()
                        .with_data_type(t.clone())
                        .with_nullable(nullable),
                ));
                columns.push(out);
            }
        }
    }
    Ok(Arc::new(StructArray::try_new(
        Fields::from(new_fields),
        columns,
        s.nulls().cloned(),
    )?))
}

/// How `rename` picks the new names.
enum Rename<'a> {
    /// `rename({old: "new", ...})`: the named fields; the others keep theirs.
    Map(Vec<(String, String)>),
    /// `rename(f)`: `f` applied to every name.
    Each(&'a Expr),
}

/// `rename`: rename the fields of objects (the columns of a table), keeping
/// their order, values, types, nullability and metadata. The new names are
/// given all at once, so `rename({a: "b", b: "a"})` swaps two fields.
fn rename_fields(a: &ArrayRef, how: &Rename) -> Result<ArrayRef> {
    let a = norm(a)?;
    let DataType::Struct(fields) = a.data_type() else {
        bail!(
            "`rename` needs objects (a table, or a column of objects), got {}",
            a.data_type()
        );
    };
    let old: Vec<&str> = fields.iter().map(|f| f.name().as_str()).collect();
    let new: Vec<String> = match how {
        Rename::Map(spec) => {
            for (i, (k, _)) in spec.iter().enumerate() {
                ensure!(
                    old.contains(&k.as_str()),
                    "no field named {k:?} to rename (available: {})",
                    old.join(", ")
                );
                ensure!(
                    !spec[..i].iter().any(|(k2, _)| k2 == k),
                    "field {k:?} is renamed more than once"
                );
            }
            old.iter()
                .map(|o| match spec.iter().find(|(k, _)| k == o) {
                    Some((_, n)) => n.clone(),
                    None => o.to_string(),
                })
                .collect()
        }
        Rename::Each(e) => {
            let names: ArrayRef = Arc::new(StringArray::from(old.clone()));
            let out = norm(&eval_col(e, &names)?.into_array(names.len())?)?;
            ensure!(
                out.data_type() == &DataType::Utf8,
                "`rename(f)` must give a string for each name, got {}",
                out.data_type()
            );
            out.as_string::<i32>()
                .iter()
                .zip(&old)
                .map(|(n, o)| {
                    n.map(str::to_string).with_context(|| {
                        format!("`rename(f)` must give a string for each name, got null for {o:?}")
                    })
                })
                .collect::<Result<_>>()?
        }
    };
    for (i, n) in new.iter().enumerate() {
        ensure!(
            !n.is_empty(),
            "`rename` cannot give {:?} an empty name",
            old[i]
        );
        if let Some(j) = new[..i].iter().position(|m| m == n) {
            bail!(
                "`rename` would give two fields the name {n:?} ({:?} and {:?})",
                old[j],
                old[i]
            );
        }
    }
    let renamed: Fields = fields
        .iter()
        .zip(&new)
        .map(|(f, n)| Arc::new(f.as_ref().clone().with_name(n.as_str())))
        .collect();
    let s = a.as_struct();
    Ok(Arc::new(StructArray::try_new(
        renamed,
        s.columns().to_vec(),
        s.nulls().cloned(),
    )?))
}

/// `has(key)`: whether an object (struct) has a field, or an array (list)
/// has an element at an index, as in jq.
fn has(dot: &ArrayRef, key: &Lit) -> Result<Col> {
    let a = norm(dot)?;
    match (a.data_type(), key) {
        (DataType::Struct(fields), Lit::Str(k)) => {
            let found = fields.iter().any(|f| f.name() == k);
            Ok(Col::Scalar(Arc::new(BooleanArray::from(vec![found]))))
        }
        (DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(..), Lit::Int(i)) => {
            let lens = length(&a)?;
            let lens = lens.as_primitive::<Int64Type>();
            let out: BooleanArray = lens.iter().map(|n| n.map(|n| *i >= 0 && *i < n)).collect();
            Ok(Col::Array(Arc::new(out)))
        }
        (DataType::Struct(_), _) => bail!("`has` on an object needs a string key"),
        (dt, _) if json_type(dt) == "array" => bail!("`has` on an array needs an integer index"),
        (dt, _) => bail!("`has` expects an object or an array, got {dt}"),
    }
}

// ---------------------------------------------------------------------------
// Dates and times

/// `year`, `hour`, `weekday`, ...: one component of a date or timestamp.
/// Time-zone-aware timestamps give the component in their own zone.
fn date_part_fn(a: &ArrayRef, name: &str) -> Result<ArrayRef> {
    let a = norm(a)?;
    let part = match name {
        "year" => DatePart::Year,
        "month" => DatePart::Month,
        "day" => DatePart::Day,
        "hour" => DatePart::Hour,
        "minute" => DatePart::Minute,
        "second" => DatePart::Second,
        // 0 = Sunday, as in jq's gmtime and strftime("%w").
        "weekday" => DatePart::DayOfWeekSunday0,
        "dayofyear" => DatePart::DayOfYear,
        _ => unreachable!("not a date part: {name}"),
    };
    match a.data_type() {
        DataType::Null => Ok(a),
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(..) => {
            let a = as_timestamp(&a)?;
            Ok(cast(&date_part(a.as_ref(), part)?, &DataType::Int64)?)
        }
        dt => bail!("`{name}` expects a date or timestamp, got {dt}"),
    }
}

/// Dates become timestamps at midnight, so that every date part and
/// strftime field applies to them.
fn as_timestamp(a: &ArrayRef) -> Result<ArrayRef> {
    Ok(match a.data_type() {
        DataType::Date32 | DataType::Date64 => {
            cast(a.as_ref(), &DataType::Timestamp(TimeUnit::Second, None))?
        }
        _ => a.clone(),
    })
}

/// Time-zone-aware timestamps re-labelled as UTC (the instant is unchanged),
/// for `todate`'s trailing `Z`.
fn in_utc(a: &ArrayRef) -> Result<ArrayRef> {
    let a = norm(a)?;
    Ok(match a.data_type() {
        DataType::Timestamp(unit, Some(_)) => {
            cast(a.as_ref(), &DataType::Timestamp(*unit, Some("UTC".into())))?
        }
        _ => a,
    })
}

/// `strftime(fmt)`: format dates and timestamps; numbers are seconds since
/// the Unix epoch (UTC), as in jq.
fn strftime(name: &str, a: &ArrayRef, fmt: &str) -> Result<ArrayRef> {
    let a = norm(a)?;
    let a = match a.data_type() {
        DataType::Null => return Ok(new_null_array(&DataType::Utf8, a.len())),
        dt if is_number(dt) => {
            let secs = cast(a.as_ref(), &DataType::Int64)?;
            cast(
                secs.as_ref(),
                &DataType::Timestamp(TimeUnit::Second, Some("UTC".into())),
            )?
        }
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(..) => as_timestamp(&a)?,
        dt => bail!("`{name}` expects a date, timestamp or number, got {dt}"),
    };
    let opts = FormatOptions::default()
        .with_timestamp_format(Some(fmt))
        .with_timestamp_tz_format(Some(fmt));
    let f = ArrayFormatter::try_new(a.as_ref(), &opts)?;
    let mut out = StringBuilder::with_capacity(a.len(), a.len() * fmt.len());
    let mut buf = String::new();
    for i in 0..a.len() {
        if a.is_null(i) {
            out.append_null();
            continue;
        }
        buf.clear();
        write!(buf, "{}", f.value(i)).map_err(|_| anyhow!("invalid strftime format {fmt:?}"))?;
        out.append_value(&buf);
    }
    Ok(Arc::new(out.finish()))
}

fn json_type(dt: &DataType) -> &'static str {
    match dt {
        DataType::Null => "null",
        DataType::Boolean => "boolean",
        dt if is_number(dt) => "number",
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => "string",
        DataType::List(_)
        | DataType::LargeList(_)
        | DataType::FixedSizeList(..)
        | DataType::ListView(_)
        | DataType::LargeListView(_) => "array",
        DataType::Struct(_) | DataType::Map(..) => "object",
        DataType::Dictionary(_, v) => json_type(v),
        _ => "string",
    }
}

/// `length`: string length in characters, list length, number of struct
/// fields, absolute value of numbers, 0 for null.
fn length(a: &ArrayRef) -> Result<ArrayRef> {
    let a = norm(a)?;
    Ok(match a.data_type() {
        DataType::Utf8 => Arc::new(
            a.as_string::<i32>()
                .iter()
                .map(|v| v.map(|s| s.chars().count() as i64))
                .collect::<Int64Array>(),
        ),
        DataType::List(_)
        | DataType::LargeList(_)
        | DataType::FixedSizeList(..)
        | DataType::Map(..)
        | DataType::Binary
        | DataType::LargeBinary => cast(
            arrow::compute::kernels::length::length(a.as_ref())?.as_ref(),
            &DataType::Int64,
        )?,
        DataType::Struct(fields) => {
            let n = fields.len() as i64;
            Arc::new(
                (0..a.len())
                    .map(|i| a.is_valid(i).then_some(n))
                    .collect::<Int64Array>(),
            )
        }
        DataType::Null => Arc::new(Int64Array::from(vec![0; a.len()])),
        dt if is_int(dt) => {
            let i = cast(a.as_ref(), &DataType::Int64)?;
            Arc::new(
                i.as_primitive::<Int64Type>()
                    .unary::<_, Int64Type>(i64::wrapping_abs),
            )
        }
        dt if is_float(dt) => float_fn(&a, "length", f64::abs)?,
        dt => bail!("cannot take the length of a value of type {dt}"),
    })
}

fn join(a: &ArrayRef, sep: &str) -> Result<ArrayRef> {
    let as_list = match a.data_type() {
        DataType::List(f) | DataType::FixedSizeList(f, _) | DataType::ListView(f) => {
            cast(a.as_ref(), &DataType::LargeList(f.clone()))?
        }
        DataType::LargeList(_) => a.clone(),
        dt => bail!("`join` expects an array, got {dt}"),
    };
    let l = as_list.as_list::<i64>();
    let values = tostring(l.values())?;
    let values = values.as_string::<i32>();
    let offsets = l.value_offsets();
    let out: StringArray = (0..l.len())
        .map(|i| {
            l.is_valid(i).then(|| {
                (offsets[i] as usize..offsets[i + 1] as usize)
                    .filter(|&j| values.is_valid(j))
                    .map(|j| values.value(j))
                    .collect::<Vec<_>>()
                    .join(sep)
            })
        })
        .collect();
    Ok(Arc::new(out))
}

/// Objects and arrays as compact JSON, other values as `tostring` gives
/// them (strings unquoted). Nulls stay null.
fn json_text(a: &ArrayRef) -> Result<StringArray> {
    Ok(crate::output::to_json(a)?
        .into_iter()
        .map(|j| match j {
            serde_json::Value::Null => None,
            serde_json::Value::String(s) => Some(s),
            j => Some(j.to_string()),
        })
        .collect())
}

fn is_nested(dt: &DataType) -> bool {
    matches!(json_type(dt), "array" | "object")
}

/// A value inside `"\(...)"`, as in jq: strings as they are, `null` as
/// "null", everything else as `tostring`.
fn interp_text(a: &ArrayRef) -> Result<StringArray> {
    let s = tostring(a)?;
    let s = cast(s.as_ref(), &DataType::Utf8)?;
    Ok(s.as_string::<i32>()
        .iter()
        .map(|v| Some(v.unwrap_or("null")))
        .collect())
}

pub fn tostring(a: &ArrayRef) -> Result<ArrayRef> {
    let a = norm(a)?;
    if a.data_type() == &DataType::Utf8 {
        return Ok(a);
    }
    if is_nested(a.data_type()) {
        return Ok(Arc::new(json_text(&a)?));
    }
    if (a.data_type().is_primitive() || a.data_type() == &DataType::Boolean)
        && let Ok(s) = cast(a.as_ref(), &DataType::Utf8)
    {
        return Ok(s);
    }
    let fmt = ArrayFormatter::try_new(a.as_ref(), &FormatOptions::default())?;
    let out: StringArray = (0..a.len())
        .map(|i| a.is_valid(i).then(|| fmt.value(i).to_string()))
        .collect();
    Ok(Arc::new(out))
}

fn tonumber(a: &ArrayRef) -> Result<ArrayRef> {
    let a = norm(a)?;
    let dt = a.data_type();
    if is_number(dt) || dt == &DataType::Null {
        return Ok(a);
    }
    ensure!(dt == &DataType::Utf8, "cannot convert {dt} to a number");
    cast_strict(&a, &DataType::Int64)
        .or_else(|_| cast_strict(&a, &DataType::Float64))
        .map_err(|_| {
            let bad = a
                .as_string::<i32>()
                .iter()
                .flatten()
                .find(|s| s.trim().parse::<f64>().is_err())
                .unwrap_or("");
            anyhow!("cannot parse {bad:?} as a number")
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;

    fn eval(src: &str, dot: ArrayRef) -> ArrayRef {
        let e = parse(src).unwrap();
        let n = dot.len();
        eval_col(&e, &dot).unwrap().into_array(n).unwrap()
    }

    fn ints(v: Vec<Option<i64>>) -> ArrayRef {
        Arc::new(Int64Array::from(v))
    }

    #[test]
    fn arithmetic_and_promotion() {
        let a = ints(vec![Some(1), None, Some(3)]);
        let r = eval(". * 2 + 1", a.clone());
        assert_eq!(
            r.as_primitive::<Int64Type>().iter().collect::<Vec<_>>(),
            vec![Some(3), None, Some(7)]
        );
        let r = eval(". / 2", a.clone());
        assert_eq!(
            r.as_primitive::<Float64Type>().iter().collect::<Vec<_>>(),
            vec![Some(0.5), None, Some(1.5)]
        );
        let r = eval(". + 0.5", a);
        assert_eq!(r.data_type(), &DataType::Float64);
    }

    #[test]
    fn null_comparisons_follow_jq() {
        let a = ints(vec![Some(1), None]);
        let r = eval(". == null", a.clone());
        assert_eq!(
            r.as_boolean().iter().collect::<Vec<_>>(),
            vec![Some(false), Some(true)]
        );
        let r = eval(". > 0", a.clone());
        assert_eq!(
            r.as_boolean().iter().collect::<Vec<_>>(),
            vec![Some(true), Some(false)]
        );
        let r = eval(". < 5", a);
        assert_eq!(
            r.as_boolean().iter().collect::<Vec<_>>(),
            vec![Some(true), Some(true)]
        );
    }

    #[test]
    fn alternative_and_if() {
        let a = ints(vec![Some(1), None]);
        let r = eval(". // 9", a.clone());
        assert_eq!(
            r.as_primitive::<Int64Type>().iter().collect::<Vec<_>>(),
            vec![Some(1), Some(9)]
        );
        let r = eval(
            r#"if . == null then "none" elif . > 0 then "pos" else "neg" end"#,
            a,
        );
        assert_eq!(
            r.as_string::<i32>().iter().collect::<Vec<_>>(),
            vec![Some("pos"), Some("none")]
        );
    }

    #[test]
    fn string_functions() {
        let s: ArrayRef = Arc::new(StringArray::from(vec![Some("Hello World"), None]));
        let r = eval("ascii_downcase", s.clone());
        assert_eq!(r.as_string::<i32>().value(0), "hello world");
        let r = eval(r#"test("^h"; "i")"#, s.clone());
        assert_eq!(
            r.as_boolean().iter().collect::<Vec<_>>(),
            vec![Some(true), None]
        );
        let r = eval(r#"gsub("o"; "0")"#, s.clone());
        assert_eq!(r.as_string::<i32>().value(0), "Hell0 W0rld");
        let r = eval(r#". + "!""#, s.clone());
        assert_eq!(r.as_string::<i32>().value(0), "Hello World!");
        let r = eval(r#"split(" ") | length"#, s.clone());
        assert_eq!(r.as_primitive::<Int64Type>().value(0), 2);
        let r = eval(r#"split(" ") | join("-")"#, s.clone());
        assert_eq!(r.as_string::<i32>().value(0), "Hello-World");
        let r = eval(r#"startswith("He")"#, s);
        assert!(r.as_boolean().value(0));
    }

    #[test]
    fn tonumber_errors_on_garbage() {
        let s: ArrayRef = Arc::new(StringArray::from(vec!["1", "x"]));
        let e = parse("tonumber").unwrap();
        let err = eval_col(&e, &s).unwrap_err().to_string();
        assert!(err.contains("\"x\""), "{err}");
        let ok: ArrayRef = Arc::new(StringArray::from(vec!["1", "2.5"]));
        assert_eq!(eval("tonumber", ok).data_type(), &DataType::Float64);
    }
}
