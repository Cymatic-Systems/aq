//! End-to-end evaluator tests on an in-memory table.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, Float64Array, Int64Array, ListBuilder, RecordBatch, StringArray, StringBuilder,
    StructArray,
};
use arrow::datatypes::{DataType, Field};

use super::{Value, eval};
use crate::output::{OutputOptions, write_value};
use crate::parser::parse;

fn people() -> RecordBatch {
    let name: ArrayRef = Arc::new(StringArray::from(vec![
        Some("alice"),
        Some("bob"),
        Some("carol"),
        Some("dave"),
        None,
    ]));
    let age: ArrayRef = Arc::new(Int64Array::from(vec![
        Some(34),
        Some(28),
        Some(45),
        None,
        Some(28),
    ]));
    let country: ArrayRef = Arc::new(StringArray::from(vec!["IE", "US", "IE", "FR", "US"]));
    let score: ArrayRef = Arc::new(Float64Array::from(vec![1.5, 2.0, 3.5, 4.0, 0.5]));
    let mut tags = ListBuilder::new(StringBuilder::new());
    for t in [&["a", "b"][..], &[], &["c"], &["a"], &[]] {
        for s in t {
            tags.values().append_value(s);
        }
        tags.append(true);
    }
    let tags: ArrayRef = Arc::new(tags.finish());
    let city: ArrayRef = Arc::new(StringArray::from(vec![
        "Dublin", "NYC", "Cork", "Paris", "LA",
    ]));
    let address: ArrayRef = Arc::new(StructArray::from(vec![(
        Arc::new(Field::new("city", DataType::Utf8, false)),
        city,
    )]));
    RecordBatch::try_from_iter([
        ("name", name),
        ("age", age),
        ("country", country),
        ("score", score),
        ("tags", tags),
        ("address", address),
    ])
    .unwrap()
}

fn run_opts(filter: &str, opts: OutputOptions) -> Result<String, String> {
    let e = parse(filter).map_err(|e| e.to_string())?;
    let v = eval(&e, Value::from_batch(people())).map_err(|e| format!("{e:#}"))?;
    let mut out = Vec::new();
    write_value(&v, opts, &mut out).map_err(|e| e.to_string())?;
    Ok(String::from_utf8(out).unwrap())
}

/// Run a filter and return compact JSON lines.
fn run(filter: &str) -> String {
    run_opts(
        filter,
        OutputOptions {
            compact: true,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("{filter}: {e}"))
    .trim_end()
    .to_string()
}

fn run_err(filter: &str) -> String {
    run_opts(filter, OutputOptions::default()).unwrap_err()
}

#[test]
fn identity_and_paths() {
    assert_eq!(
        run(".[0]"),
        r#"{"name":"alice","age":34,"country":"IE","score":1.5,"tags":["a","b"],"address":{"city":"Dublin"}}"#
    );
    assert_eq!(
        run(".name"),
        "\"alice\"\n\"bob\"\n\"carol\"\n\"dave\"\nnull"
    );
    assert_eq!(run(".[] | .address.city | head(2)"), "\"Dublin\"\n\"NYC\"");
    assert_eq!(run(".tags[0]"), "\"a\"\nnull\n\"c\"\n\"a\"\nnull");
    assert_eq!(run(".tags[-1] | head(1)"), "\"b\"");
    assert_eq!(run(".tags | .[]"), "\"a\"\n\"b\"\n\"c\"\n\"a\"");
    assert_eq!(run(".[1:3] | .name"), "\"bob\"\n\"carol\"");
    assert_eq!(run(".[99]"), "null");
}

#[test]
fn select_and_project() {
    assert_eq!(
        run("select(.age > 30) | {name, age}"),
        "{\"name\":\"alice\",\"age\":34}\n{\"name\":\"carol\",\"age\":45}"
    );
    assert_eq!(run("select(.age == null) | .name"), "\"dave\"");
    assert_eq!(
        run(r#"select(.country == "US" and .name != null) | .name"#),
        "\"bob\""
    );
    assert_eq!(
        run(r#"select(.name | test("^[ab]")) | .name"#),
        "\"alice\"\n\"bob\""
    );
    assert_eq!(
        run("{n: .name // \"?\", double: .age * 2} | .[4]"),
        "{\"n\":\"?\",\"double\":56}"
    );
    assert_eq!(
        run("map(select(.score > 3)) | .name"),
        "\"carol\"\n\"dave\""
    );
}

#[test]
fn sorting_and_slicing() {
    assert_eq!(
        run("sort_by(.age) | .name"),
        "\"dave\"\n\"bob\"\nnull\n\"alice\"\n\"carol\""
    );
    assert_eq!(run("sort_by(.age; desc) | first | .name"), "\"carol\"");
    assert_eq!(
        run("sort_by(.country, .score) | .name"),
        "\"dave\"\n\"alice\"\n\"carol\"\nnull\n\"bob\""
    );
    assert_eq!(run("reverse | head(2) | .country"), "\"US\"\n\"FR\"");
    assert_eq!(run("tail(1) | .score"), "0.5");
    assert_eq!(
        run("unique_by(.country) | .country"),
        "\"FR\"\n\"IE\"\n\"US\""
    );
    assert_eq!(run(".age | unique"), "null\n28\n34\n45");
    assert_eq!(run("last | .name"), "null");
    assert_eq!(run("limit(1; .country)"), "\"IE\"");
}

#[test]
fn aggregates() {
    assert_eq!(run("length"), "5");
    assert_eq!(run("count"), "5");
    assert_eq!(run("count(.age)"), "4");
    assert_eq!(run("sum(.age)"), "135");
    assert_eq!(run(".age | max"), "45");
    assert_eq!(run("min(.name)"), "\"alice\"");
    assert_eq!(run("mean(.score)"), "2.3");
    assert_eq!(
        run("{n: count, total: sum(.score)}"),
        "{\"n\":5,\"total\":11.5}"
    );
    assert_eq!(
        run("select(.score > mean(.score)) | .name"),
        "\"carol\"\n\"dave\""
    );
    assert_eq!(
        run("map({name, diff: .score - mean(.score)}) | .[0]"),
        "{\"name\":\"alice\",\"diff\":-0.7999999999999998}"
    );
}

#[test]
fn grouping() {
    assert_eq!(
        run("group_by(.country) | {country, n: count, avg: mean(.score)}"),
        "{\"country\":\"FR\",\"n\":1,\"avg\":4.0}\n{\"country\":\"IE\",\"n\":2,\"avg\":2.5}\n{\"country\":\"US\",\"n\":2,\"avg\":1.25}"
    );
    // jq style
    assert_eq!(
        run("group_by(.country) | map({c: .[0].country, n: length})"),
        "{\"c\":\"FR\",\"n\":1}\n{\"c\":\"IE\",\"n\":2}\n{\"c\":\"US\",\"n\":2}"
    );
    assert_eq!(run("group_by(.country) | length"), "3");
    assert_eq!(
        run("group_by(.country) | select(length > 1) | map(.country)"),
        "\"IE\"\n\"US\""
    );
    assert_eq!(run("group_by(.age) | .[0] | .name"), "\"dave\"");
    assert_eq!(run("group_by(.country) | first | .name"), "\"dave\"");
    assert_eq!(
        run("group_by(.country) | map(sort_by(.score; desc) | first) | .name"),
        "\"dave\"\n\"carol\"\n\"bob\""
    );
    assert_eq!(
        run("group_by(.country) | head(1)"),
        r#"[{"name":"dave","age":null,"country":"FR","score":4.0,"tags":["a"],"address":{"city":"Paris"}}]"#
    );
}

#[test]
fn meta() {
    assert_eq!(
        run("keys"),
        r#"["address","age","country","name","score","tags"]"#
    );
    assert_eq!(
        run("columns"),
        r#"["name","age","country","score","tags","address"]"#
    );
    assert_eq!(run("columns | length"), "6");
    assert_eq!(run("columns | .[1]"), "\"age\"");
    assert_eq!(run("columns | .[] | ascii_upcase | head(1)"), "\"NAME\"");
    assert_eq!(
        run("schema | select(.name == \"tags\") | .type"),
        "\"List(Utf8)\""
    );
}

#[test]
fn raw_and_slurp() {
    let raw = OutputOptions {
        raw: true,
        ..Default::default()
    };
    assert_eq!(run_opts(".country | head(2)", raw).unwrap(), "IE\nUS\n");
    let slurp = OutputOptions {
        slurp: true,
        compact: true,
        ..Default::default()
    };
    assert_eq!(run_opts(".age | head(3)", slurp).unwrap(), "[34,28,45]\n");
}

#[test]
fn table_output() {
    let t = OutputOptions {
        table: true,
        ..Default::default()
    };
    let out = run_opts("{name, age} | head(2)", t).unwrap();
    assert!(out.contains("| name  | age |"), "{out}");
    assert!(out.contains("| alice | 34  |"), "{out}");
    let out = run_opts(".country | head(1)", t).unwrap();
    assert!(out.contains("| country |"), "{out}");
}

#[test]
fn errors() {
    assert!(run_err(".nope").contains("no field named \"nope\""));
    assert!(run_err(".name + 1").contains("cannot apply `+`"));
    assert!(run_err("frobnicate").contains("unknown function"));
    assert!(run_err("{x: select(.a)}").contains("top level"));
    assert!(run_err(".name | tonumber").contains("cannot parse"));
}
