//! The filter language end to end: each filter run by the binary on the
//! sample data, with its exact output.

mod common;

use std::path::PathBuf;

use assert_cmd::Command;
use tempfile::TempDir;

use common::sample;

fn aq() -> Command {
    Command::cargo_bin("aq").unwrap()
}

fn input() -> (TempDir, PathBuf) {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("people.arrow");
    sample::write_file(&path, &sample::people(), 4);
    (dir, path)
}

/// Run each filter with `-c` and compare its output lines.
fn check(cases: &[(&str, &[&str])]) {
    let (_dir, path) = input();
    let mut failures = Vec::new();
    for (filter, want) in cases {
        let out = aq().args(["-c", "--", filter]).arg(&path).output().unwrap();
        let got = String::from_utf8_lossy(&out.stdout);
        let got: Vec<&str> = got.lines().collect();
        if !out.status.success() || got != *want {
            failures.push(format!(
                "{filter}\n   want {want:?}\n    got {got:?} {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
fn paths_and_indexes() {
    check(&[
        (
            ".name",
            &[
                "\"Alice\"",
                "\"Bob\"",
                "\"Carol\"",
                "\"Dave\"",
                "\"Eve\"",
                "null",
            ],
        ),
        (
            ".address.city",
            &[
                "\"Dublin\"",
                "\"Austin\"",
                "\"Cork\"",
                "\"Lyon\"",
                "\"Boston\"",
                "\"Galway\"",
            ],
        ),
        (
            ".tags[0]",
            &[
                "\"admin\"",
                "\"dev\"",
                "null",
                "\"ops\"",
                "\"sales\"",
                "null",
            ],
        ),
        (
            ".tags[-1]",
            &["\"dev\"", "\"dev\"", "null", "\"dev\"", "\"sales\"", "null"],
        ),
        (".[1] | .name", &["\"Bob\""]),
        (".[-1] | .id", &["6"]),
        (".[1:3] | .id", &["2", "3"]),
        (".[-2:] | .id", &["5", "6"]),
        (".[:2] | .id", &["1", "2"]),
        (".[\"name\"] | .[0:1] | length", &["5"]),
        (".\"name\" | head(1)", &["\"Alice\""]),
        (
            "{\"full name\": .name, \"a b\": 1} | head(1)",
            &[r#"{"full name":"Alice","a b":1}"#],
        ),
        (
            "{name, city: .address.city} | head(1)",
            &[r#"{"name":"Alice","city":"Dublin"}"#],
        ),
    ]);
}

#[test]
fn operators() {
    check(&[
        (".id + 1 | head(2)", &["2", "3"]),
        (".age * 2 - 1 | head(2)", &["67", "55"]),
        (".id / 2 | head(2)", &["0.5", "1.0"]),
        (".id % 4 | tail(2)", &["1", "2"]),
        ("-.id | head(2)", &["-1", "-2"]),
        ("-2.5 | abs", &["2.5"]),
        (
            ".score // 0",
            &["88.5", "92.0", "0.0", "75.25", "60.0", "99.0"],
        ),
        (
            ".age > 30",
            &["true", "false", "true", "false", "true", "true"],
        ),
        (
            ".name == null",
            &["false", "false", "false", "false", "false", "true"],
        ),
        (
            ".country != \"IE\" and .age > 30",
            &["false", "false", "false", "false", "true", "false"],
        ),
        (
            ".age < 30 or .score > 90",
            &["false", "true", "false", "true", "false", "true"],
        ),
        (
            ".age | not",
            &["false", "false", "false", "true", "false", "false"],
        ),
        (
            "if .age == null then \"?\" elif .age > 40 then \"old\" else \"young\" end",
            &[
                "\"young\"",
                "\"young\"",
                "\"old\"",
                "\"?\"",
                "\"young\"",
                "\"old\"",
            ],
        ),
        (
            ".name | if . == \"Bob\" then \"B\" end",
            &[
                "\"Alice\"",
                "\"B\"",
                "\"Carol\"",
                "\"Dave\"",
                "\"Eve\"",
                "null",
            ],
        ),
        (
            "\"\\(.name) (\\(.age))\" | head(2)",
            &["\"Alice (34)\"", "\"Bob (28)\""],
        ),
        // comments run to the end of the line
        ("select(.age > 30) # adults\n| .id", &["1", "3", "5", "6"]),
        // literals
        ("null", &["null"]),
        ("true", &["true"]),
        ("42", &["42"]),
        ("\"s\"", &["\"s\""]),
        ("-1.5", &["-1.5"]),
    ]);
}

#[test]
fn string_functions() {
    check(&[
        (".name | ascii_downcase | head(1)", &["\"alice\""]),
        (".name | ascii_upcase | head(1)", &["\"ALICE\""]),
        ("\"  pad \" | trim", &["\"pad\""]),
        ("\"  pad \" | ltrim", &["\"pad \""]),
        ("\"  pad \" | rtrim", &["\"  pad\""]),
        (
            ".address.zip | ltrimstr(\"0\")",
            &[
                "\"D02\"",
                "\"73301\"",
                "null",
                "\"69001\"",
                "\"2108\"",
                "null",
            ],
        ),
        (
            ".name | rtrimstr(\"e\")",
            &[
                "\"Alic\"",
                "\"Bob\"",
                "\"Carol\"",
                "\"Dav\"",
                "\"Ev\"",
                "null",
            ],
        ),
        (
            ".name | startswith(\"A\")",
            &["true", "false", "false", "false", "false", "null"],
        ),
        (
            ".name | endswith(\"e\")",
            &["true", "false", "false", "true", "true", "null"],
        ),
        (
            ".name | contains(\"o\")",
            &["false", "true", "true", "false", "false", "null"],
        ),
        (
            ".name | test(\"^[a-c]\"; \"i\")",
            &["true", "true", "true", "false", "false", "null"],
        ),
        (
            ".name | sub(\"[aeiou]\"; \"_\")",
            &[
                "\"Al_ce\"",
                "\"B_b\"",
                "\"C_rol\"",
                "\"D_ve\"",
                "\"Ev_\"",
                "null",
            ],
        ),
        (
            ".name | gsub(\"[aeiou]\"; \"_\")",
            &[
                "\"Al_c_\"",
                "\"B_b\"",
                "\"C_r_l\"",
                "\"D_v_\"",
                "\"Ev_\"",
                "null",
            ],
        ),
        ("\"a,b,,c\" | split(\",\")", &[r#"["a","b","","c"]"#]),
        (
            ".tags | join(\"+\")",
            &[
                "\"admin+dev\"",
                "\"dev\"",
                "\"\"",
                "\"ops+dev\"",
                "\"sales\"",
                "\"\"",
            ],
        ),
        (".age | tostring | head(1)", &["\"34\""]),
        (".tags | tostring | head(1)", &[r#""[\"admin\",\"dev\"]""#]),
        ("\"42\" | tonumber", &["42"]),
    ]);
}

#[test]
fn value_functions() {
    check(&[
        (".tags | length", &["2", "1", "0", "2", "1", "0"]),
        (
            ".tags | has(1)",
            &["true", "false", "false", "true", "false", "false"],
        ),
        (
            ".address | has(\"zip\")",
            &["true", "true", "true", "true", "true", "true"],
        ),
        (
            ".score | type",
            &[
                "\"number\"",
                "\"number\"",
                "\"null\"",
                "\"number\"",
                "\"number\"",
                "\"number\"",
            ],
        ),
        (".tags | type | head(1)", &["\"array\""]),
        (".address | type | head(1)", &["\"object\""]),
        (
            ".score | floor",
            &["88.0", "92.0", "null", "75.0", "60.0", "99.0"],
        ),
        (
            ".score | ceil",
            &["89.0", "92.0", "null", "76.0", "60.0", "99.0"],
        ),
        (
            ".score | round",
            &["89.0", "92.0", "null", "75.0", "60.0", "99.0"],
        ),
        ("16 | sqrt", &["4.0"]),
        (".age | cast(\"Int8\") | head(1)", &["34"]),
        (".joined | cast(\"Utf8\") | head(1)", &["\"2024-01-15\""]),
        (".name | try_cast(\"Int32\") | head(1)", &["null"]),
        ("{id} | rename({id: \"ID\"}) | head(1)", &[r#"{"ID":1}"#]),
    ]);
}

#[test]
fn dates_and_times() {
    check(&[
        (
            ".joined | year",
            &["2024", "2023", "2022", "2024", "2022", "2019"],
        ),
        (".last_login | hour", &["16", "6", "null", "20", "9", "23"]),
        // 0 = Sunday
        (".joined | weekday", &["1", "4", "6", "1", "1", "0"]),
        (
            ".joined | dayofyear",
            &["15", "152", "8", "78", "108", "104"],
        ),
        (
            ".joined | strftime(\"%d %b %Y\")",
            &[
                "\"15 Jan 2024\"",
                "\"01 Jun 2023\"",
                "\"08 Jan 2022\"",
                "\"18 Mar 2024\"",
                "\"18 Apr 2022\"",
                "\"14 Apr 2019\"",
            ],
        ),
        (
            ".last_login | todate | head(1)",
            &["\"2024-05-29T16:26:40Z\""],
        ),
        ("1700000000 | todate", &["\"2023-11-14T22:13:20Z\""]),
        // strings compare as dates and timestamps
        (
            ".joined > \"2023-01-01\"",
            &["true", "true", "false", "true", "false", "false"],
        ),
        // null sorts before everything
        (
            ".last_login < \"2024-06-15T00:00:00Z\"",
            &["true", "true", "true", "false", "false", "false"],
        ),
    ]);
}

#[test]
fn table_operations() {
    check(&[
        (
            "select(.country == \"IE\") | .name",
            &["\"Alice\"", "\"Carol\"", "null"],
        ),
        ("select(.tags | length > 1) | .id", &["1", "4"]),
        ("map(.age + 1) | head(2)", &["35", "29"]),
        (
            "map({name, n: (.tags | length)}) | head(2)",
            &[r#"{"name":"Alice","n":2}"#, r#"{"name":"Bob","n":1}"#],
        ),
        ("sort_by(.age) | .id", &["4", "2", "5", "1", "3", "6"]),
        ("sort_by(.age; desc) | .id", &["6", "3", "1", "5", "2", "4"]),
        (
            "sort_by(.country, .age) | .id",
            &["4", "1", "3", "6", "2", "5"],
        ),
        (
            "sort_by(.country; desc) | .id",
            &["2", "5", "1", "3", "6", "4"],
        ),
        ("sort | .id", &["1", "2", "3", "4", "5", "6"]),
        (
            "unique_by(.country) | .country",
            &["\"FR\"", "\"IE\"", "\"US\""],
        ),
        ("unique | length", &["6"]),
        ("min_by(.age) | .name", &["\"Dave\""]),
        ("max_by(.score) | .name", &["null"]),
        ("head(2) | .id", &["1", "2"]),
        ("limit(2) | .id", &["1", "2"]),
        ("limit(2; .id)", &["1", "2"]),
        ("tail(2) | .id", &["5", "6"]),
        ("first | .id", &["1"]),
        ("last | .id", &["6"]),
        ("first(.name)", &["\"Alice\""]),
        ("last(.name)", &["null"]),
        ("reverse | .id", &["6", "5", "4", "3", "2", "1"]),
        ("length", &["6"]),
        (
            "keys",
            &[r#"["address","age","country","id","joined","last_login","name","score","tags"]"#],
        ),
        (
            "keys_unsorted",
            &[r#"["id","name","age","country","score","tags","address","joined","last_login"]"#],
        ),
        (
            "columns",
            &[r#"["id","name","age","country","score","tags","address","joined","last_login"]"#],
        ),
    ]);
}

#[test]
fn aggregates_and_groups() {
    check(&[
        (
            "{n: count, ages: count(.age), total: sum(.age), lo: min(.age), hi: max(.age), avg: mean(.score)}",
            &[r#"{"n":6,"ages":5,"total":190,"lo":28,"hi":52,"avg":82.95}"#],
        ),
        ("avg(.age)", &["38.0"]),
        ("count_distinct(.country)", &["3"]),
        ("any(.age > 50)", &["true"]),
        ("all(.age > 20)", &["false"]),
        (".age | max", &["52"]),
        (".name | min", &["\"Alice\""]),
        // aggregates are broadcast inside select and map
        (
            "select(.score > mean(.score)) | .name",
            &["\"Alice\"", "\"Bob\"", "null"],
        ),
        ("map(.age - mean(.age)) | head(2)", &["-4.0", "-10.0"]),
        (
            "group_by(.country) | {country, n: count, oldest: max(.age)}",
            &[
                r#"{"country":"FR","n":1,"oldest":null}"#,
                r#"{"country":"IE","n":3,"oldest":52}"#,
                r#"{"country":"US","n":2,"oldest":31}"#,
            ],
        ),
        ("group_by(.country) | length", &["3"]),
        ("group_by(.country) | map(length)", &["1", "3", "2"]),
        (
            "group_by(.country) | map({k: .[0].country, n: length})",
            &[
                r#"{"k":"FR","n":1}"#,
                r#"{"k":"IE","n":3}"#,
                r#"{"k":"US","n":2}"#,
            ],
        ),
        (
            "group_by(.country) | select(count > 1) | {country}",
            &[r#"{"country":"IE"}"#, r#"{"country":"US"}"#],
        ),
        ("group_by(.country) | first | .country", &["\"FR\""]),
    ]);
}

#[test]
fn filters_can_be_given_after_double_dash() {
    // A filter starting with `-` would be taken for a flag.
    let (_dir, path) = input();
    aq().args(["-c", "-.id | head(1)"])
        .arg(&path)
        .assert()
        .code(2);
    aq().args(["-c", "--", "-.id | head(1)"])
        .arg(&path)
        .assert()
        .success()
        .stdout("-1\n");
}

#[test]
fn raw_output_writes_strings_as_they_are() {
    let (_dir, path) = input();
    aq().args(["-r", "\"\\(.id)\\t\\(.name)\" | head(2)"])
        .arg(&path)
        .assert()
        .success()
        .stdout("1\tAlice\n2\tBob\n");
    // non-strings are still JSON
    aq().args(["-r", "-c", "{id} | head(1)"])
        .arg(&path)
        .assert()
        .success()
        .stdout("{\"id\":1}\n");
    aq().args(["-r", ".name | tail(1)"])
        .arg(&path)
        .assert()
        .success()
        .stdout("null\n");
}
