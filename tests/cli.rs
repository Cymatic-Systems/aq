//! End-to-end tests of the `aq` binary.

mod common;

use std::path::PathBuf;

use arrow::ipc::CompressionType;
use arrow::ipc::writer::IpcWriteOptions;
use assert_cmd::Command;
use predicates::prelude::*;
use tempfile::TempDir;

use common::sample;

struct Fixture {
    _dir: TempDir,
    file: PathBuf,
    stream: PathBuf,
}

/// Sample data written in both IPC formats, split across several batches.
fn fixture() -> Fixture {
    let dir = TempDir::new().unwrap();
    let batch = sample::people();
    let file = dir.path().join("people.arrow");
    let stream = dir.path().join("people.arrows");
    sample::write_file(&file, &batch, 4);
    sample::write_stream(&stream, &batch, 4);
    Fixture {
        _dir: dir,
        file,
        stream,
    }
}

fn aq() -> Command {
    Command::cargo_bin("aq").unwrap()
}

fn stdout_of(args: &[&str], input: &PathBuf) -> String {
    let out = aq().args(args).arg(input).output().unwrap();
    assert!(
        out.status.success(),
        "aq {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn file_and_stream_formats_agree() {
    let f = fixture();
    let a = stdout_of(&["-c", "."], &f.file);
    let b = stdout_of(&["-c", "."], &f.stream);
    assert_eq!(a, b);
    assert_eq!(a.lines().count(), 6);
    assert_eq!(
        a.lines().next().unwrap(),
        r#"{"id":1,"name":"Alice","age":34,"country":"IE","score":88.5,"tags":["admin","dev"],"address":{"city":"Dublin","zip":"D02"},"joined":"2024-01-15","last_login":"2024-05-29T16:26:40Z"}"#
    );
}

#[test]
fn reads_stdin_in_both_formats() {
    let f = fixture();
    for input in [&f.file, &f.stream] {
        aq().arg("length")
            .pipe_stdin(input)
            .unwrap()
            .assert()
            .success()
            .stdout("6\n");
        aq().args(["length", "-"])
            .pipe_stdin(input)
            .unwrap()
            .assert()
            .success()
            .stdout("6\n");
    }
}

#[test]
fn reads_compressed_ipc() {
    let f = fixture();
    let expected = stdout_of(&["-c", "."], &f.file);
    let batch = sample::people();
    for codec in [CompressionType::LZ4_FRAME, CompressionType::ZSTD] {
        let opts = || {
            IpcWriteOptions::default()
                .try_with_compression(Some(codec))
                .unwrap()
        };
        let file = f._dir.path().join(format!("people-{codec:?}.arrow"));
        let stream = f._dir.path().join(format!("people-{codec:?}.arrows"));
        sample::write_file_with(&file, &batch, 4, opts());
        sample::write_stream_with(&stream, &batch, 4, opts());
        assert_eq!(stdout_of(&["-c", "."], &file), expected, "{codec:?} file");
        assert_eq!(
            stdout_of(&["-c", "."], &stream),
            expected,
            "{codec:?} stream"
        );
    }
}

#[test]
fn multiple_files_are_concatenated() {
    let f = fixture();
    aq().args(["length"])
        .arg(&f.file)
        .arg(&f.stream)
        .assert()
        .success()
        .stdout("12\n");
}

#[test]
fn file_only_argument_means_identity() {
    let f = fixture();
    let out = aq().arg(&f.file).output().unwrap();
    assert!(out.status.success());
    assert!(
        String::from_utf8(out.stdout)
            .unwrap()
            .starts_with("{\n  \"id\": 1,")
    );
}

#[test]
fn filter_pipeline() {
    let f = fixture();
    let out = stdout_of(
        &[
            "-c",
            "select(.age > 30) | {name, age} | sort_by(.age; desc) | head(2)",
        ],
        &f.file,
    );
    assert_eq!(
        out,
        "{\"name\":null,\"age\":52}\n{\"name\":\"Carol\",\"age\":45}\n"
    );
}

#[test]
fn raw_output() {
    let f = fixture();
    let out = stdout_of(&["-r", ".address.city | ascii_upcase | head(2)"], &f.stream);
    assert_eq!(out, "DUBLIN\nAUSTIN\n");
}

#[test]
fn temporal_comparisons() {
    let f = fixture();
    let out = stdout_of(
        &["-r", r#"select(.joined >= "2024-01-01") | .name"#],
        &f.file,
    );
    assert_eq!(out, "Alice\nDave\n");
    let out = stdout_of(
        &[
            "-r",
            r#"select(.last_login < "2024-06-15T00:00:00Z") | .name"#,
        ],
        &f.file,
    );
    // Like jq, null sorts before every value, so Carol (null last_login) matches.
    assert_eq!(out, "Alice\nBob\nCarol\n");
    let out = stdout_of(
        &[
            "-r",
            r#"select(.last_login != null and .last_login < "2024-06-15T00:00:00Z") | .name"#,
        ],
        &f.file,
    );
    assert_eq!(out, "Alice\nBob\n");
}

#[test]
fn group_by_aggregates() {
    let f = fixture();
    let out = stdout_of(
        &[
            "-c",
            "group_by(.country) | {country, n: count, avg_age: mean(.age), best: max(.score)}",
        ],
        &f.file,
    );
    assert_eq!(
        out,
        concat!(
            "{\"country\":\"FR\",\"n\":1,\"avg_age\":null,\"best\":75.25}\n",
            "{\"country\":\"IE\",\"n\":3,\"avg_age\":43.666666666666664,\"best\":99.0}\n",
            "{\"country\":\"US\",\"n\":2,\"avg_age\":29.5,\"best\":92.0}\n",
        )
    );
}

#[test]
fn table_output() {
    let f = fixture();
    let out = stdout_of(&["-t", "{id, name} | head(2)"], &f.file);
    assert_eq!(
        out,
        "+----+-------+\n| id | name  |\n+----+-------+\n| 1  | Alice |\n| 2  | Bob   |\n+----+-------+\n"
    );
}

#[test]
fn slurp_output() {
    let f = fixture();
    let out = stdout_of(&["-s", "-c", ".id"], &f.file);
    assert_eq!(out, "[1,2,3,4,5,6]\n");
}

#[test]
fn schema_flag() {
    let f = fixture();
    let out = stdout_of(&["--schema", "-c"], &f.file);
    let first = out.lines().next().unwrap();
    assert_eq!(
        first,
        r#"{"name":"id","type":"Int32","nullable":false,"metadata":{}}"#
    );
    assert_eq!(out.lines().count(), 9);
    assert!(
        out.contains(r#""type":"Timestamp(ms, \"UTC\")""#) || out.contains("Timestamp("),
        "{out}"
    );
}

#[test]
fn syntax_error_exits_3_with_caret() {
    let f = fixture();
    aq().arg("select(.a > ")
        .arg(&f.file)
        .assert()
        .code(3)
        .stderr(predicate::str::contains("syntax error").and(predicate::str::contains("^")));
}

#[test]
fn runtime_errors_exit_5() {
    let f = fixture();
    aq().arg(".nope")
        .arg(&f.file)
        .assert()
        .code(5)
        .stderr(predicate::str::contains("no field named \"nope\""));
    aq().args([".", "/definitely/not/here.arrow"])
        .assert()
        .code(5)
        .stderr(predicate::str::contains("/definitely/not/here.arrow"));
    aq().arg(".")
        .write_stdin("this is not arrow")
        .assert()
        .code(5)
        .stderr(predicate::str::contains(
            "not JSON, or an Arrow IPC file or stream",
        ));
}

#[test]
fn mismatched_schemas_are_rejected() {
    let f = fixture();
    let other = f._dir.path().join("other.arrow");
    let batch = sample::people().project(&[0, 1]).unwrap();
    sample::write_file(&other, &batch, 10);
    aq().arg(".")
        .arg(&f.file)
        .arg(&other)
        .assert()
        .code(5)
        .stderr(predicate::str::contains("does not match"));
}

#[test]
fn color_flags() {
    let f = fixture();
    let run = |flags: &[&str]| {
        let mut args = vec!["-c", "first | {name, age}"];
        args.extend_from_slice(flags);
        stdout_of(&args, &f.file)
    };
    // not a terminal: plain by default
    assert_eq!(run(&[]), "{\"name\":\"Alice\",\"age\":34}\n");
    let colored = run(&["-C"]);
    assert!(colored.contains("\x1b[34;1m\"name\"\x1b[0m"), "{colored:?}");
    assert!(
        colored.contains("\x1b[0;32m\"Alice\"\x1b[0m"),
        "{colored:?}"
    );
    assert!(colored.contains("\x1b[0;39m34\x1b[0m"), "{colored:?}");
    // the last of -C / -M wins
    assert_eq!(run(&["-C", "-M"]), run(&[]));
    assert_eq!(run(&["-M", "-C"]), colored);
    // raw strings are never coloured
    assert_eq!(
        stdout_of(&["-C", "-r", ".name | head(1)"], &f.file),
        "Alice\n"
    );
}

#[test]
fn csv_and_tsv_output() {
    let f = fixture();
    let q = "select(.id == 1 or .id == 3) | {id, name, score, tags, address, last_login}";
    assert_eq!(
        stdout_of(&["-o", "csv", q], &f.file),
        concat!(
            "id,name,score,tags,address,last_login\n",
            r#"1,Alice,88.5,"[""admin"",""dev""]","{""city"":""Dublin"",""zip"":""D02""}",2024-05-29T16:26:40Z"#,
            "\n",
            r#"3,Carol,,[],"{""city"":""Cork"",""zip"":null}","#,
            "\n"
        )
    );
    assert_eq!(
        stdout_of(&["-o", "tsv", q], &f.file),
        concat!(
            "id\tname\tscore\ttags\taddress\tlast_login\n",
            "1\tAlice\t88.5\t[\"admin\",\"dev\"]\t{\"city\":\"Dublin\",\"zip\":\"D02\"}\t2024-05-29T16:26:40Z\n",
            "3\tCarol\t\t[]\t{\"city\":\"Cork\",\"zip\":null}\t\n"
        )
    );
    // a column gets its label as the header; quoting and escaping
    assert_eq!(
        stdout_of(
            &["-o", "csv", r#".name | head(1) | "a,\"\(.)\"\nb""#],
            &f.file
        ),
        "value\n\"a,\"\"Alice\"\"\nb\"\n"
    );
    assert_eq!(
        stdout_of(
            &["-o", "tsv", r#".name | head(1) | "a\t\(.)\\b\nc""#],
            &f.file
        ),
        "value\na\\tAlice\\\\b\\nc\n"
    );
    // after group_by, an object per group works; the groups themselves don't
    assert_eq!(
        stdout_of(
            &["-o", "csv", "group_by(.country) | {country, n: count}"],
            &f.file
        ),
        "country,n\nFR,1\nIE,3\nUS,2\n"
    );
    aq().args(["-o", "csv", "group_by(.country)"])
        .arg(&f.file)
        .assert()
        .code(5)
        .stderr(predicate::str::contains("CSV/TSV output needs a table"));
}

#[test]
fn arrow_output_round_trips() {
    let f = fixture();
    let dir = TempDir::new().unwrap();
    let out = dir.path().join("out.arrows");
    // An Arrow stream is a table, so a column comes back as a one-column table.
    for (filter, rows, same_as) in [
        (".", 6, "."),
        (
            "select(.country == \"IE\")",
            3,
            "select(.country == \"IE\")",
        ),
        (".name", 6, "{name}"),
    ] {
        let bytes = aq()
            .args(["-o", "arrow", filter])
            .arg(&f.file)
            .output()
            .unwrap();
        assert!(bytes.status.success(), "{filter}");
        std::fs::write(&out, &bytes.stdout).unwrap();
        assert_eq!(
            stdout_of(&["length"], &out),
            format!("{rows}\n"),
            "{filter}"
        );
        // same rows, same JSON, same types as querying the input directly
        assert_eq!(
            stdout_of(&["-c", "."], &out),
            stdout_of(&["-c", same_as], &f.file),
            "{filter}"
        );
    }
    let schema = |p: &PathBuf| stdout_of(&["--schema", "-c"], p);
    aq().args(["-o", "arrow", "."])
        .arg(&f.file)
        .output()
        .map(|o| std::fs::write(&out, o.stdout).unwrap())
        .unwrap();
    assert_eq!(schema(&out), schema(&f.file));
    // piped straight into another aq
    let piped = aq()
        .args(["-o", "arrow", "select(.age > 40)"])
        .arg(&f.file)
        .output()
        .unwrap()
        .stdout;
    aq().args(["-c", "{n: count}"])
        .write_stdin(piped)
        .assert()
        .success()
        .stdout("{\"n\":2}\n");
    aq().args(["-o", "arrow", "group_by(.country)"])
        .arg(&f.file)
        .assert()
        .code(5)
        .stderr(predicate::str::contains("Arrow output needs a table"));
}
