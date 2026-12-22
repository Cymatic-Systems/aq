//! Every function and operator, on a column of every kind of Arrow type,
//! through the binary: each either works or fails with a runtime error
//! (exit 5, `aq: error: ...`), and never panics. And every type can be
//! written in every output format.

mod common;

use std::path::{Path, PathBuf};
use std::process::Output;
use std::sync::Mutex;

use assert_cmd::cargo::CommandCargoExt;
use tempfile::TempDir;

use common::{sample, types};

fn input() -> (TempDir, PathBuf) {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("types.arrow");
    sample::write_file(&path, &types::all_types(), 2);
    (dir, path)
}

fn columns() -> Vec<String> {
    types::all_types()
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect()
}

fn run(args: &[String], path: &Path) -> Output {
    std::process::Command::cargo_bin("aq")
        .unwrap()
        .args(args)
        .arg(path)
        .output()
        .unwrap()
}

/// Run every command, a few at a time, and collect the descriptions of the
/// ones `check` objects to.
fn run_all(
    commands: Vec<Vec<String>>,
    path: &Path,
    check: impl Fn(&[String], &Output) -> Option<String> + Sync,
) -> Vec<String> {
    let queue = Mutex::new(commands);
    let problems = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let Some(args) = queue.lock().unwrap().pop() else {
                        break;
                    };
                    let out = run(&args, path);
                    if let Some(p) = check(&args, &out) {
                        problems.lock().unwrap().push(p);
                    }
                }
            });
        }
    });
    let mut problems = problems.into_inner().unwrap();
    problems.sort();
    problems
}

/// Filters applied to each column in turn.
const FILTERS: &[&str] = &[
    // value functions
    "length",
    "not",
    "ascii_downcase",
    "trim",
    "ltrimstr(\"a\")",
    "startswith(\"a\")",
    "test(\"a\"; \"i\")",
    "sub(\"a\"; \"b\")",
    "split(\",\")",
    "join(\",\")",
    "tostring",
    "tonumber",
    "floor",
    "round",
    "sqrt",
    "abs",
    "type",
    "has(\"p\")",
    "has(0)",
    "year",
    "hour",
    "strftime(\"%Y\")",
    "todate",
    "cast(\"Utf8\")",
    "try_cast(\"Int8\")",
    "cast(\"Int64\")",
    "rename({p: \"r\"})",
    // paths
    ".[0]",
    ".p",
    ".[]",
    // operators
    "-.",
    ". + .",
    ". - 1",
    ". * 2",
    ". / 2",
    ". % 2",
    ". == .",
    ". != null",
    ". < .",
    ". > 1",
    ". == \"a\"",
    ". // 1",
    ". and true",
    "if . then 1 else 2 end",
    "\"<\\(.)>\"",
    // table operations and aggregates
    "keys",
    "first",
    "reverse",
    "sort_by(.)",
    "sort_by(.; desc)",
    "unique_by(.)",
    "group_by(.) | map(length)",
    "min_by(.)",
    "max",
    "sum",
    "mean",
    "count",
    "describe",
    "{v: .}",
    "select(.)",
    "select(. == null)",
    "map(.)",
    "metadata",
    "field_metadata",
];

#[test]
fn no_filter_panics_on_any_type() {
    let (_dir, path) = input();
    let mut commands = Vec::new();
    for col in columns() {
        for f in FILTERS {
            commands.push(vec!["-c".to_string(), format!(".{col} | {f}")]);
        }
        // and on the table, keyed by the column
        for f in [
            "sort_by(.{c})",
            "group_by(.{c}) | {{k: .{c}, n: count}}",
            "unique_by(.{c})",
            "min_by(.{c})",
            "select(.{c} != null)",
            "{{{c}}}",
            "rename({{{c}: \"x\"}})",
            "cast({{{c}: \"Utf8\"}})",
            "set_field_metadata({{{c}: {{k: \"v\"}}}})",
        ] {
            commands.push(vec![
                "-c".to_string(),
                f.replace("{c}", &col).replace("{{", "{").replace("}}", "}"),
            ]);
        }
    }
    let total = commands.len();
    let problems = run_all(commands, &path, |args, out| {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let filter = &args[1];
        match out.status.code() {
            Some(0) => {
                // successful output is valid JSON, one value per line
                let stdout = String::from_utf8_lossy(&out.stdout);
                stdout
                    .lines()
                    .find(|l| serde_json::from_str::<serde_json::Value>(l).is_err())
                    .map(|l| format!("{filter}: printed invalid JSON: {l}"))
            }
            Some(5) if stderr.starts_with("aq: error: ") && !stderr.contains("panicked") => {
                // an error is a message, with nothing on stdout
                (!out.stdout.is_empty()).then(|| format!("{filter}: output before an error"))
            }
            code => Some(format!("{filter}: exit {code:?}: {stderr}")),
        }
    });
    assert!(total > 1000, "{total}");
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn every_type_is_written_in_every_format() {
    let (_dir, path) = input();
    let mut commands = Vec::new();
    for format in ["json", "table", "csv", "tsv", "arrow", "arrow-file"] {
        let mut filters = vec![".".to_string(), "describe".to_string()];
        for col in columns() {
            filters.push(format!(".{col}"));
            filters.push(format!("{{{col}}}"));
            filters.push(format!("{{v: .{col}, b}}"));
            filters.push(format!("rename({{{col}: \"x\"}})"));
            filters.push(format!("sort_by(.{col}) | {{{col}}}"));
        }
        for f in filters {
            commands.push(vec!["-o".to_string(), format.to_string(), f]);
        }
    }
    let problems = run_all(commands, &path, |args, out| {
        (!out.status.success() || out.stdout.is_empty()).then(|| {
            format!(
                "{args:?}: exit {:?}: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
            )
        })
    });
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn every_type_survives_an_arrow_round_trip() {
    // `aq -o arrow . | aq -o arrow-file . | aq -c .` gives the same rows and
    // schema as reading the file directly.
    let (dir, path) = input();
    let direct = run(&["-c".into(), ".".into()], &path);
    let schema = run(&["--schema".into(), "-c".into()], &path);
    let stream = dir.path().join("out.arrows");
    let file = dir.path().join("out.arrow");
    std::fs::write(
        &stream,
        run(&["-o".into(), "arrow".into(), ".".into()], &path).stdout,
    )
    .unwrap();
    std::fs::write(
        &file,
        run(&["-o".into(), "arrow-file".into(), ".".into()], &stream).stdout,
    )
    .unwrap();
    for p in [&stream, &file] {
        assert_eq!(run(&["-c".into(), ".".into()], p).stdout, direct.stdout);
        assert_eq!(
            run(&["--schema".into(), "-c".into()], p).stdout,
            schema.stdout
        );
    }
}
