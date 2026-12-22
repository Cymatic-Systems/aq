//! aq: a jq-like query tool for Apache Arrow IPC files and streams.

mod ast;
mod color;
mod error;
mod eval;
mod input;
mod lexer;
mod output;
mod parser;

use std::io::{BufWriter, IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;

use clap::Parser;

use crate::output::{Format, OutputOptions};

const EXIT_USAGE: u8 = 2;
const EXIT_COMPILE: u8 = 3;
const EXIT_RUNTIME: u8 = 5;

#[derive(Parser, Debug)]
#[command(
    name = "aq",
    version,
    about = "jq-like query tool for Apache Arrow IPC files (.arrow/.feather) and streams (.arrows), and JSON",
    after_help = "Examples:\n  \
        aq . data.arrow\n  \
        aq -t 'select(.age > 30) | {name, age} | sort_by(.age; desc) | head(10)' people.arrow\n  \
        aq -r '.name | ascii_upcase' people.arrows\n  \
        aq 'group_by(.country) | {country, n: count, avg_age: mean(.age)}' people.arrow\n  \
        cat people.arrows | aq length\n  \
        aq -r '\"\\(.name) is \\(.age)\"' people.arrow\n  \
        aq -o csv 'select(.age > 30) | {name, age}' people.arrow > people.csv\n  \
        aq -o arrow 'select(.country == \"IE\")' people.arrow | aq -o arrow 'sort_by(.age)' | aq -t .\n  \
        aq -t 'sort_by(.age)' people.ndjson\n  \
        aq -o arrow --input-schema 'age: Int32, joined: Date32' . people.json > people.arrows"
)]
struct Cli {
    /// Filter to apply (default: `.`)
    filter: Option<String>,

    /// Input files: Arrow IPC (file or stream format) or JSON (NDJSON or
    /// arrays of objects, one object per row); `-` or none reads stdin
    files: Vec<String>,

    /// Compact output: one JSON value per line
    #[arg(short, long)]
    compact: bool,

    /// Output strings without quotes
    #[arg(short, long)]
    raw_output: bool,

    /// Pretty-print results as a table (same as `-o table`)
    #[arg(short, long, conflicts_with = "output")]
    table: bool,

    /// Output format
    #[arg(short, long, value_enum, value_name = "FORMAT", default_value_t = Format::Json)]
    output: Format,

    /// Emit all results as a single JSON array
    #[arg(short, long)]
    slurp: bool,

    /// Colour JSON output (the default when stdout is a terminal and NO_COLOR is unset)
    #[arg(short = 'C', long, overrides_with = "monochrome_output")]
    color_output: bool,

    /// Never colour output
    #[arg(short = 'M', long, overrides_with = "color_output")]
    monochrome_output: bool,

    /// Print the input schema (shortcut for the `schema` filter)
    #[arg(long)]
    schema: bool,

    /// Column types for JSON input, in place of the inferred ones, e.g.
    /// 'age: Int32, joined: Date32, seen: Timestamp(ms, "UTC")'. Unnamed
    /// columns keep their inferred types.
    #[arg(long, value_name = "SPEC")]
    input_schema: Option<String>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let format = if cli.table { Format::Table } else { cli.output };
    if format != Format::Json {
        let json_only: Vec<&str> = [
            (cli.compact, "-c"),
            (cli.slurp, "-s"),
            (cli.raw_output, "-r"),
        ]
        .into_iter()
        .filter_map(|(on, flag)| on.then_some(flag))
        .collect();
        if !json_only.is_empty() {
            eprintln!(
                "aq: {} only {} to JSON output, not to {}",
                json_only.join(", "),
                if json_only.len() == 1 {
                    "applies"
                } else {
                    "apply"
                },
                format.name()
            );
            return ExitCode::from(EXIT_USAGE);
        }
    }
    if matches!(format, Format::Arrow | Format::ArrowFile) && std::io::stdout().is_terminal() {
        eprintln!(
            "aq: refusing to write binary Arrow data to a terminal; redirect it to a file or pipe it"
        );
        return ExitCode::from(EXIT_USAGE);
    }

    let overrides = match cli.input_schema.as_deref().map(input::parse_type_overrides) {
        None => Vec::new(),
        Some(Ok(o)) => o,
        Some(Err(e)) => {
            eprintln!("aq: --input-schema: {e:#}");
            return ExitCode::from(EXIT_USAGE);
        }
    };

    let mut files = cli.files;
    let filter_src = if cli.schema {
        // With --schema every positional argument is an input file.
        files.splice(0..0, cli.filter);
        "schema".to_string()
    } else {
        match cli.filter {
            // `aq data.arrow` is a common typo for `aq . data.arrow`.
            Some(f) if files.is_empty() && Path::new(&f).is_file() => {
                files.push(f);
                ".".to_string()
            }
            Some(f) => f,
            None => ".".to_string(),
        }
    };

    let filter = match parser::parse(&filter_src) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("aq: {}", e.render(&filter_src));
            return ExitCode::from(EXIT_COMPILE);
        }
    };

    let color = if cli.color_output {
        true
    } else if cli.monochrome_output {
        false
    } else {
        std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
    };
    let opts = OutputOptions {
        format,
        compact: cli.compact,
        raw: cli.raw_output,
        slurp: cli.slurp,
        color,
    };

    match run(&filter, &files, &overrides, opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if is_broken_pipe(&e) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("aq: error: {e:#}");
            ExitCode::from(EXIT_RUNTIME)
        }
    }
}

fn run(
    filter: &ast::Expr,
    files: &[String],
    overrides: &input::TypeOverrides,
    opts: OutputOptions,
) -> anyhow::Result<()> {
    let batch = input::read_inputs(files, overrides)?;
    let result = eval::eval(filter, eval::Value::from_batch(batch))?;
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    output::write_value(&result, opts, &mut out)?;
    out.flush()?;
    Ok(())
}

fn is_broken_pipe(e: &anyhow::Error) -> bool {
    use std::io::ErrorKind::BrokenPipe;
    e.chain().any(|c| {
        c.downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == BrokenPipe)
            // serde_json keeps the io::Error to itself
            || c.downcast_ref::<serde_json::Error>()
                .is_some_and(|j| j.io_error_kind() == Some(BrokenPipe))
    })
}
