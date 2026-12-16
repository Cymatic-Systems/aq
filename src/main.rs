//! aq: a jq-like query tool for Apache Arrow IPC files and streams.

mod ast;
mod error;
mod eval;
mod input;
mod lexer;
mod output;
mod parser;

use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;

use clap::Parser;

use crate::output::OutputOptions;

const EXIT_COMPILE: u8 = 3;
const EXIT_RUNTIME: u8 = 5;

#[derive(Parser, Debug)]
#[command(
    name = "aq",
    version,
    about = "jq-like query tool for Apache Arrow IPC files (.arrow/.feather) and streams (.arrows)",
    after_help = "Examples:\n  \
        aq . data.arrow\n  \
        aq -t 'select(.age > 30) | {name, age} | sort_by(.age; desc) | head(10)' people.arrow\n  \
        aq -r '.name | ascii_upcase' people.arrows\n  \
        aq 'group_by(.country) | {country, n: count, avg_age: mean(.age)}' people.arrow\n  \
        cat people.arrows | aq length"
)]
struct Cli {
    /// Filter to apply (default: `.`)
    filter: Option<String>,

    /// Input files in Arrow IPC file or stream format; `-` or none reads stdin
    files: Vec<String>,

    /// Compact output: one JSON value per line
    #[arg(short, long)]
    compact: bool,

    /// Output strings without quotes
    #[arg(short, long)]
    raw_output: bool,

    /// Pretty-print results as a table
    #[arg(short, long, conflicts_with_all = ["compact", "slurp"])]
    table: bool,

    /// Emit all results as a single JSON array
    #[arg(short, long)]
    slurp: bool,

    /// Print the input schema (shortcut for the `schema` filter)
    #[arg(long)]
    schema: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();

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

    let opts = OutputOptions {
        compact: cli.compact,
        raw: cli.raw_output,
        table: cli.table,
        slurp: cli.slurp,
    };

    match run(&filter, &files, opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if is_broken_pipe(&e) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("aq: error: {e:#}");
            ExitCode::from(EXIT_RUNTIME)
        }
    }
}

fn run(filter: &ast::Expr, files: &[String], opts: OutputOptions) -> anyhow::Result<()> {
    let batch = input::read_inputs(files)?;
    let result = eval::eval(filter, eval::Value::from_batch(batch))?;
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    output::write_value(&result, opts, &mut out)?;
    out.flush()?;
    Ok(())
}

fn is_broken_pipe(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        c.downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::BrokenPipe)
    })
}
