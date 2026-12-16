//! Reading Arrow IPC data (file or stream format) from files or stdin.

use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, bail};
use arrow::array::RecordBatch;
use arrow::compute::concat_batches;
use arrow::datatypes::SchemaRef;
use arrow::ipc::reader::{FileReader, StreamReader};

/// Magic bytes at the start of the IPC *file* format (`.arrow`, Feather v2).
const FILE_MAGIC: &[u8; 6] = b"ARROW1";

/// Read all inputs (`-` means stdin) and concatenate them into one batch.
/// All inputs must share the same schema.
pub fn read_inputs(paths: &[String]) -> Result<RecordBatch> {
    let stdin = ["-".to_string()];
    let paths = if paths.is_empty() { &stdin[..] } else { paths };

    let mut schema: Option<(SchemaRef, &str)> = None;
    let mut batches = Vec::new();
    for path in paths {
        let (s, bs) = read_one(path).with_context(|| format!("reading {}", display(path)))?;
        match &schema {
            None => schema = Some((s, path)),
            Some((first, first_path)) => {
                if first.fields() != s.fields() {
                    bail!(
                        "schema of {} does not match schema of {}",
                        display(path),
                        display(first_path)
                    );
                }
            }
        }
        batches.extend(bs);
    }
    let (schema, _) = schema.expect("at least one input");
    Ok(concat_batches(&schema, &batches)?)
}

fn display(path: &str) -> String {
    if path == "-" {
        "<stdin>".to_string()
    } else {
        path.to_string()
    }
}

fn read_one(path: &str) -> Result<(SchemaRef, Vec<RecordBatch>)> {
    if path == "-" {
        let mut buf = Vec::new();
        std::io::stdin().lock().read_to_end(&mut buf)?;
        if buf.is_empty() {
            bail!("no input on stdin");
        }
        return read_reader(Cursor::new(buf));
    }
    let file = File::open(Path::new(path))?;
    read_reader(BufReader::new(file))
}

fn read_reader<R: Read + Seek>(mut r: R) -> Result<(SchemaRef, Vec<RecordBatch>)> {
    let mut magic = [0u8; 6];
    let n = read_up_to(&mut r, &mut magic)?;
    r.seek(SeekFrom::Start(0))?;
    if n == FILE_MAGIC.len() && &magic == FILE_MAGIC {
        let reader = FileReader::try_new(r, None).context("invalid Arrow IPC file")?;
        let schema = reader.schema();
        let batches = reader.collect::<Result<Vec<_>, _>>()?;
        Ok((schema, batches))
    } else {
        let reader = StreamReader::try_new(r, None).context("not an Arrow IPC file or stream")?;
        let schema = reader.schema();
        let batches = reader.collect::<Result<Vec<_>, _>>()?;
        Ok((schema, batches))
    }
}

fn read_up_to(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..])? {
            0 => break,
            k => n += k,
        }
    }
    Ok(n)
}
