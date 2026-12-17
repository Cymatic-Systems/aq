//! Write sample Arrow IPC files for trying out aq:
//!
//!     cargo run --example make_sample -- [DIR]
//!
//! Creates `people.arrow` (IPC file format) and `people.arrows` (IPC stream
//! format) in DIR (default: current directory).

#[path = "../tests/common/sample.rs"]
#[allow(dead_code)]
mod sample;

use std::path::PathBuf;

fn main() {
    let dir = PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| ".".into()));
    std::fs::create_dir_all(&dir).expect("create output directory");
    let batch = sample::people();
    let file = dir.join("people.arrow");
    let stream = dir.join("people.arrows");
    sample::write_file(&file, &batch, 4);
    sample::write_stream(&stream, &batch, 4);
    println!("wrote {} and {}", file.display(), stream.display());
}
