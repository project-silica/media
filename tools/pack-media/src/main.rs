use std::env;
use std::fs;
use std::path::Path;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: pack-media <out-path> <name=src-path> ...");
        std::process::exit(1);
    }
    let out_path = &args[0];
    let entries: Vec<(&str, Vec<u8>)> = args[1..]
        .iter()
        .map(|spec| {
            let (name, src) = spec.split_once('=').expect("expected name=path");
            let data = fs::read(Path::new(src)).unwrap_or_else(|e| panic!("read {src}: {e}"));
            (name, data)
        })
        .collect();

    let mut buf = Vec::new();
    buf.extend_from_slice(b"SMPC");
    buf.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (name, data) in &entries {
        buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(data.len() as u32).to_le_bytes());
        buf.extend_from_slice(data);
    }
    fs::write(out_path, &buf).expect("write pack");
    eprintln!("pack-media: wrote {} ({} entries, {} bytes)", out_path, entries.len(), buf.len());
}
