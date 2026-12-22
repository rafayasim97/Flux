//! Reads and writes the safetensors format: an 8-byte header length, a JSON
//! header describing each tensor, then the raw numbers. Files can hold `F32`,
//! `F16` or `BF16`; Flux turns them all into `F32` when loading.

use crate::{FluxError, Result};
use crate::{Shape, Tensor};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

const MAX_HEADER: usize = 100_000_000;

pub struct Loaded {
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, (Shape, Vec<f32>)>,
}

fn bad(why: impl std::fmt::Display) -> FluxError {
    FluxError::Io(format!("not a valid safetensors file: {why}"))
}

pub fn save_file(
    path: impl AsRef<Path>,
    tensors: &[(String, Tensor)],
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    let mut header = Map::new();
    header.insert("__metadata__".into(), json!(metadata));
    let mut data: Vec<u8> = vec![];
    for (name, t) in tensors {
        let start = data.len();
        for v in t.to_vec_f32()? {
            data.extend_from_slice(&v.to_le_bytes());
        }
        header.insert(
            name.clone(),
            json!({"dtype": "F32", "shape": t.shape.dims, "data_offsets": [start, data.len()]}),
        );
    }
    let mut head = Value::Object(header).to_string().into_bytes();
    head.resize(head.len().next_multiple_of(8), b' ');
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head);
    file.extend(data);
    std::fs::write(&path, file)
        .map_err(|e| FluxError::Io(format!("{}: {e}", path.as_ref().display())))
}

pub fn load_file(path: impl AsRef<Path>) -> Result<Loaded> {
    load_file_where(path, |_| true)
}

/// Loads only the tensors whose names pass `keep`.
pub fn load_file_where(path: impl AsRef<Path>, keep: impl Fn(&str) -> bool) -> Result<Loaded> {
    let file = std::fs::read(&path)
        .map_err(|e| FluxError::Io(format!("{}: {e}", path.as_ref().display())))?;
    parse(&file, keep)
}

/// Reads the metadata without loading any tensors.
pub fn read_metadata(path: impl AsRef<Path>) -> Result<BTreeMap<String, String>> {
    use std::io::Read;
    let io = |e: std::io::Error| FluxError::Io(format!("{}: {e}", path.as_ref().display()));
    let mut file = std::fs::File::open(&path).map_err(io)?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len).map_err(|_| bad("too short"))?;
    let len = usize::try_from(u64::from_le_bytes(len)).map_err(bad)?;
    if len > MAX_HEADER {
        return Err(bad("header length is out of range"));
    }
    let mut head = vec![0u8; len];
    file.read_exact(&mut head)
        .map_err(|_| bad("header is cut short"))?;
    let mut header: Map<String, Value> = serde_json::from_slice(&head).map_err(bad)?;
    match header.remove("__metadata__") {
        Some(meta) => serde_json::from_value(meta).map_err(bad),
        None => Ok(BTreeMap::new()),
    }
}

fn parse(file: &[u8], keep: impl Fn(&str) -> bool) -> Result<Loaded> {
    let (len, rest) = file
        .split_first_chunk::<8>()
        .ok_or_else(|| bad("too short"))?;
    let len = usize::try_from(u64::from_le_bytes(*len)).map_err(bad)?;
    if len > MAX_HEADER || len > rest.len() {
        return Err(bad("header length is out of range"));
    }
    let (head, data) = rest.split_at(len);
    let header: Map<String, Value> = serde_json::from_slice(head).map_err(bad)?;

    let mut out = Loaded {
        metadata: BTreeMap::new(),
        tensors: BTreeMap::new(),
    };
    for (name, info) in header {
        if name == "__metadata__" {
            out.metadata = serde_json::from_value(info).map_err(bad)?;
            continue;
        }
        if !keep(&name) {
            continue;
        }
        let size = match info["dtype"].as_str() {
            Some("F32") => 4usize,
            Some("F16" | "BF16") => 2,
            _ => {
                return Err(FluxError::DType(format!(
                    "{name} is {}, only F32, F16 and BF16 can be loaded",
                    info["dtype"]
                )))
            }
        };
        let dims: Vec<usize> = serde_json::from_value(info["shape"].clone()).map_err(bad)?;
        let [start, end]: [usize; 2] =
            serde_json::from_value(info["data_offsets"].clone()).map_err(bad)?;
        let bytes = data
            .get(start..end)
            .ok_or_else(|| bad(format!("{name} points outside the file")))?;
        let expected = dims.iter().try_fold(size, |n, d| n.checked_mul(*d));
        if expected != Some(bytes.len()) {
            return Err(bad(format!("{name} has the wrong size")));
        }
        let values = match info["dtype"].as_str() {
            Some("F32") => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            Some("F16") => bytes
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            _ => bytes
                .chunks_exact(2)
                .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
        };
        out.tensors.insert(name, (Shape::new(dims), values));
    }
    Ok(out)
}
