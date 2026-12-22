//! Reads and writes the safetensors format: an 8-byte header length, a JSON
//! header describing each tensor, then the raw numbers. Only `F32` so far.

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
    let file = std::fs::read(&path)
        .map_err(|e| FluxError::Io(format!("{}: {e}", path.as_ref().display())))?;
    parse(&file)
}

fn parse(file: &[u8]) -> Result<Loaded> {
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
        if info["dtype"] != "F32" {
            return Err(FluxError::DType(format!(
                "{name} is {}, only F32 can be loaded",
                info["dtype"]
            )));
        }
        let dims: Vec<usize> = serde_json::from_value(info["shape"].clone()).map_err(bad)?;
        let [start, end]: [usize; 2] =
            serde_json::from_value(info["data_offsets"].clone()).map_err(bad)?;
        let bytes = data
            .get(start..end)
            .ok_or_else(|| bad(format!("{name} points outside the file")))?;
        let expected = dims.iter().try_fold(4usize, |n, d| n.checked_mul(*d));
        if expected != Some(bytes.len()) {
            return Err(bad(format!("{name} has the wrong size")));
        }
        let values = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        out.tensors.insert(name, (Shape::new(dims), values));
    }
    Ok(out)
}
