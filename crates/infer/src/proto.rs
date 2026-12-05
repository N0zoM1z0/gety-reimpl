//! Minimal protobuf wire-format decoder for the ONNX messages this crate
//! needs.
//!
//! Only the fields that inference uses are decoded; everything else is
//! skipped by wire type. Byte fields (`raw_data`, strings) borrow from the
//! input buffer, so large initializers are never copied while parsing: the
//! loader turns them into views of the memory-mapped file.

use crate::error::{Error, Result};

/// One decoded field value.
#[derive(Clone, Copy, Debug)]
enum Value<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

/// Cursor over a protobuf message.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn varint(&mut self) -> Result<u64> {
        let mut out = 0u64;
        let mut shift = 0u32;
        loop {
            let Some(&b) = self.buf.get(self.pos) else {
                return Err(Error::Parse("truncated varint".into()));
            };
            self.pos += 1;
            if shift >= 64 {
                return Err(Error::Parse("varint too long".into()));
            }
            out |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(out);
            }
            shift += 7;
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| Error::Parse("truncated field".into()))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    /// Returns the next `(field number, value)` pair, or `None` at the end.
    fn next(&mut self) -> Result<Option<(u32, Value<'a>)>> {
        if self.pos >= self.buf.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = u32::try_from(key >> 3).map_err(|_| Error::Parse("bad field number".into()))?;
        let value = match key & 7 {
            0 => Value::Varint(self.varint()?),
            1 => {
                let b = self.take(8)?;
                Value::Fixed64(u64::from_le_bytes(b.try_into().expect("8 bytes")))
            }
            2 => {
                let n = usize::try_from(self.varint()?)
                    .map_err(|_| Error::Parse("length overflow".into()))?;
                Value::Bytes(self.take(n)?)
            }
            5 => {
                let b = self.take(4)?;
                Value::Fixed32(u32::from_le_bytes(b.try_into().expect("4 bytes")))
            }
            w => return Err(Error::Parse(format!("unsupported wire type {w}"))),
        };
        Ok(Some((field, value)))
    }
}

fn as_bytes<'a>(v: Value<'a>) -> Result<&'a [u8]> {
    match v {
        Value::Bytes(b) => Ok(b),
        _ => Err(Error::Parse("expected length-delimited field".into())),
    }
}

fn as_string(v: Value<'_>) -> Result<String> {
    let b = as_bytes(v)?;
    String::from_utf8(b.to_vec()).map_err(|_| Error::Parse("invalid UTF-8 string".into()))
}

fn as_i64(v: Value<'_>) -> Result<i64> {
    match v {
        // Two's complement: negative int64 values are encoded as 10-byte varints.
        Value::Varint(x) => Ok(x as i64),
        _ => Err(Error::Parse("expected varint".into())),
    }
}

fn as_f32(v: Value<'_>) -> Result<f32> {
    match v {
        Value::Fixed32(x) => Ok(f32::from_bits(x)),
        _ => Err(Error::Parse("expected fixed32".into())),
    }
}

/// Appends a repeated varint field (packed or unpacked) to `out`.
fn push_varints(v: Value<'_>, out: &mut Vec<i64>) -> Result<()> {
    match v {
        Value::Varint(x) => out.push(x as i64),
        Value::Bytes(b) => {
            let mut r = Reader::new(b);
            while r.pos < b.len() {
                out.push(r.varint()? as i64);
            }
        }
        _ => return Err(Error::Parse("expected varint list".into())),
    }
    Ok(())
}

/// Appends a repeated fixed32 float field (packed or unpacked) to `out`.
fn push_f32s(v: Value<'_>, out: &mut Vec<f32>) -> Result<()> {
    match v {
        Value::Fixed32(x) => out.push(f32::from_bits(x)),
        Value::Bytes(b) => {
            if b.len() % 4 != 0 {
                return Err(Error::Parse("packed float length".into()));
            }
            out.extend(
                b.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes"))),
            );
        }
        _ => return Err(Error::Parse("expected float list".into())),
    }
    Ok(())
}

/// Appends a repeated fixed64 double field (packed or unpacked) to `out`.
fn push_f64s(v: Value<'_>, out: &mut Vec<f64>) -> Result<()> {
    match v {
        Value::Fixed64(x) => out.push(f64::from_bits(x)),
        Value::Bytes(b) => {
            if b.len() % 8 != 0 {
                return Err(Error::Parse("packed double length".into()));
            }
            out.extend(
                b.chunks_exact(8)
                    .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes"))),
            );
        }
        _ => return Err(Error::Parse("expected double list".into())),
    }
    Ok(())
}

/// `ModelProto`.
#[derive(Debug, Default)]
pub(crate) struct ModelProto<'a> {
    pub ir_version: i64,
    /// `(domain, version)` pairs.
    pub opset_import: Vec<(String, i64)>,
    pub producer_name: String,
    pub graph: GraphProto<'a>,
}

impl<'a> ModelProto<'a> {
    pub fn decode(buf: &'a [u8]) -> Result<Self> {
        let mut m = ModelProto::default();
        let mut r = Reader::new(buf);
        let mut have_graph = false;
        while let Some((f, v)) = r.next()? {
            match f {
                1 => m.ir_version = as_i64(v)?,
                2 => m.producer_name = as_string(v)?,
                7 => {
                    m.graph = GraphProto::decode(as_bytes(v)?)?;
                    have_graph = true;
                }
                8 => {
                    let mut domain = String::new();
                    let mut version = 0;
                    let mut rr = Reader::new(as_bytes(v)?);
                    while let Some((ff, vv)) = rr.next()? {
                        match ff {
                            1 => domain = as_string(vv)?,
                            2 => version = as_i64(vv)?,
                            _ => {}
                        }
                    }
                    m.opset_import.push((domain, version));
                }
                _ => {}
            }
        }
        if !have_graph {
            return Err(Error::Parse("model has no graph".into()));
        }
        Ok(m)
    }
}

/// `GraphProto`.
#[derive(Debug, Default)]
pub(crate) struct GraphProto<'a> {
    pub name: String,
    pub node: Vec<NodeProto<'a>>,
    pub initializer: Vec<TensorProto<'a>>,
    pub input: Vec<ValueInfoProto>,
    pub output: Vec<ValueInfoProto>,
    pub has_sparse_initializer: bool,
}

impl<'a> GraphProto<'a> {
    pub fn decode(buf: &'a [u8]) -> Result<Self> {
        let mut g = GraphProto::default();
        let mut r = Reader::new(buf);
        while let Some((f, v)) = r.next()? {
            match f {
                1 => g.node.push(NodeProto::decode(as_bytes(v)?)?),
                2 => g.name = as_string(v)?,
                5 => g.initializer.push(TensorProto::decode(as_bytes(v)?)?),
                11 => g.input.push(ValueInfoProto::decode(as_bytes(v)?)?),
                12 => g.output.push(ValueInfoProto::decode(as_bytes(v)?)?),
                15 => g.has_sparse_initializer = true,
                _ => {}
            }
        }
        Ok(g)
    }
}

/// `NodeProto`.
#[derive(Debug, Default)]
pub(crate) struct NodeProto<'a> {
    pub input: Vec<String>,
    pub output: Vec<String>,
    pub name: String,
    pub op_type: String,
    pub domain: String,
    pub attribute: Vec<AttributeProto<'a>>,
}

impl<'a> NodeProto<'a> {
    pub fn decode(buf: &'a [u8]) -> Result<Self> {
        let mut n = NodeProto::default();
        let mut r = Reader::new(buf);
        while let Some((f, v)) = r.next()? {
            match f {
                1 => n.input.push(as_string(v)?),
                2 => n.output.push(as_string(v)?),
                3 => n.name = as_string(v)?,
                4 => n.op_type = as_string(v)?,
                5 => n.attribute.push(AttributeProto::decode(as_bytes(v)?)?),
                7 => n.domain = as_string(v)?,
                _ => {}
            }
        }
        Ok(n)
    }
}

/// `AttributeProto`. Subgraph attributes are kept as raw bytes (control-flow
/// operators are not supported).
#[derive(Debug, Default)]
pub(crate) struct AttributeProto<'a> {
    pub name: String,
    pub ty: i32,
    pub f: f32,
    pub i: i64,
    pub s: &'a [u8],
    pub t: Option<TensorProto<'a>>,
    pub floats: Vec<f32>,
    pub ints: Vec<i64>,
    pub strings: Vec<&'a [u8]>,
    pub has_graph: bool,
}

impl<'a> AttributeProto<'a> {
    pub fn decode(buf: &'a [u8]) -> Result<Self> {
        let mut a = AttributeProto::default();
        let mut r = Reader::new(buf);
        while let Some((f, v)) = r.next()? {
            match f {
                1 => a.name = as_string(v)?,
                2 => a.f = as_f32(v)?,
                3 => a.i = as_i64(v)?,
                4 => a.s = as_bytes(v)?,
                5 => a.t = Some(TensorProto::decode(as_bytes(v)?)?),
                6 | 11 => a.has_graph = true,
                7 => push_f32s(v, &mut a.floats)?,
                8 => push_varints(v, &mut a.ints)?,
                9 => a.strings.push(as_bytes(v)?),
                20 => a.ty = as_i64(v)? as i32,
                _ => {}
            }
        }
        Ok(a)
    }
}

/// `TensorProto`. Typed repeated fields are decoded eagerly (they are only
/// used for small tensors); `raw_data` stays a borrowed slice.
#[derive(Debug, Default)]
pub(crate) struct TensorProto<'a> {
    pub dims: Vec<i64>,
    pub data_type: i32,
    pub name: String,
    pub raw_data: Option<&'a [u8]>,
    pub float_data: Vec<f32>,
    pub int32_data: Vec<i64>,
    pub int64_data: Vec<i64>,
    pub uint64_data: Vec<i64>,
    pub double_data: Vec<f64>,
    pub has_string_data: bool,
    /// `external_data` key/value pairs (`location`, `offset`, `length`, ...).
    pub external_data: Vec<(String, String)>,
    /// 0 = default (inline), 1 = external.
    pub data_location: i32,
}

impl<'a> TensorProto<'a> {
    pub fn decode(buf: &'a [u8]) -> Result<Self> {
        let mut t = TensorProto::default();
        let mut r = Reader::new(buf);
        while let Some((f, v)) = r.next()? {
            match f {
                1 => push_varints(v, &mut t.dims)?,
                2 => t.data_type = as_i64(v)? as i32,
                4 => push_f32s(v, &mut t.float_data)?,
                5 => push_varints(v, &mut t.int32_data)?,
                6 => t.has_string_data = true,
                7 => push_varints(v, &mut t.int64_data)?,
                8 => t.name = as_string(v)?,
                9 => t.raw_data = Some(as_bytes(v)?),
                10 => push_f64s(v, &mut t.double_data)?,
                11 => push_varints(v, &mut t.uint64_data)?,
                13 => {
                    let mut key = String::new();
                    let mut value = String::new();
                    let mut rr = Reader::new(as_bytes(v)?);
                    while let Some((ff, vv)) = rr.next()? {
                        match ff {
                            1 => key = as_string(vv)?,
                            2 => value = as_string(vv)?,
                            _ => {}
                        }
                    }
                    t.external_data.push((key, value));
                }
                14 => t.data_location = as_i64(v)? as i32,
                _ => {}
            }
        }
        Ok(t)
    }
}

/// `ValueInfoProto` reduced to name, element type and shape.
#[derive(Debug, Default, Clone)]
pub(crate) struct ValueInfoProto {
    pub name: String,
    /// `None` if the value is not a tensor or has no element type.
    pub elem_type: Option<i32>,
    /// `None` if the shape is unknown; otherwise one entry per dimension.
    pub shape: Option<Vec<DimProto>>,
}

#[derive(Debug, Clone)]
pub(crate) enum DimProto {
    Value(i64),
    Param(String),
    Unknown,
}

impl ValueInfoProto {
    pub fn decode(buf: &[u8]) -> Result<Self> {
        let mut vi = ValueInfoProto::default();
        let mut r = Reader::new(buf);
        while let Some((f, v)) = r.next()? {
            match f {
                1 => vi.name = as_string(v)?,
                2 => {
                    // TypeProto: field 1 = tensor_type.
                    let mut tr = Reader::new(as_bytes(v)?);
                    while let Some((ff, vv)) = tr.next()? {
                        if ff == 1 {
                            Self::decode_tensor_type(as_bytes(vv)?, &mut vi)?;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(vi)
    }

    fn decode_tensor_type(buf: &[u8], vi: &mut ValueInfoProto) -> Result<()> {
        let mut r = Reader::new(buf);
        while let Some((f, v)) = r.next()? {
            match f {
                1 => vi.elem_type = Some(as_i64(v)? as i32),
                2 => {
                    let mut dims = Vec::new();
                    let mut sr = Reader::new(as_bytes(v)?);
                    while let Some((ff, vv)) = sr.next()? {
                        if ff != 1 {
                            continue;
                        }
                        let mut d = DimProto::Unknown;
                        let mut dr = Reader::new(as_bytes(vv)?);
                        while let Some((df, dv)) = dr.next()? {
                            match df {
                                1 => d = DimProto::Value(as_i64(dv)?),
                                2 => d = DimProto::Param(as_string(dv)?),
                                _ => {}
                            }
                        }
                        dims.push(d);
                    }
                    vi.shape = Some(dims);
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod encode {
    //! A tiny protobuf encoder used by tests to build ONNX models in memory.

    pub fn varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return;
            }
            out.push(b | 0x80);
        }
    }

    pub fn key(out: &mut Vec<u8>, field: u32, wire: u32) {
        varint(out, u64::from(field << 3 | wire));
    }

    pub fn int(out: &mut Vec<u8>, field: u32, v: i64) {
        key(out, field, 0);
        varint(out, v as u64);
    }

    pub fn bytes(out: &mut Vec<u8>, field: u32, b: &[u8]) {
        key(out, field, 2);
        varint(out, b.len() as u64);
        out.extend_from_slice(b);
    }

    pub fn float(out: &mut Vec<u8>, field: u32, v: f32) {
        key(out, field, 5);
        out.extend_from_slice(&v.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::encode::*;
    use super::*;

    #[test]
    fn decodes_negative_varints_and_packed_lists() {
        let mut t = Vec::new();
        // dims packed: [2, -1]
        let mut packed = Vec::new();
        varint(&mut packed, 2);
        varint(&mut packed, (-1i64) as u64);
        bytes(&mut t, 1, &packed);
        int(&mut t, 2, 7);
        bytes(&mut t, 8, b"w");
        int(&mut t, 7, -5); // unpacked int64_data
        int(&mut t, 7, 9);
        let tp = TensorProto::decode(&t).unwrap();
        assert_eq!(tp.dims, vec![2, -1]);
        assert_eq!(tp.data_type, 7);
        assert_eq!(tp.name, "w");
        assert_eq!(tp.int64_data, vec![-5, 9]);
    }

    #[test]
    fn decodes_attribute_lists() {
        let mut a = Vec::new();
        bytes(&mut a, 1, b"perm");
        int(&mut a, 8, 0);
        int(&mut a, 8, 2);
        int(&mut a, 8, 1);
        float(&mut a, 2, 0.5);
        int(&mut a, 20, 7);
        let ap = AttributeProto::decode(&a).unwrap();
        assert_eq!(ap.name, "perm");
        assert_eq!(ap.ints, vec![0, 2, 1]);
        assert_eq!(ap.f, 0.5);
        assert_eq!(ap.ty, 7);
    }

    #[test]
    fn rejects_truncated_input() {
        let mut a = Vec::new();
        bytes(&mut a, 1, b"abcdef");
        a.truncate(4);
        assert!(AttributeProto::decode(&a).is_err());
    }
}
