//! Tensors: the public owned [`Tensor`] type and the internal reference
//! counted value [`Val`] the executor passes between operators.
//!
//! Internally every tensor is a dense, row-major byte buffer plus an element
//! type and a shape. Buffers are either 64-byte aligned heap allocations
//! (recycled through [`Pool`]) or views into the memory-mapped model file, so
//! large quantized initializers such as an embedding table are never copied.
//! Data-movement operators (reshape, transpose, gather, concat, ...) work on
//! element-sized byte chunks and therefore need no per-type code.

use std::alloc::{self, Layout};
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::Arc;

use crate::error::{Result, shape_err};

/// ONNX tensor element types (values match `TensorProto.DataType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DataType {
    F32,
    U8,
    I8,
    U16,
    I16,
    I32,
    I64,
    Bool,
    F16,
    F64,
    U32,
    U64,
}

impl DataType {
    /// Maps an ONNX `TensorProto.DataType` code.
    pub fn from_onnx(code: i32) -> Option<Self> {
        Some(match code {
            1 => Self::F32,
            2 => Self::U8,
            3 => Self::I8,
            4 => Self::U16,
            5 => Self::I16,
            6 => Self::I32,
            7 => Self::I64,
            9 => Self::Bool,
            10 => Self::F16,
            11 => Self::F64,
            12 => Self::U32,
            13 => Self::U64,
            _ => return None,
        })
    }

    /// Size of one element in bytes.
    pub fn size(self) -> usize {
        match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 | Self::F16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 | Self::F64 | Self::U64 => 8,
        }
    }
}

/// An owned tensor passed to and returned from [`crate::Model::run`].
///
/// Data is dense and row-major; `data.len()` must equal the product of
/// `shape` (1 for a scalar with an empty shape).
#[derive(Clone, Debug, PartialEq)]
pub enum Tensor {
    F32 { shape: Vec<usize>, data: Vec<f32> },
    I64 { shape: Vec<usize>, data: Vec<i64> },
    I32 { shape: Vec<usize>, data: Vec<i32> },
    U8 { shape: Vec<usize>, data: Vec<u8> },
    I8 { shape: Vec<usize>, data: Vec<i8> },
    Bool { shape: Vec<usize>, data: Vec<bool> },
}

impl Tensor {
    /// The tensor's shape.
    pub fn shape(&self) -> &[usize] {
        match self {
            Tensor::F32 { shape, .. }
            | Tensor::I64 { shape, .. }
            | Tensor::I32 { shape, .. }
            | Tensor::U8 { shape, .. }
            | Tensor::I8 { shape, .. }
            | Tensor::Bool { shape, .. } => shape,
        }
    }

    /// The element type.
    pub fn dtype(&self) -> DataType {
        match self {
            Tensor::F32 { .. } => DataType::F32,
            Tensor::I64 { .. } => DataType::I64,
            Tensor::I32 { .. } => DataType::I32,
            Tensor::U8 { .. } => DataType::U8,
            Tensor::I8 { .. } => DataType::I8,
            Tensor::Bool { .. } => DataType::Bool,
        }
    }

    /// The data if this is an `F32` tensor.
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Tensor::F32 { data, .. } => Some(data),
            _ => None,
        }
    }

    /// The data if this is an `I64` tensor.
    pub fn as_i64(&self) -> Option<&[i64]> {
        match self {
            Tensor::I64 { data, .. } => Some(data),
            _ => None,
        }
    }

    /// Consumes the tensor and returns its `F32` data.
    pub fn into_f32(self) -> Option<Vec<f32>> {
        match self {
            Tensor::F32 { data, .. } => Some(data),
            _ => None,
        }
    }

    pub(crate) fn to_val(&self) -> Result<Val> {
        fn check(shape: &[usize], len: usize) -> Result<()> {
            if shape.iter().product::<usize>() != len {
                return Err(shape_err!("tensor data length {len} does not match shape {shape:?}"));
            }
            Ok(())
        }
        Ok(match self {
            Tensor::F32 { shape, data } => {
                check(shape, data.len())?;
                Val::from_slice(shape, data)
            }
            Tensor::I64 { shape, data } => {
                check(shape, data.len())?;
                Val::from_slice(shape, data)
            }
            Tensor::I32 { shape, data } => {
                check(shape, data.len())?;
                Val::from_slice(shape, data)
            }
            Tensor::U8 { shape, data } => {
                check(shape, data.len())?;
                Val::from_slice(shape, data)
            }
            Tensor::I8 { shape, data } => {
                check(shape, data.len())?;
                Val::from_slice(shape, data)
            }
            Tensor::Bool { shape, data } => {
                check(shape, data.len())?;
                let bytes: Vec<u8> = data.iter().map(|&b| u8::from(b)).collect();
                let mut v = Val::from_slice(shape, &bytes);
                v.dt = DataType::Bool;
                v
            }
        })
    }

    pub(crate) fn from_val(v: &Val) -> Result<Tensor> {
        let shape = v.shape.clone();
        Ok(match v.dt {
            DataType::F32 => Tensor::F32 { shape, data: v.as_slice::<f32>().to_vec() },
            DataType::I64 => Tensor::I64 { shape, data: v.as_slice::<i64>().to_vec() },
            DataType::I32 => Tensor::I32 { shape, data: v.as_slice::<i32>().to_vec() },
            DataType::U8 => Tensor::U8 { shape, data: v.as_slice::<u8>().to_vec() },
            DataType::I8 => Tensor::I8 { shape, data: v.as_slice::<i8>().to_vec() },
            DataType::Bool => Tensor::Bool { shape, data: v.bytes().iter().map(|&b| b != 0).collect() },
            dt => return Err(shape_err!("cannot return a tensor of type {dt:?}")),
        })
    }
}

/// Plain element types that can be viewed from raw bytes.
///
/// # Safety
/// Implementors must be valid for every bit pattern and have no padding.
pub(crate) unsafe trait Pod: Copy + Default + Send + Sync + 'static {
    /// The data type a tensor of this element type has (`Bool` is stored as
    /// `u8` and viewed as `u8`).
    const DT: DataType;
}

// SAFETY: all of these are plain integers/floats valid for every bit pattern.
unsafe impl Pod for f32 {
    const DT: DataType = DataType::F32;
}
// SAFETY: see above.
unsafe impl Pod for u8 {
    const DT: DataType = DataType::U8;
}
// SAFETY: see above.
unsafe impl Pod for i8 {
    const DT: DataType = DataType::I8;
}
// SAFETY: see above.
unsafe impl Pod for i32 {
    const DT: DataType = DataType::I32;
}
// SAFETY: see above.
unsafe impl Pod for i64 {
    const DT: DataType = DataType::I64;
}
// SAFETY: see above.
unsafe impl Pod for u16 {
    const DT: DataType = DataType::U16;
}
// SAFETY: see above.
unsafe impl Pod for i16 {
    const DT: DataType = DataType::I16;
}
// SAFETY: see above.
unsafe impl Pod for f64 {
    const DT: DataType = DataType::F64;
}
// SAFETY: see above.
unsafe impl Pod for u32 {
    const DT: DataType = DataType::U32;
}
// SAFETY: see above.
unsafe impl Pod for u64 {
    const DT: DataType = DataType::U64;
}

/// Views a byte slice as `&[T]`. Panics on misalignment or a ragged length.
pub(crate) fn cast_slice<T: Pod>(b: &[u8]) -> &[T] {
    let size = std::mem::size_of::<T>();
    assert!(b.len() % size == 0, "byte length not a multiple of the element size");
    assert!(
        (b.as_ptr() as usize) % std::mem::align_of::<T>() == 0,
        "misaligned tensor data"
    );
    // SAFETY: alignment and length were checked above, `T: Pod` is valid for
    // any bit pattern, and the lifetime is tied to `b`.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<T>(), b.len() / size) }
}

/// Mutable counterpart of [`cast_slice`].
pub(crate) fn cast_slice_mut<T: Pod>(b: &mut [u8]) -> &mut [T] {
    let size = std::mem::size_of::<T>();
    assert!(b.len() % size == 0, "byte length not a multiple of the element size");
    assert!(
        (b.as_ptr() as usize) % std::mem::align_of::<T>() == 0,
        "misaligned tensor data"
    );
    // SAFETY: as in `cast_slice`; the exclusive borrow of `b` is transferred.
    unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr().cast::<T>(), b.len() / size) }
}

/// Alignment of heap tensor buffers (one cache line, enough for AVX-512).
pub(crate) const ALIGN: usize = 64;

/// A 64-byte aligned, zero-initialised byte buffer.
pub(crate) struct AlignedVec {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
}

// SAFETY: `AlignedVec` uniquely owns its allocation, like `Vec<u8>`.
unsafe impl Send for AlignedVec {}
// SAFETY: shared access only hands out `&[u8]`.
unsafe impl Sync for AlignedVec {}

impl AlignedVec {
    /// Allocates `len` zeroed bytes.
    pub fn zeroed(len: usize) -> Self {
        let cap = len.div_ceil(ALIGN).max(1) * ALIGN;
        let layout = Layout::from_size_align(cap, ALIGN).expect("tensor too large");
        // SAFETY: `layout` has a non-zero size.
        let ptr = unsafe { alloc::alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(ptr) else {
            alloc::handle_alloc_error(layout)
        };
        Self { ptr, len, cap }
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Changes the visible length; the whole capacity is always initialised.
    pub fn set_len(&mut self, len: usize) {
        assert!(len <= self.cap);
        self.len = len;
    }

    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `ptr` points to `cap >= len` initialised bytes owned by self.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and `&mut self` guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedVec {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.cap, ALIGN).expect("layout was valid at allocation");
        // SAFETY: allocated in `zeroed` with exactly this layout.
        unsafe { alloc::dealloc(self.ptr.as_ptr(), layout) }
    }
}

/// Backing storage of a model file: a memory map or an owned copy.
pub(crate) enum Source {
    Map(memmap2::Mmap),
    Owned(Vec<u8>),
}

impl Source {
    pub fn bytes(&self) -> &[u8] {
        match self {
            Source::Map(m) => m,
            Source::Owned(v) => v,
        }
    }
}

/// Tensor storage.
pub(crate) enum Buf {
    Heap(AlignedVec),
    /// A byte range of a model or external-data file.
    Mapped { src: Arc<Source>, off: usize, len: usize },
}

impl Buf {
    pub fn bytes(&self) -> &[u8] {
        match self {
            Buf::Heap(v) => v.as_bytes(),
            Buf::Mapped { src, off, len } => &src.bytes()[*off..*off + *len],
        }
    }
}

/// An immutable, cheaply clonable tensor value.
#[derive(Clone)]
pub(crate) struct Val {
    pub dt: DataType,
    pub shape: Vec<usize>,
    pub buf: Arc<Buf>,
}

impl std::fmt::Debug for Val {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Val({:?}, {:?})", self.dt, self.shape)
    }
}

impl Val {
    /// Copies `data` into a new heap value.
    pub fn from_slice<T: Pod>(shape: &[usize], data: &[T]) -> Val {
        let mut o = Out::<T>::new_unpooled(shape);
        o.data().copy_from_slice(data);
        o.into_val()
    }

    pub fn scalar<T: Pod>(v: T) -> Val {
        Val::from_slice(&[], &[v])
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// The tensor's bytes (exactly `numel * size` long).
    pub fn bytes(&self) -> &[u8] {
        &self.buf.bytes()[..self.numel() * self.dt.size()]
    }

    /// Typed view; panics if `T` does not match the element type (callers
    /// check types first; `Bool` may be viewed as `u8`).
    pub fn as_slice<T: Pod>(&self) -> &[T] {
        assert!(
            T::DT == self.dt || (self.dt == DataType::Bool && T::DT == DataType::U8),
            "type confusion: {:?} viewed as {:?}",
            self.dt,
            T::DT
        );
        cast_slice(self.bytes())
    }

    /// Typed view with a type check that reports a shape error.
    pub fn typed<T: Pod>(&self, what: &str) -> Result<&[T]> {
        if T::DT != self.dt && !(self.dt == DataType::Bool && T::DT == DataType::U8) {
            return Err(shape_err!("{what}: expected {:?}, got {:?}", T::DT, self.dt));
        }
        Ok(self.as_slice())
    }

    pub fn f32(&self) -> Result<&[f32]> {
        self.typed::<f32>("tensor")
    }

    /// Reads an integer tensor (int64 or int32) as `i64`s, e.g. a shape or
    /// axes input.
    pub fn to_i64_vec(&self) -> Result<Vec<i64>> {
        Ok(match self.dt {
            DataType::I64 => self.as_slice::<i64>().to_vec(),
            DataType::I32 => self.as_slice::<i32>().iter().map(|&x| i64::from(x)).collect(),
            DataType::U8 | DataType::Bool => self.bytes().iter().map(|&x| i64::from(x)).collect(),
            DataType::I8 => self.as_slice::<i8>().iter().map(|&x| i64::from(x)).collect(),
            dt => return Err(shape_err!("expected an integer tensor, got {dt:?}")),
        })
    }

    /// Reads a numeric tensor as `f64`s (used for small scalar inputs such as
    /// `Clip` bounds).
    pub fn to_f64_vec(&self) -> Result<Vec<f64>> {
        Ok(match self.dt {
            DataType::F32 => self.as_slice::<f32>().iter().map(|&x| f64::from(x)).collect(),
            DataType::F64 => self.as_slice::<f64>().to_vec(),
            _ => self.to_i64_vec()?.into_iter().map(|x| x as f64).collect(),
        })
    }

    /// Same data with a different shape (no copy).
    pub fn reshaped(&self, shape: Vec<usize>) -> Val {
        debug_assert_eq!(shape.iter().product::<usize>(), self.numel());
        Val { dt: self.dt, shape, buf: self.buf.clone() }
    }
}

/// A freshly allocated, writable output tensor of element type `T`.
pub(crate) struct Out<T: Pod> {
    vec: AlignedVec,
    shape: Vec<usize>,
    dt: DataType,
    _t: PhantomData<T>,
}

impl<T: Pod> Out<T> {
    pub fn new_unpooled(shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        Self::from_vec(AlignedVec::zeroed(n * std::mem::size_of::<T>()), shape)
    }

    fn from_vec(mut vec: AlignedVec, shape: &[usize]) -> Self {
        let n: usize = shape.iter().product();
        vec.set_len(n * std::mem::size_of::<T>());
        Self { vec, shape: shape.to_vec(), dt: T::DT, _t: PhantomData }
    }

    pub fn data(&mut self) -> &mut [T] {
        cast_slice_mut(self.vec.as_bytes_mut())
    }

    /// Read-only view of the data.
    pub fn view(&self) -> &[T] {
        cast_slice(self.vec.as_bytes())
    }

    /// Marks a `u8` output as boolean.
    pub fn with_dtype(mut self, dt: DataType) -> Self {
        assert_eq!(dt.size(), std::mem::size_of::<T>());
        self.dt = dt;
        self
    }

    pub fn into_val(self) -> Val {
        Val { dt: self.dt, shape: self.shape, buf: Arc::new(Buf::Heap(self.vec)) }
    }
}

/// Recycles heap buffers between operators (and between runs) so steady
/// state execution does not touch the system allocator for large tensors
/// and peak memory follows the live set of the plan.
#[derive(Default)]
pub(crate) struct Pool {
    free: Vec<AlignedVec>,
    bytes: usize,
}

impl Pool {
    pub fn alloc<T: Pod>(&mut self, shape: &[usize]) -> Out<T> {
        let n: usize = shape.iter().product();
        let need = n * std::mem::size_of::<T>();
        Out::from_vec(self.take(need), shape)
    }

    /// Allocates a raw byte buffer of `need` bytes (contents unspecified but
    /// initialised).
    pub fn take(&mut self, need: usize) -> AlignedVec {
        if need >= 4096 {
            // Best fit among buffers that are not wastefully large.
            let mut best: Option<usize> = None;
            for (i, b) in self.free.iter().enumerate() {
                let c = b.capacity();
                if c >= need && c <= need.saturating_mul(2) + 65536 && best.is_none_or(|j| c < self.free[j].capacity()) {
                    best = Some(i);
                }
            }
            if let Some(i) = best {
                let b = self.free.swap_remove(i);
                self.bytes -= b.capacity();
                return b;
            }
        }
        AlignedVec::zeroed(need)
    }

    /// Returns a value's buffer to the pool if this was its last reference.
    pub fn recycle(&mut self, v: Val) {
        if let Ok(Buf::Heap(vec)) = Arc::try_unwrap(v.buf) {
            self.give(vec);
        }
    }

    /// Returns a scratch buffer obtained from [`Pool::alloc`].
    pub fn give_out<T: Pod>(&mut self, o: Out<T>) {
        self.give(o.vec);
    }

    pub fn give(&mut self, vec: AlignedVec) {
        if vec.capacity() >= 4096 {
            self.bytes += vec.capacity();
            self.free.push(vec);
        }
    }

    /// Drops buffers until at most `max_bytes` are retained (largest first).
    pub fn trim(&mut self, max_bytes: usize) {
        if self.bytes <= max_bytes {
            return;
        }
        self.free.sort_by_key(|b| b.capacity());
        while self.bytes > max_bytes {
            let Some(b) = self.free.pop() else { break };
            self.bytes -= b.capacity();
        }
    }
}

/// Row-major strides (in elements) of `shape`.
pub(crate) fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// Multidirectional (numpy) broadcast of two shapes.
pub(crate) fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let r = a.len().max(b.len());
    let mut out = vec![0; r];
    for i in 0..r {
        let da = if i + a.len() >= r { a[i + a.len() - r] } else { 1 };
        let db = if i + b.len() >= r { b[i + b.len() - r] } else { 1 };
        out[i] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return Err(shape_err!("cannot broadcast {a:?} with {b:?}"));
        };
    }
    Ok(out)
}

/// Normalises a possibly negative axis against `rank`.
pub(crate) fn norm_axis(axis: i64, rank: usize) -> Result<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r.max(1) {
        return Err(shape_err!("axis {axis} out of range for rank {rank}"));
    }
    Ok(a as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcast_rules() {
        assert_eq!(broadcast_shapes(&[2, 1, 4], &[3, 1]).unwrap(), vec![2, 3, 4]);
        assert_eq!(broadcast_shapes(&[], &[5]).unwrap(), vec![5]);
        assert!(broadcast_shapes(&[2, 3], &[4]).is_err());
        assert_eq!(broadcast_shapes(&[0, 3], &[1, 3]).unwrap(), vec![0, 3]);
    }

    #[test]
    fn pool_reuses_buffers() {
        let mut p = Pool::default();
        let a = p.alloc::<f32>(&[1024, 4]).into_val();
        let ptr = a.bytes().as_ptr();
        p.recycle(a);
        let b = p.alloc::<f32>(&[1000, 4]).into_val();
        assert_eq!(b.bytes().as_ptr(), ptr);
        assert_eq!(b.numel(), 4000);
    }

    #[test]
    fn tensor_roundtrip() {
        let t = Tensor::Bool { shape: vec![3], data: vec![true, false, true] };
        let v = t.to_val().unwrap();
        assert_eq!(Tensor::from_val(&v).unwrap(), t);
        let bad = Tensor::F32 { shape: vec![2, 2], data: vec![1.0] };
        assert!(bad.to_val().is_err());
    }
}
