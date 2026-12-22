use crate::device::{Device, DeviceBuffer};
use crate::{DType, FluxError, Result, Shape};
use std::sync::Arc;

/// A block of numbers with a shape, living on a device.
///
/// Cloning is cheap: clones share the same memory.
#[derive(Clone)]
pub struct Tensor {
    pub shape: Shape,
    pub dtype: DType,
    pub device: Arc<dyn Device>,
    pub buf: DeviceBuffer,
}

impl Tensor {
    pub fn zeros(shape: Shape, dtype: DType, device: Arc<dyn Device>) -> Result<Self> {
        let buf = device.alloc(shape.numel() * dtype.size_bytes())?;
        Ok(Self {
            shape,
            dtype,
            device,
            buf,
        })
    }

    pub fn from_f32(shape: Shape, device: Arc<dyn Device>, data: &[f32]) -> Result<Self> {
        let mut t = Self::zeros(shape, DType::F32, device)?;
        t.write_f32(data)?;
        Ok(t)
    }

    /// Replaces the contents. Every clone of this tensor sees the change.
    pub fn write_f32(&mut self, data: &[f32]) -> Result<()> {
        if self.dtype != DType::F32 {
            return Err(FluxError::DType("write_f32 only supports f32".into()));
        }
        if self.shape.numel() != data.len() {
            return Err(FluxError::Shape(format!(
                "{} values do not fit shape {:?}",
                data.len(),
                self.shape.dims
            )));
        }
        self.device
            .copy_host_to_device(&mut self.buf, bytemuck::cast_slice(data))
    }

    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        if self.dtype != DType::F32 {
            return Err(FluxError::DType("to_vec_f32 only supports f32".into()));
        }
        let mut out = vec![0f32; self.shape.numel()];
        self.device
            .copy_device_to_host(bytemuck::cast_slice_mut(&mut out), &self.buf)?;
        Ok(out)
    }
}
