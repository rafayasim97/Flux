//! The tape: a list of every operation, in the order it ran.
//!
//! Each operation stores its result and a closure that knows how to pass a
//! gradient back to its parents. `backward` walks the list in reverse.

use crate::device::DeviceKind;
use crate::{DType, FluxError, Result, Shape, Tensor};

pub type NodeId = usize;

/// Receives the tape and the gradient of the operation's output, and adds the
/// matching gradients to the operation's parents.
type Backward = Box<dyn Fn(&mut Tape, &[f32]) -> Result<()> + Send + Sync>;

struct Node {
    tensor: Tensor,
    grad: Option<Vec<f32>>,
    requires_grad: bool,
    backward: Option<Backward>,
}

#[derive(Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a tensor that should receive a gradient, such as a weight.
    pub fn param(&mut self, t: &Tensor) -> NodeId {
        self.push(t.clone(), true, None)
    }

    /// Adds a tensor that does not need a gradient, such as input data.
    pub fn constant(&mut self, t: &Tensor) -> NodeId {
        self.push(t.clone(), false, None)
    }

    /// Records the result of an operation. If no parent needs a gradient, the
    /// backward closure is dropped.
    pub fn op(
        &mut self,
        shape: Shape,
        data: &[f32],
        parents: &[NodeId],
        backward: impl Fn(&mut Tape, &[f32]) -> Result<()> + Send + Sync + 'static,
    ) -> Result<NodeId> {
        let first = *parents
            .first()
            .ok_or_else(|| FluxError::Autograd("an operation needs a parent".into()))?;
        let device = self.nodes[first].tensor.device.clone();
        let tensor = Tensor::from_f32(shape, device, data)?;
        let requires_grad = parents.iter().any(|&p| self.nodes[p].requires_grad);
        let backward = requires_grad.then(|| Box::new(backward) as Backward);
        Ok(self.push(tensor, requires_grad, backward))
    }

    fn push(&mut self, tensor: Tensor, requires_grad: bool, backward: Option<Backward>) -> NodeId {
        self.nodes.push(Node {
            tensor,
            grad: None,
            requires_grad,
            backward,
        });
        self.nodes.len() - 1
    }

    pub fn tensor(&self, id: NodeId) -> &Tensor {
        &self.nodes[id].tensor
    }

    pub fn shape(&self, id: NodeId) -> &Shape {
        &self.nodes[id].tensor.shape
    }

    pub fn requires_grad(&self, id: NodeId) -> bool {
        self.nodes[id].requires_grad
    }

    /// Copies out a node's values. Operations only run on the CPU in `f32` so
    /// far, and this is where anything else is refused.
    pub fn values(&self, id: NodeId) -> Result<Vec<f32>> {
        let t = &self.nodes[id].tensor;
        if t.device.kind() != DeviceKind::Cpu {
            return Err(FluxError::Device("operations only run on the CPU".into()));
        }
        if t.dtype != DType::F32 {
            return Err(FluxError::DType("operations only support f32".into()));
        }
        t.to_vec_f32()
    }

    pub fn grad(&self, id: NodeId) -> Option<&[f32]> {
        self.nodes[id].grad.as_deref()
    }

    /// Takes a node's gradient, or zeros if nothing reached it.
    pub fn take_grad(&mut self, id: NodeId) -> Vec<f32> {
        let n = self.nodes[id].tensor.shape.numel();
        self.nodes[id].grad.take().unwrap_or_else(|| vec![0.0; n])
    }

    /// Adds `g` to a node's gradient. Adding, not overwriting, is what makes
    /// it safe to use one tensor in several operations.
    pub fn add_grad(&mut self, id: NodeId, g: &[f32]) -> Result<()> {
        let node = &mut self.nodes[id];
        if !node.requires_grad {
            return Ok(());
        }
        if g.len() != node.tensor.shape.numel() {
            return Err(FluxError::Shape("gradient has the wrong size".into()));
        }
        match &mut node.grad {
            Some(old) => old.iter_mut().zip(g).for_each(|(o, g)| *o += g),
            None => node.grad = Some(g.to_vec()),
        }
        Ok(())
    }

    /// Fills in the gradient of every parameter that `loss` depends on.
    pub fn backward(&mut self, loss: NodeId) -> Result<()> {
        if self.shape(loss).numel() != 1 {
            return Err(FluxError::Autograd("loss must be a single number".into()));
        }
        self.add_grad(loss, &[1.0])?;
        for id in (0..=loss).rev() {
            let Some(backward) = self.nodes[id].backward.take() else {
                continue;
            };
            // Nothing flowed into this node, so the loss does not depend on it.
            if let Some(g) = self.nodes[id].grad.take() {
                backward(self, &g)?;
            }
        }
        Ok(())
    }
}
