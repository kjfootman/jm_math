mod identity;
mod jacobi;
mod sor;

use crate::error::Error;
pub use identity::Idendity;
pub use jacobi::Jacobi;
pub use sor::Sor;

pub trait Preconditioner {
    fn label(&self) -> &'static str;
    fn preconditioning(&self, v: &[f64], inplace: &mut [f64]) -> Result<(), Error>;
}

#[derive(Debug, Clone, Copy, Default)]
pub enum SweepStrategy {
    #[default]
    Sequential,
    LevelScheduled {
        threshold: usize,
    },
}
