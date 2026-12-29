use crate::{
    error::Error,
    linear_algebra::{
        level_schedule::LevelSchedule, matrix::csr::CSRMatrix, preconditioner::Preconditioner,
    },
};

// M = L + D / w
pub struct Sor<'a> {
    omega: f64,
    matrix: &'a CSRMatrix,
}

impl<'a> Sor<'a> {
    pub fn new(omega: f64, matrix: &'a CSRMatrix) -> Self {
        // let forward_schedule = LevelSchedule

        Self { omega, matrix }
    }
}

impl<'a> Preconditioner for Sor<'a> {
    fn label(&self) -> &'static str {
        todo!()
    }

    fn preconditioning(&self, v: &[f64], inplace: &mut [f64]) -> Result<(), Error> {
        todo!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        error::Error,
        linear_algebra::{
            msolver::{GmresBuilder, MSolver},
            preconditioner as pc,
            vector::Vector,
        },
        test_utils,
    };

    #[test]
    fn compose_preconditioner() -> Result<(), Error> {
        Ok(())
    }

    #[test]
    fn sor_preconditioner() -> Result<(), Error> {
        test_utils::init_env_logger();

        let matrix = test_utils::asymm_4x4_csr()?;
        let b = test_utils::source_for_unit_solution(&matrix);
        let mut x = Vector::from(vec![0.0; b.len()]);
        let preconditioner = Sor {
            omega: 1.0,
            matrix: &matrix,
        };
        // let preconditioner = pc::Idendity::new();
        let mut gmres = GmresBuilder::new()
            .with_max_iter(50)
            .with_restart(2)
            .with_tolerance(1E-8)
            .build();

        gmres.solve(&matrix, &preconditioner, &b, &mut x)?;
        log::debug!("debug test");

        Ok(())
    }
}
