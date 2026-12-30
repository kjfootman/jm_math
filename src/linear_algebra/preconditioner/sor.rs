use crate::{
    error::Error,
    linear_algebra::{
        level_schedule::LevelSchedule, matrix::csr::CSRMatrix, preconditioner::Preconditioner, simd,
    },
};

// M = L + D / w
pub struct Sor<'a> {
    matrix: &'a CSRMatrix,
    scaled_inv_diag: Vec<f64>,
    lower_schedule: LevelSchedule,
}

impl<'a> Sor<'a> {
    pub fn new(omega: f64, matrix: &'a CSRMatrix) -> Result<Self, Error> {
        let depth = matrix.compute_lower_depth()?;
        let lower_schedule = LevelSchedule::build(&depth)?;
        let diag_ptr = matrix.diag_ptr().ok_or_else(|| {
            Error::ValueError("The diagonal pointer has not been initialized".into())
        })?;
        let aa = matrix.values();
        let arch = simd::arch();

        // 대각 성분의 역수 * omega 배열 계산
        let mut scaled_inv_diag: Vec<f64> = diag_ptr.iter().map(|&i| aa[i as usize]).collect();
        arch.dispatch(|| {
            for value in &mut scaled_inv_diag {
                *value = omega / *value;
            }
        });

        let sor = Self {
            matrix,
            scaled_inv_diag,
            lower_schedule,
        };

        Ok(sor)
    }

    fn forward_sweep(&self, b: &[f64], x: &mut [f64]) -> Result<(), Error> {
        let ia1 = self.matrix.row_ptr();
        let ja1 = self.matrix.col_indices();
        let diag_ptr = self
            .matrix
            .diag_ptr()
            .ok_or_else(|| Error::ValueError("Diagonal porint has not been initialized".into()))?;
        let al = self.matrix.values();
        let level = self.lower_schedule.level_ptr();
        let q = self.lower_schedule.permutation();
        let nlev = level.len() - 1;
        let scaled_inv_diag = self.scaled_inv_diag();

        for lev in 0..nlev {
            let j1 = level[lev];
            let j2 = level[lev + 1];

            // TODO: 최적화/병렬화 필요
            for k in j1..j2 {
                let i = q[k] as usize;
                x[i] = b[i];
                for j in ia1[i]..diag_ptr[i] {
                    x[i] -= al[j as usize] * x[ja1[j as usize] as usize];
                }
                // x[i] *= w / al[diag_ptr[i] as usize];
                x[i] *= scaled_inv_diag[i];
            }
        }

        Ok(())
    }

    fn scaled_inv_diag(&self) -> &[f64] {
        &self.scaled_inv_diag
    }
}

impl<'a> Preconditioner for Sor<'a> {
    fn label(&self) -> &'static str {
        // format!("with SOR({}) preconditioner", self.omega).as_str()
        ""
    }

    fn preconditioning(&self, v: &[f64], inplace: &mut [f64]) -> Result<(), Error> {
        self.forward_sweep(v, inplace)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::*;
    use crate::{
        error::Error,
        linear_algebra::{
            matrix::csr::{CSRMatrixArgs, find_diag_ptr},
            msolver::{GmresBuilder, MSolver},
            preconditioner as pc,
            vector::Vector,
        },
        test_utils,
    };

    #[test]
    fn forward_sweep() -> Result<(), Error> {
        let (rows, cols) = (3, 3);
        let row_ptr = vec![0, 3, 6, 9];
        let col_indices = vec![0, 1, 2, 0, 1, 2, 0, 1, 2];
        #[rustfmt::skip]
        let values = vec![
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0
        ];
        let diag_ptr = find_diag_ptr(&row_ptr, &col_indices);
        let matrix = CSRMatrix::from_args(CSRMatrixArgs {
            rows,
            cols,
            row_ptr,
            col_indices,
            values,
            diag_ptr: diag_ptr.ok(),
        });
        // let v = test_utils::source_for_unit_solution(&matrix);
        let v = Vector::from(vec![1.0, 9.0, 24.0]);
        let mut x = Vector::new(rows);
        let sor = Sor::new(1.0, &matrix)?;

        sor.preconditioning(&v, &mut x)?;

        assert_relative_eq!(
            x,
            Vector::from(vec![1.0; 3]),
            epsilon = 1E-10,
            max_relative = 1E-6
        );

        Ok(())
    }

    #[test]
    fn sor_preconditioner() -> Result<(), Error> {
        test_utils::init_env_logger();

        let matrix = test_utils::asymm_4x4_csr()?;
        let b = test_utils::source_for_unit_solution(&matrix);
        let mut x = Vector::from(vec![0.0; b.len()]);
        // let preconditioner = Sor {
        //     omega: 1.0,
        //     matrix: &matrix,
        // };
        let preconditioner = Sor::new(1.0, &matrix)?;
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
