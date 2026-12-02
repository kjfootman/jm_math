use crate::{
    error::Error,
    linear_algebra::{
        givens,
        matrix::{
            Matrix,
            csr::CSRMatrix,
            dense::{DenseMatrix, DenseMatrixArgs, DenseMatrixRef, Layout},
        },
        msolver::MSolver,
        preconditioner as pc, triangular,
        vector::Vector,
    },
};

#[derive(Debug)]
pub struct Dqgmres {
    kind: String,
    residual: f64,
    tolerance: f64,
    max_iter: usize,
    window: usize,
    iter: usize,
    workspace: Workspace,
}

impl Default for Dqgmres {
    fn default() -> Self {
        let restart = 10;
        Self {
            kind: format!("DQGMRES({restart})"),
            residual: f64::MAX,
            tolerance: 1E-7,
            max_iter: 500,
            window: 2,
            iter: 0,
            workspace: Workspace::default(),
        }
    }
}

impl MSolver for Dqgmres {
    fn iter(&self) -> usize {
        self.iter
    }

    fn residual(&self) -> f64 {
        self.residual
    }

    fn label(&self) -> &str {
        &self.kind
    }

    fn solve<'a, T: pc::Preconditioner>(
        &mut self,
        matrix: &'a CSRMatrix,
        preconditioner: &'a T,
        b: &Vector,
        x: &mut Vector,
    ) -> Result<(), Error> {
        let A = matrix;
        let M = preconditioner;
        let (m, n) = (A.rows(), A.cols());
        let iter = &mut self.iter;
        let residual = &mut self.residual;
        let mut window = self.window;
        let tol = self.tolerance;
        let max_iter = self.max_iter;
        let b_mag = b.magnitude()?;

        *iter = 0;
        *residual = f64::MAX;

        let workspace = &mut self.workspace;
        workspace.set_workspace(m, window);

        let r = &mut workspace.r;
        let w = &mut workspace.w;
        let v = &mut workspace.v;
        let mut g = 0.0;
        let h = &mut workspace.h;
        let cos = &mut workspace.cos;
        let sin = &mut workspace.sin;
        let p = &mut workspace.p;

        *iter = 0;
        *residual = f64::MAX;

        if n != x.len() {
            return Err(Error::DimensionMismatch(
                "Matrix and solution vector dimensions do not match".to_string(),
            ));
        }

        while *residual > tol && *iter < max_iter {
            // 1. r0 = b - A * x0
            v.calc_residual(b, A, x)?;

            // 2. v = r0 / |r0|
            v.scale_assign(v.magnitude()?.recip());
            log::info!("mag: {}", v.magnitude()?);

            let j = *iter;
            w.csr_spmv2(A, v)?;
            for i in (*iter + 1).saturating_sub(self.window)..j + 1 {
                // println!("{i}");
            }

            // log::debug!("[{}], {}", iter, j);

            *iter += 1;
        }

        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct DqgmresBuilder {
    tolerance: Option<f64>,
    max_iter: Option<usize>,
    num_vec: Option<usize>,
}

impl DqgmresBuilder {
    pub fn new() -> Self {
        Self {
            ..Default::default()
        }
    }

    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = Some(tolerance);
        self
    }

    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = Some(max_iter);
        self
    }

    pub fn with_window(mut self, num_vec: usize) -> Self {
        self.num_vec = Some(num_vec);
        self
    }

    pub fn build(self) -> Dqgmres {
        let mut dqgmres = Dqgmres {
            tolerance: self.tolerance.unwrap_or_default(),
            max_iter: self.max_iter.unwrap_or_default(),
            ..Default::default()
        };

        if let Some(window) = self.num_vec {
            dqgmres.window = window
        }

        dqgmres.kind = format!("DQGMRES({})", dqgmres.window);

        dqgmres
    }
}

#[derive(Debug, Default)]
struct Workspace {
    pub r: Vector,
    pub w: Vector,
    pub v: Vector,
    pub h: Vec<f64>,
    pub sin: Vec<f64>,
    pub cos: Vec<f64>,
    pub p: Vec<Vector>,
}

impl Workspace {
    pub fn set_workspace(&mut self, rows: usize, window: usize) {
        if self.r.len() < rows {
            self.r.resize(rows, 0.0);
        }

        if self.w.len() < rows {
            self.w.resize(rows, 0.0);
        }

        if self.v.len() < rows {
            self.v.resize(rows, 0.0);
        }

        if self.h.len() < window + 1 {
            self.h.resize(window, 0.0);
        }

        if self.sin.len() < window {
            self.sin.resize(window, 0.0);
        }

        if self.cos.len() < window {
            self.cos.resize(window, 0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{linear_algebra::preconditioner as pc, test_utils};
    use approx::assert_relative_eq;

    #[test]
    fn dq_gmres() -> Result<(), Error> {
        test_utils::init_env_logger();

        let M = test_utils::symm_4x4_csr()?;
        let b = test_utils::source_for_unit_solution(&M);
        let mut x = Vector::new(M.cols());

        let mut dqgmres = DqgmresBuilder::new()
            .with_max_iter(50)
            .with_tolerance(1E-7)
            .with_window(4)
            .build();

        // dqgmres 솔버
        dqgmres.solve(&M, &pc::Idendity, &b, &mut x)?;

        //

        Ok(())
    }
}
