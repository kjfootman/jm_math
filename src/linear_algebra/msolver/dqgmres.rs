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
        let V = &mut workspace.V;
        // let g = &mut wor;
        let mut g = 0.0;
        let h = &mut workspace.h;
        let cos = &mut workspace.cos;
        let sin = &mut workspace.sin;
        let P = &mut workspace.P;

        *iter = 0;
        *residual = f64::MAX;

        if n != x.len() {
            return Err(Error::DimensionMismatch(
                "Matrix and solution vector dimensions do not match".to_string(),
            ));
        }

        let mut v = &mut V[0];
        v.calc_residual(b, A, x)?;

        let beta = v.magnitude()?;
        v.scale_assign(beta.recip());

        while *residual > tol && *iter < max_iter {
            let j = *iter;
            let slot = j % window;

            let vj = &V[slot];

            w.csr_spmv2(A, vj)?;

            // Arnoldi process
            let max_idx = (j + 1).min(window);
            let diag_idx = j.min(window - 1);
            for i in 0..max_idx {
                let v = &V[i];
                h[i] = w.dot(v)?;
                w.scale_sub_assign(h[i], v)?;
            }

            h[max_idx] = w.magnitude()?;

            // H[j] 에 given's rotation 적용
            for i in 0..diag_idx {
                let h0 = h[i];
                let h1 = h[i + 1];
                let c = cos[i];
                let s = sin[i];
                (h[i], h[i + 1]) = givens::apply_givens_rotation(h0, h1, c, s);
            }

            //             if h[max_idx].abs() < tol {
            //                 #[cfg(debug_assertions)]
            //                 log::debug!("lucky breakdown");
            //
            //                 break;
            //             }

            // v[j + 1] 업데이트
            v = &mut V[(j + 1) % window];
            v.scale(h[max_idx].recip(), w);

            (cos[diag_idx], sin[diag_idx]) = givens::calc_givens_rotation(h[diag_idx], h[max_idx]);
            (h[diag_idx], h[max_idx]) = givens::apply_givens_rotation(
                h[diag_idx],
                h[max_idx],
                cos[diag_idx],
                sin[diag_idx],
            );

            // g[max_idx] = -g[diag_idx] * sin[diag_idx];
            // g[diag_idx] *= cos[diag_idx];

            // h.iter()
            //     .enumerate()
            //     .for_each(|(i, v)| println!("h[{}]={}", i, v));
            // println!();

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
    pub h: Vec<f64>,
    pub sin: Vec<f64>,
    pub cos: Vec<f64>,
    pub P: Vec<Vector>,
    pub V: Vec<Vector>,
}

impl Workspace {
    pub fn set_workspace(&mut self, rows: usize, window: usize) {
        if self.r.len() < rows {
            self.r.resize(rows, 0.0);
        }

        if self.w.len() < rows {
            self.w.resize(rows, 0.0);
        }

        // if self.g.len() < window + 1 {
        //     self.g.resize(window + 1, 0.0);
        // }

        if self.h.len() < window + 1 {
            self.h.resize(window + 1, 0.0);
        }

        if self.sin.len() < window {
            self.sin.resize(window, 0.0);
        }

        if self.cos.len() < window {
            self.cos.resize(window, 0.0);
        }

        if self.P.len() < window {
            self.P.resize(window, Vector::new(rows));
        }

        if self.V.len() < window {
            self.V.resize(window, Vector::new(rows));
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
