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
pub struct Gmres {
    kind: String,
    residual: f64,
    tolerance: f64,
    max_iter: usize,
    restart: usize,
    iter: usize,
    workspace: Workspace,
}

impl Default for Gmres {
    fn default() -> Self {
        let restart = 10;
        Self {
            kind: format!("GMRES({restart})"),
            residual: f64::MAX,
            tolerance: 1E-7,
            max_iter: 500,
            restart,
            iter: 0,
            workspace: Workspace::default(),
        }
    }
}

impl MSolver for Gmres {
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
        let mut restart = self.restart;
        let tol = self.tolerance;
        let max_iter = self.max_iter;
        let b_mag = b.magnitude()?;

        *iter = 0;
        *residual = f64::MAX;

        if restart > m {
            log::warn!("Restart number must be less than {m}. Setting restart number to {m}.");
            restart = m;
        }

        if n != x.len() {
            return Err(Error::DimensionMismatch(
                "Matrix and solution vector dimensions do not match".to_string(),
            ));
        }

        let workspace = &mut self.workspace;
        workspace.set_workspace(m, restart);

        let r = &mut workspace.r;
        let w = &mut workspace.w;
        let g = &mut workspace.g;
        let y = &mut workspace.y;
        let V = &mut workspace.V;
        let H = &mut workspace.H;
        let cos = &mut workspace.cos;
        let sin = &mut workspace.sin;

        while *residual > tol && *iter < max_iter {
            // 1. r0 = b - A * x0
            r.calc_residual(b, A, x)?;

            // 2. beta = |r0|
            let beta = r.magnitude()?;

            // 3. v0 = r0 / beta
            let mut v = &mut V[0];
            v.scale(beta.recip(), r);

            // 4. g = beta * e0
            // g.fill(0.0);
            g[0] = beta;

            for j in 0..restart {
                // 4. w = A * M^-1 * v[j]
                v = &mut V[j];
                // 4.1 r = M^-1 * v[j] (결과를 r에 덮어쓰기)
                M.preconditioning(v, r)?;
                // 4.2 w = A * r
                w.csr_spmv2(A, r)?;

                // 5. Arnoldi process
                let h = H.column_mut(j)?;

                for i in 0..j + 1 {
                    let v = &V[i];
                    h[i] = w.dot(v)?;
                    w.scale_sub_assign(h[i], v)?;
                }

                h[j + 1] = w.magnitude()?;

                // H[j] 에 given's rotation 적용
                for i in 0..j {
                    let h0 = h[i];
                    let h1 = h[i + 1];
                    let c = cos[i];
                    let s = sin[i];
                    (h[i], h[i + 1]) = givens::apply_givens_rotation(h0, h1, c, s);
                }

                if h[j + 1].abs() < tol {
                    #[cfg(debug_assertions)]
                    log::debug!("lucky breakdown");

                    restart = j + 1;
                    break;
                }

                // v[j + 1] 업데이트
                v = &mut V[j + 1];
                v.scale(h[j + 1].recip(), w);

                (cos[j], sin[j]) = givens::calc_givens_rotation(h[j], h[j + 1]);
                (h[j], h[j + 1]) = givens::apply_givens_rotation(h[j], h[j + 1], cos[j], sin[j]);

                g[j + 1] = -g[j] * sin[j];
                g[j] *= cos[j];
            }

            // solve the upper triangular
            // TODO: arnoldi process가 조기 종료될 경우 y 길이 조정 필요
            triangular::solve_upper(H, g, &mut y[0..restart])?;
            // triangular::solve_upper(H, g, &mut y[..3])?;

            // update solution
            // r.fill(0.0);
            // for i in 0..restart {
            //     v = &mut V[i];
            //     v.scale_assign(y[i]);
            //     r.add_assign(v)?;
            // }
            //-----------------------------------------------------------------------------//
            r.fill(0.0);
            r.scale_add_assign_many(&y[0..restart], &V[0..restart])?;
            //-----------------------------------------------------------------------------//

            M.preconditioning(r, w)?;
            x.add_assign(w)?;

            *iter += 1;
            *residual = g[restart].abs() / b_mag;

            if *iter == max_iter {
                log::warn!("Maximum iteration exceeded");
            }

            #[cfg(debug_assertions)]
            log::debug!("iter: {}, residual: {:>10.6E}", iter, residual);
        }

        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct GmresBuilder {
    tolerance: Option<f64>,
    max_iter: Option<usize>,
    restart: Option<usize>,
}

impl GmresBuilder {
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

    pub fn with_restart(mut self, restart: usize) -> Self {
        self.restart = Some(restart);
        self
    }

    pub fn build(self) -> Gmres {
        let mut gmres = Gmres {
            tolerance: self.tolerance.unwrap_or_default(),
            max_iter: self.max_iter.unwrap_or_default(),
            ..Default::default()
        };

        if let Some(restart) = self.restart {
            gmres.restart = restart
        }

        gmres.kind = format!("GMRES({})", gmres.restart);

        gmres
    }
}

#[derive(Debug, Default)]
struct Workspace {
    pub r: Vector,
    pub g: Vec<f64>,
    pub w: Vector,
    pub y: Vec<f64>,
    pub V: Vec<Vector>,
    pub H: DenseMatrix,
    pub cos: Vec<f64>,
    pub sin: Vec<f64>,
}

impl Workspace {
    pub fn set_workspace(&mut self, rows: usize, restart: usize) {
        if self.r.len() < rows {
            self.r.resize(rows, 0.0);
        }

        if self.w.len() < rows {
            self.w.resize(rows, 0.0);
        }

        if self.V.len() < restart + 1 {
            self.V.resize(restart + 1, Vector::new(rows));
        }

        if self.g.len() < restart + 1 {
            self.g.resize(restart + 1, 0.0);
        }

        if self.y.len() < restart {
            self.y.resize(restart, 0.0);
        }

        let H_len = (restart + 1) * restart;
        if self.H.values().len() < H_len {
            self.H = DenseMatrix::from(DenseMatrixArgs {
                rows: restart + 1,
                cols: restart,
                layout: Layout::ColMajor,
                values: vec![0.0; H_len],
            });
        }

        if self.cos.len() < restart {
            self.cos.resize(restart, 0.0);
        }

        if self.sin.len() < restart {
            self.sin.resize(restart, 0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{linear_algebra::preconditioner as pc, test_utils};
    use approx::assert_relative_eq;

    #[test]
    fn mgs_gmres_symm() -> Result<(), Error> {
        test_utils::init_env_logger();

        let M = test_utils::symm_4x4_csr()?;
        let b = test_utils::source_for_unit_solution(&M);
        let mut x = Vector::new(M.cols());

        let mut gmres = GmresBuilder::new()
            .with_max_iter(50)
            .with_tolerance(1E-7)
            // restart 최대 4까지 가능 --> basis 벡터 4개
            .with_restart(4)
            // .with_restart(2)
            .build();

        // let pc = pc::Idendity;
        // let pc = pc::Jacobi::new(&M)?;
        let pc = pc::Sor::new(1.0, &M)?;

        // gmres 솔버
        gmres.solve(&M, &pc, &b, &mut x)?;

        // 수렴성 테스트
        assert!(
            gmres.residual() < 1E-7,
            "{} failed to converge: iter={}, residual={:.2E}",
            gmres.label(),
            gmres.iter(),
            gmres.residual()
        );

        // 수치해와 해석해의 근사 일치 검증
        assert_relative_eq!(
            x,
            Vector::from(vec![1.0; 4]),
            epsilon = 1E-10,
            max_relative = 1E-6
        );

        Ok(())
    }

    #[test]
    fn mgs_gmres_asymm() -> Result<(), Error> {
        test_utils::init_env_logger();

        let M = test_utils::asymm_4x4_csr()?;
        let b = test_utils::source_for_unit_solution(&M);
        let mut x = Vector::new(M.cols());

        let mut gmres = GmresBuilder::new()
            .with_max_iter(50)
            .with_tolerance(1E-7)
            // restart 최대 4까지 가능 --> basis 벡터 4개
            // .with_restart(4)
            .with_restart(3)
            // .with_restart(2)
            .build();

        // let pc = pc::Idendity;
        // let pc = pc::Jacobi::new(&M)?;
        let pc = pc::Sor::new(1.0, &M)?;

        // gmres 솔버
        gmres.solve(&M, &pc, &b, &mut x)?;

        // 수렴성 테스트
        assert!(
            gmres.residual() < 1E-7,
            "{} failed to converge: iter={}, residual={:.2E}",
            gmres.label(),
            gmres.iter(),
            gmres.residual()
        );

        // 수치해와 해석해의 근사 일치 검증
        assert_relative_eq!(
            x,
            Vector::from(vec![1.0; 4]),
            epsilon = 1E-10,
            max_relative = 1E-5
        );

        Ok(())
    }
}
