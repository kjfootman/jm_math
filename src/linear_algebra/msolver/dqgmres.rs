use crate::{
    error::Error,
    linear_algebra::{
        givens,
        matrix::{
            Matrix,
            csr::CSRMatrix,
            // dense::{DenseMatrix, DenseMatrixArgs, DenseMatrixRef, Layout},
        },
        msolver::MSolver,
        preconditioner as pc,
        vector::Vector,
    },
};
use std::{collections::VecDeque, ops::DivAssign};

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
        let window = self.window;
        let tol = self.tolerance;
        let max_iter = self.max_iter;
        let b_mag = b.magnitude()?;

        *iter = 0;
        *residual = f64::MAX;

        let workspace = &mut self.workspace;
        workspace.set_workspace(m, window);

        let w = &mut workspace.w;
        let V = &mut workspace.V;
        let h = &mut workspace.h;
        let z = &mut workspace.z;
        let r = &mut workspace.r;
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

        let v = &mut V[window - 1];
        v.calc_residual(b, A, x)?;

        let beta = v.magnitude()?;
        let mut gamma = [0.0, beta];
        v.scale_assign(beta.recip());

        while *residual > tol && *iter < max_iter {
            let j = *iter;
            let vj = V
                .back()
                .ok_or_else(|| Error::ValueError("Failed to get the last element from V".into()))?;

            // w.csr_spmv2(A, vj)?;

            M.preconditioning(vj, z)?;
            w.csr_spmv2(A, z)?;

            // Arnoldi process
            let diag_idx = j.min(window);
            let start_idx = diag_idx.saturating_sub(window - 1);
            let subdiag_idx = diag_idx + 1;

            // h.fill(0.0);
            // h[start_idx..].fill(0.0);
            h[0..start_idx].fill(0.0);
            for i in 0..(j + 1).min(window) {
                let h_idx = start_idx + i;
                let v_idx = i + (window - 1).saturating_sub(j);
                let v = &V[v_idx];

                h[h_idx] = w.dot(v)?;
                w.scale_sub_assign(h[h_idx], v)?;
            }

            h[subdiag_idx] = w.magnitude()?;

            // H[j] 에 given's rotation 적용
            for i in 0..diag_idx {
                // for i in start_idx..diag_idx {
                // FIX: 오류수정 필요 --> j = 2일 때 인덱스 밀림
                let idx = i + window.saturating_sub(j);
                let c = cos[idx];
                let s = sin[idx];
                let h0 = h[i];
                let h1 = h[i + 1];

                (h[i], h[i + 1]) = givens::apply_givens_rotation(h0, h1, c, s);
            }

            if h[subdiag_idx].abs() < tol {
                gamma[0] = gamma[1];
                gamma[1] = h[subdiag_idx].abs();

                #[cfg(debug_assertions)]
                log::debug!("lucky breakdown");

                let v = V.pop_front().ok_or_else(|| {
                    Error::ValueError("Failed to get the element of index 0 from V".into())
                })?;
                V.push_back(v);

                // gamma
                //     .iter()
                //     .enumerate()
                //     .for_each(|(i, v)| println!("gamma[{i}]: {v:.4}"));
            } else {
                // v[j + 1] 업데이트
                let mut v = V.pop_front().ok_or_else(|| {
                    Error::ValueError("Failed to get the element of index 0 from V".into())
                })?;
                // h[subdiag_idx] != 0
                v.scale(h[subdiag_idx].recip(), w);
                V.push_back(v);

                // given's rotation 회전각 계산
                let (c, s);
                cos.pop_front();
                sin.pop_front();

                (c, s) = givens::calc_givens_rotation(h[diag_idx], h[subdiag_idx]);

                cos.push_back(c);
                sin.push_back(s);

                // h[j], h[j + 1] 요소 업데이트
                (h[diag_idx], h[subdiag_idx]) =
                    givens::apply_givens_rotation(h[diag_idx], h[subdiag_idx], c, s);

                gamma[0] = c * gamma[1];
                gamma[1] *= -s;
            }

            // p 벡터 업데이트

            let mut p = P.pop_front().ok_or_else(|| {
                Error::ValueError("iter: {iter} - Failed to get the first element from V".into())
            })?;
            p.copy_from_slice(z);
            //--------------------------------------------------
            // let v = V.get(window - 2).ok_or_else(|| {
            //     Error::ValueError(format!(
            //         "Failed to get the element of index {} from P ",
            //         window - 2
            //     ))
            // })?;
            // M.preconditioning(v, &mut p)?;
            //--------------------------------------------------

            let ps = &P.make_contiguous()[window.saturating_sub(j)..];
            p.scale_sub_assign_many(&h[0..diag_idx], ps)?;
            p.div_assign(h[diag_idx]);

            // update solution
            x.scale_add_assign(gamma[0], &p)?;

            // save the p
            P.push_back(p);

            // *residual = gamma[1].abs() / b_mag;

            r.calc_residual(b, A, x)?;
            *residual = r.magnitude()? / b_mag;

            // residual update
            // r.calc_residual(b, A, x)?;
            // *residual = r.magnitude()? / b_mag;

            *iter += 1;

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
pub struct DqgmresBuilder {
    tolerance: Option<f64>,
    max_iter: Option<usize>,
    window: Option<usize>,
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

    pub fn with_window(mut self, window: usize) -> Self {
        // if window < 2 {
        //     log::warn!("The window size must be at least 2. The window size has been changed to 2");
        //     self.window = Some(2);
        // } else {
        //     self.window = Some(window);
        // }

        self.window = Some(window);
        self
    }

    pub fn build(self) -> Dqgmres {
        let mut dqgmres = Dqgmres {
            tolerance: self.tolerance.unwrap_or_default(),
            max_iter: self.max_iter.unwrap_or_default(),
            ..Default::default()
        };

        if let Some(window) = self.window {
            dqgmres.window = window
        }

        dqgmres.kind = format!("DQGMRES({})", dqgmres.window);

        dqgmres
    }
}

#[derive(Debug, Default)]
struct Workspace {
    pub w: Vector,
    pub z: Vector,
    pub r: Vector,
    pub h: Vec<f64>,
    pub sin: VecDeque<f64>,
    pub cos: VecDeque<f64>,
    pub P: VecDeque<Vector>,
    pub V: VecDeque<Vector>,
}

impl Workspace {
    pub fn set_workspace(&mut self, rows: usize, window: usize) {
        if self.w.len() < rows {
            self.w.resize(rows, 0.0);
        }

        if self.h.len() < window + 2 {
            self.h.resize(window + 2, 0.0);
        }

        if self.z.len() < rows {
            self.z.resize(rows, 0.0);
        }

        if self.r.len() < rows {
            self.r.resize(rows, 0.0);
        }

        if self.sin.len() < window {
            self.sin.resize(window, 0.0);
        }

        if self.cos.len() < window {
            self.cos.resize(window, 0.0);
        }

        if self.P.len() < window + 1 {
            self.P.resize(window + 1, Vector::new(rows));
        }

        if self.V.len() < window {
            self.V.resize(window, Vector::new(rows));
        }
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::{error::Error, linear_algebra::preconditioner as pc, test_utils};
    use approx::assert_relative_eq;
    use std::collections::VecDeque;

    #[test]
    fn dq_gmres_symm() -> Result<(), Error> {
        test_utils::init_env_logger();

        let M = test_utils::symm_4x4_csr()?;
        let b = test_utils::source_for_unit_solution(&M);
        let mut x = Vector::new(M.cols());

        let mut dqgmres = DqgmresBuilder::new()
            .with_max_iter(50)
            // .with_max_iter(5)
            .with_tolerance(1E-7)
            // .with_window(4)
            // .with_window(2)
            .with_window(2)
            .build();

        // preconditioner
        let pc = pc::Idendity;
        // let pc = pc::Jacobi::new(&M)?;

        // dqgmres 솔버
        dqgmres.solve(&M, &pc, &b, &mut x)?;

        Ok(())
    }

    #[test]
    fn dq_gmres_asymm() -> Result<(), Error> {
        test_utils::init_env_logger();

        let M = test_utils::asymm_4x4_csr()?;
        let b = test_utils::source_for_unit_solution(&M);
        let mut x = Vector::new(M.cols());

        let mut dqgmres = DqgmresBuilder::new()
            .with_max_iter(50)
            // .with_max_iter(5)
            .with_tolerance(1E-7)
            // .with_window(4)
            .with_window(3)
            // .with_window(2)
            .build();

        // preconditioner
        let pc = pc::Idendity;
        // let pc = pc::Jacobi::new(&M)?;

        // dqgmres 솔버
        dqgmres.solve(&M, &pc, &b, &mut x)?;

        Ok(())
    }

    #[test]
    fn deque_test() -> Result<(), Error> {
        let rows = 5;
        let mut V = VecDeque::from(vec![
            Vector::from(vec![1.0; rows]),
            Vector::from(vec![2.0; rows]),
            Vector::from(vec![3.0; rows]),
        ]);

        let v = V.get_mut(2).ok_or_else(|| {
            Error::ValueError(" Failed to retrieve the element at index 2 from V. ".into())
        })?;

        // V[2] 변경 전
        assert_relative_eq!(
            v,
            &mut Vector::from(vec![3.0; rows]),
            epsilon = 1E-10,
            max_relative = 1E-6
        );

        *v = Vector::new(rows);

        // V[2] 변경 후
        assert_relative_eq!(
            v,
            &mut Vector::from(vec![0.0; rows]),
            epsilon = 1E-10,
            max_relative = 1E-6
        );

        Ok(())
    }
}
