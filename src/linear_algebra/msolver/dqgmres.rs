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

        // let v = &mut V[0];
        let v = &mut V[window - 1];
        v.calc_residual(b, A, x)?;

        let beta = v.magnitude()?;
        let mut gamma = beta;
        v.scale_assign(beta.recip());

        while *residual > tol && *iter < max_iter {
            let j = *iter;
            let vj = V.get(j.min(window - 1)).ok_or_else(|| {
                Error::ValueError(format!(
                    "Failed to get the element of index {} from V",
                    j.min(window - 1)
                ))
            })?;

            // w = A * v[j]
            w.csr_spmv2(A, vj)?;

            // Arnoldi process
            let diag_idx = j.min(window);
            let start_idx = diag_idx.saturating_sub(window - 1);
            let subdiag_idx = diag_idx + 1;

            println!("iter: {iter}");
            log::debug!(
                "iter: {iter}, start_idx: {start_idx}, diag_idx: {diag_idx}, subdiag_idx: {subdiag_idx}"
            );

            // h[0..start_idx].fill(0.0);
            h.fill(0.0);
            for i in start_idx..subdiag_idx {
                let v = &V[i - start_idx];
                // let v = &V[];
                h[i] = w.dot(v)?;
                // println!("h[{i}] = {}, v[{}]", h[i], i - start_idx);
                w.scale_sub_assign(h[i], v)?;
            }

            h[subdiag_idx] = w.magnitude()?;

            // H[j] 에 given's rotation 적용
            for i in 0..diag_idx {
                let h0 = h[i];
                let h1 = h[i + 1];
                let c = cos[i];
                let s = sin[i];
                (h[i], h[i + 1]) = givens::apply_givens_rotation(h0, h1, c, s);
            }

            if h[subdiag_idx].abs() < tol {
                #[cfg(debug_assertions)]
                log::debug!("lucky breakdown");

                println!("---");
                h.iter()
                    .enumerate()
                    .for_each(|(i, v)| println!("h[{i}] = {v}"));

                // solution update
                break;
            }

            // v[j + 1] 업데이트
            let mut v = V.pop_front().ok_or_else(|| {
                Error::ValueError("Failed to get the element of index 0 from V".into())
            })?;
            // h[subdiag_idx] != 0
            v.scale(h[subdiag_idx].recip(), w);

            V.push_back(v);

            //             if j < window - 1 {
            //                 let v = V.get_mut(j + 1).ok_or_else(|| {
            //                     Error::ValueError(format!("Failed to get the element of index {} from V", j))
            //                 })?;
            //
            //                 v.scale(h[subdiag_idx].recip(), w);
            //             } else {
            //                 let mut v = V.pop_front().ok_or_else(|| {
            //                     Error::ValueError("Failed to get the element of index 0 from V".into())
            //                 })?;
            //
            //                 // h[subdiag_idx] != 0
            //                 v.scale(h[subdiag_idx].recip(), w);
            //
            //                 V.push_back(v);
            //             }

            // h[subdiag_idx]에 givens rotation 적용 (R 행렬 업데이트 완료)
            // residual, gamma 업데이트
            let (c, s);
            if j < window {
                // (cos[j], sin[j]) = givens::calc_givens_rotation(h[j], h[j + 1]);
                (c, s) = givens::calc_givens_rotation(h[j], h[j + 1]);
                (cos[j], sin[j]) = (c, s);
            } else {
                cos.pop_front();
                sin.pop_front();

                // let (c, s) = givens::calc_givens_rotation(h[diag_idx], h[subdiag_idx]);
                (c, s) = givens::calc_givens_rotation(h[diag_idx], h[subdiag_idx]);

                cos.push_back(c);
                sin.push_back(s);
            }

            (h[diag_idx], h[subdiag_idx]) = givens::apply_givens_rotation(
                h[diag_idx],
                h[subdiag_idx],
                cos[j.min(window - 1)],
                sin[j.min(window - 1)],
            );

            *residual = (gamma * s).abs() / b_mag;
            gamma *= -s;

            // p 벡터 업데이트
            //             let mut p = P.pop_front().ok_or_else(|| {
            //                 Error::ValueError("iter: {iter} - Failed to get the first element from V".into())
            //             })?;
            //             p.fill(0.0); // TODO: copy_from_slice로 최적화 필요
            //
            //             let ps = &P.make_contiguous()[window.saturating_sub(j)..];
            //             p.scale_sub_assign_many(&h[0..diag_idx], ps)?;
            //             println!();

            // if j < subdiag_idx {
            //     let v_idx = j.min(window - 2);
            //     // FIX: p를 업데이트 할 경우 V가 변경 됨
            //     // let p = V.get_mut(v_idx).ok_or_else(|| {
            //     //     Error::ValueError(format!(
            //     //         "iter: {iter} - Failed to get the element of index {j} from V",
            //     //     ))
            //     // })?;
            //     // let p = P.get_mut(j).ok_or_else(|| {
            //     //     Error::ValueError(format!(
            //     //         "iter: {iter} - Failed to get the element of index {j} from P",
            //     //     ))
            //     // })?;
            //     // let ps = &P.make_contiguous()[0..j];
            //     let ps = &P.make_contiguous()[window - j - 1..];
            //     p.scale_sub_assign_many(&h[0..j], ps)?;
            //     p.div_assign(h[j]);
            //     println!();
            // } else {
            //     let mut p = V.pop_front().ok_or_else(|| {
            //         Error::ValueError(
            //             "iter: {iter} - Failed to get the firts element from V".into(),
            //         )
            //     })?;
            //     let ps = &P.make_contiguous()[0..diag_idx];
            //     p.scale_sub_assign_many(&h[0..diag_idx], ps)?;
            //     p.div_assign(h[j]);
            //     P.push_back(p);
            // }

            h.iter()
                .enumerate()
                .for_each(|(i, v)| println!("h[{i}] = {v}"));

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
    pub sin: VecDeque<f64>,
    pub cos: VecDeque<f64>,
    pub P: VecDeque<Vector>,
    pub V: VecDeque<Vector>,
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

        if self.h.len() < window + 2 {
            self.h.resize(window + 2, 0.0);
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
    fn dq_gmres() -> Result<(), Error> {
        test_utils::init_env_logger();

        let M = test_utils::symm_4x4_csr()?;
        let b = test_utils::source_for_unit_solution(&M);
        let mut x = Vector::new(M.cols());

        let mut dqgmres = DqgmresBuilder::new()
            // .with_max_iter(50)
            .with_max_iter(5)
            .with_tolerance(1E-7)
            // .with_window(3)
            .with_window(2)
            .build();

        // dqgmres 솔버
        dqgmres.solve(&M, &pc::Idendity, &b, &mut x)?;

        //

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
