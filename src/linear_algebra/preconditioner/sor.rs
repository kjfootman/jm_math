use crate::{
    error::Error,
    linear_algebra::{
        level_schedule::LevelSchedule, matrix::csr::CSRMatrix, preconditioner::Preconditioner, simd,
    },
};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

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

    /// Multi-threading forward sweeping 방법
    /// - level 당 행 수가 적으면 오히려 rayon 작업 분배 비용 증가로 연산 시간 증가
    // fn forward_sweep_par(&self, b: &[f64], x: &mut [f64]) -> Result<(), Error> {
    //     let n = x.len();
    //     let ia1 = self.matrix.row_ptr();
    //     let ja1 = self.matrix.col_indices();
    //     let diag_ptr = self
    //         .matrix
    //         .diag_ptr()
    //         .ok_or_else(|| Error::ValueError("Diagonal pointer has not been initialized".into()))?;
    //     let al = self.matrix.values();
    //     let scaled_inv_diag = self.scaled_inv_diag();
    //     let level = self.lower_schedule.level_ptr();
    //     let q = self.lower_schedule.permutation();
    //     let nlev = self.lower_schedule.num_levels();

    //     for range in level.windows(2) {
    //         let (start, end) = (range[0], range[1]);
    //         let x_ptr = SendPtr(x.as_mut_ptr());

    //         (start..end).into_par_iter().for_each(|k| {
    //             let i = q[k] as usize;
    //             let row_start = ia1[i] as usize;
    //             let row_end = diag_ptr[i] as usize;

    //             unsafe {
    //                 // x_ptr.0에 직접 접근하면 캡처 에러 발생
    //                 let ptr = x_ptr.as_ptr();
    //                 let mut idx = row_start;

    //                 // ILP 최적화를 위한 분리된 누적 변수
    //                 let mut s0 = 0.0;
    //                 let mut s1 = 0.0;
    //                 let mut s2 = 0.0;
    //                 let mut s3 = 0.0;

    //                 //  4-way Loop Unrolling (희소 행렬에 효과적)
    //                 while idx + 3 < row_end {
    //                     s0 += *al.get_unchecked(idx) * *ptr.add(*ja1.get_unchecked(idx) as usize);
    //                     s1 += *al.get_unchecked(idx + 1)
    //                         * *ptr.add(*ja1.get_unchecked(idx + 1) as usize);
    //                     s2 += *al.get_unchecked(idx + 2)
    //                         * *ptr.add(*ja1.get_unchecked(idx + 2) as usize);
    //                     s3 += *al.get_unchecked(idx + 3)
    //                         * *ptr.add(*ja1.get_unchecked(idx + 3) as usize);
    //                     idx += 4;
    //                 }

    //                 // 4개로 나누어 떨어지지 않는 남은 성분들 처리
    //                 let mut sum = s0 + s1 + s2 + s3;
    //                 while idx < row_end {
    //                     let col = *ja1.get_unchecked(idx) as usize;
    //                     let val = *al.get_unchecked(idx);
    //                     sum += val * *ptr.add(col);
    //                     idx += 1;
    //                 }

    //                 let val_i = (b[i] - sum) * scaled_inv_diag[i];
    //                 *ptr.add(i) = val_i;
    //             }
    //         });
    //     }

    //     Ok(())
    // }

    /// Sequencial forward sweeping 방법
    /// - LevelSchedule 사용하지 않음
    fn forward_sweep(&self, b: &[f64], x: &mut [f64]) -> Result<(), Error> {
        let n = x.len();
        let ia1 = self.matrix.row_ptr();
        let ja1 = self.matrix.col_indices();
        let diag_ptr = self
            .matrix
            .diag_ptr()
            .ok_or_else(|| Error::ValueError("Diagonal pointer has not been initialized".into()))?;
        let al = self.matrix.values();
        let scaled_inv_diag = self.scaled_inv_diag();

        for i in 0..n {
            let start = ia1[i] as usize;
            let end = diag_ptr[i] as usize;

            let mut j = start;
            let mut s0 = 0.0;
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            let mut s3 = 0.0;

            // 4-way Unrolling
            while j + 3 < end {
                s0 += al[j] * x[ja1[j] as usize];
                s1 += al[j + 1] * x[ja1[j + 1] as usize];
                s2 += al[j + 2] * x[ja1[j + 2] as usize];
                s3 += al[j + 3] * x[ja1[j + 3] as usize];
                j += 4;
            }

            let mut sum = s0 + s1 + s2 + s3;

            // 나머지 요소 처리
            while j < end {
                sum += al[j] * x[ja1[j] as usize];
                j += 1;
            }

            // 루프 밖에서 배열 요소 업데이트(최적화 패턴)
            x[i] = (b[i] - sum) * scaled_inv_diag[i];
        }
        // }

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
    use super::*;
    use crate::{
        error::Error,
        linear_algebra::{
            matrix::csr::{CSRMatrixArgs, find_diag_ptr},
            // msolver::{GmresBuilder, MSolver},
            // preconditioner as pc,
            vector::Vector,
        },
    };
    use approx::assert_relative_eq;

    #[test]
    fn forward_sweep() -> Result<(), Error> {
        // Sor::forward_sweep 테스트
        // M ^ -1 * v 결과가 [1.0, 1.0, 1.0]이 되도록 테스트 문제 설정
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
        let v = Vector::from(vec![1.0, 9.0, 24.0]);
        let mut x = Vector::new(rows);

        // SOR preconditioning 수행
        let sor = Sor::new(1.0, &matrix)?;
        sor.preconditioning(&v, &mut x)?;

        // 결과 검증
        assert_relative_eq!(
            x,
            Vector::from(vec![1.0; 3]),
            epsilon = 1E-10,
            max_relative = 1E-6
        );

        Ok(())
    }

    // #[test]
    // fn sor_preconditioner() -> Result<(), Error> {
    //     test_utils::init_env_logger();

    //     let matrix = test_utils::asymm_4x4_csr()?;
    //     let b = test_utils::source_for_unit_solution(&matrix);
    //     let mut x = Vector::from(vec![0.0; b.len()]);
    //     let preconditioner = Sor::new(1.0, &matrix)?;
    //     let mut gmres = GmresBuilder::new()
    //         .with_max_iter(50)
    //         .with_restart(2)
    //         .with_tolerance(1E-8)
    //         .build();

    //     gmres.solve(&matrix, &preconditioner, &b, &mut x)?;
    //     log::debug!("debug test");

    //     Ok(())
    // }
}
