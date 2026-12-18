# TODO

## 코어 개발

- [x] MKT 파일로터 `CRSMatrix` 행렬 불러오기
- [x] MTK 파일로부터 `Vector` 불러오기
- [x] CSRMatrix에 diag_ptr 필드 추가
- [x] CSRMatrix에 with_diag_ptr 매소드 개발
- [x] Simple coordinate로부터 CSRMatrix 생성 -> CSRMatrix::from_coo
- [x] CSRMatrix row_ptr, col_indices, diag_ptr Vec<u32> 타입으로 수정
- [x] Vecotr::calc_residual - residual 연산 메소드 추가
- [ ] Vector assign 연산 trait 구현 (AddAssign, SubAssign, MulAssign)
- simd fused multiply 구현
  - [x] simd::VectorScaleAdd 구현
  - [x] simd::VectorScaleAddAssign 구현
  - ~~simd::VectorScaleSub 구현~~
  - ~~simd::VectorScaleSubAssign 구현~~
- [x] DenseMatrix 개발
  - [x] Matrix 트레이트 구현
- `MSolver::solve` 메소드의 preconditioner 인자를 `Option<T>` 타입으로 넘길 경우 None 타입 추론 에러 발생
- [x] SPMV 연산 bound check 해제

## 솔버 개발

- [ ] SOR(w) 솔버 개발
- [x] GMRES 솔버 개발
  - [x] Given's rotation 개발
  - [ ] bound_uncheck 적용
- [x] HGMRES 솔버 개발
  - [x] variation 구현
- [ ] DQGMRES 솔버 개발
- [x] Conjugate Gradient 솔버 개발
- [x] Gauss-Seidel 솔버 bound check 해제
- [x] 각 솔버 별 initialize 매소드 추가

## Preconditioner 개발
- [x] Jacobi Preconditioner 개발
- [ ] ILU Preconditioner 개발
- [ ] SOR(w) Preconditioner 개발
- [ ] Level scheduling 기법 개발
