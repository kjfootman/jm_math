#!/bin/bash

# TEST_NAME="vector_from_mtx"
# TEST_NAME="diagonal"
# TEST_NAME="gauss_seidel"
# TEST_NAME="vector_spmv"
# TEST_NAME="conjugate_gradient"
# TEST_NAME="gmres"
# TEST_NAME="mgs_gmres_symm"
# TEST_NAME="mgs_gmres_asymm"
# TEST_NAME="hh_gmres_symm"
TEST_NAME="hh_gmres_asymm"
# TEST_NAME="dq_gmres_symm"
# TEST_NAME="dq_gmres_asymm"
# TEST_NAME="solve_lower_col_major"
# TEST_NAME="vectorScaleAddAssignMany"
# TEST_NAME="sor_preconditioner"

BASE=$(dirname "$0")
cd "$BASE/.." || exit && pwd

RUST_LOG=jm_lib=debug cargo test "$TEST_NAME" -- --nocapture
# RUST_LOG=jm_lib=info cargo test -r "$TEST_NAME" -- --nocapture
