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
    num_vec: usize,
    iter: usize,
    workspace: Workspace,
}

impl Default for Dqgmres {
    fn default() -> Self {
        let restart = 10;
        Self {
            kind: format!("GMRES({restart})"),
            residual: f64::MAX,
            tolerance: 1E-7,
            max_iter: 500,
            num_vec: 2,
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
        let mut num_vec = self.num_vec;
        let tol = self.tolerance;
        let max_iter = self.max_iter;
        let b_mag = b.magnitude()?;

        *iter = 0;
        *residual = f64::MAX;

        let workspace = &mut self.workspace;
        workspace.set_workspace(m, num_vec);

        let r = &mut workspace.r;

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

    pub fn with_num_vec(mut self, num_vec: usize) -> Self {
        self.num_vec = Some(num_vec);
        self
    }

    pub fn build(self) -> Dqgmres {
        let mut dqgmres = Dqgmres {
            tolerance: self.tolerance.unwrap_or_default(),
            max_iter: self.max_iter.unwrap_or_default(),
            ..Default::default()
        };

        if let Some(num_vec) = self.num_vec {
            dqgmres.num_vec = num_vec
        }

        dqgmres.kind = format!("GMRES({})", dqgmres.num_vec);

        dqgmres
    }
}

#[derive(Debug, Default)]
struct Workspace {
    pub r: Vector,
    pub g: f64,
    pub V: Vec<Vector>,
}

impl Workspace {
    pub fn set_workspace(&mut self, rows: usize, num_vec: usize) {
        if self.r.len() < rows {
            self.r.resize(rows, 0.0);
        }
    }
}
