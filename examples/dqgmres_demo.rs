#![allow(non_snake_case)]
mod common;

use jm_lib::{linear_algebra::preconditioner::Preconditioner, prelude::*};
use std::time::Instant;

fn main() -> Result<(), Error> {
    // env_logger::builder().is_test(false).try_init()?;
    // common::init_env_logger();
    common::init_env_logger()?;

    // let M = CSRMatrix::from_mtx("resources/mtx/bcsstk16.mtx")?;
    // let M = CSRMatrix::from_mtx("resources/mtx/bcsstk18.mtx")?;
    let M = CSRMatrix::from_mtx("resources/mtx/raefsky3.mtx")?;
    let b = get_source(&M);
    let mut dqgmres = msolver::DqgmresBuilder::new()
        .with_max_iter(10000)
        .with_window(30)
        // .with_window(1)
        // .with_window(2)
        .with_tolerance(1E-12)
        // .with_tolerance(1E-8)
        .build();
    let mut x = Vector::new(M.rows());

    let start = Instant::now();
    // let precon = pc::Idendity::new();
    let precon = pc::Jacobi::new(&M)?;

    match dqgmres.solve(&M, &precon, &b, &mut x) {
        Ok(_) => {
            log::info!("Solver: {} {}", dqgmres.label(), precon.label());
            log::info!(
                "Iteration: {}, Residual: {:.2E}",
                dqgmres.iter(),
                dqgmres.residual()
            );
        }
        Err(e) => {
            log::error!("{e}");
        }
    }

    log::info!("Elapsed time: {:.2} sec", start.elapsed().as_secs_f32());

    // x.iter()
    //     .enumerate()
    //     .for_each(|(i, value)| println!("x[{i}] = {value:.4}"));

    Ok(())
}

fn get_source(M: &CSRMatrix) -> Vector {
    let ia = M.row_ptr();
    let aa = M.values();

    let arr = ia
        .windows(2)
        .map(|range| {
            let start = range[0] as usize;
            let end = range[1] as usize;

            aa[start..end].iter().sum::<f64>()
        })
        .collect::<Vec<_>>();

    Vector::from(arr)
}
