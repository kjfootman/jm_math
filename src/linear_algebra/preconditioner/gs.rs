use crate::{error::Error, linear_algebra::level_schedule::LevelSchedule};

pub struct GaussSeidel {}

#[cfg(test)]
mod tests {
    use crate::error::Error;

    // #[test]
    // fn build_level_schedule() -> Result<(), Error> {
    //     let depth = vec![0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5];
    //     let num_levels = 6;

    //     let n = depth.len();
    //     let mut level_ptr = vec![0usize; num_levels + 1];

    //     // 1. 레벨별 행 개수 집계
    //     for &d in depth.iter() {
    //         level_ptr[d + 1] += 1;
    //     }

    //     // 2. 누적합 -> 각 레벨의 시작 오프셋
    //     for lev in 0..num_levels {
    //         level_ptr[lev + 1] += level_ptr[lev];
    //     }

    //     // 3. O(n) 버킷 배치 (동일 레벨 내 0..n 순서 보존)
    //     let mut cursor = level_ptr[..num_levels].to_vec();
    //     let mut perm = vec![0u32; n];
    //     for (row, &d) in depth.iter().enumerate() {
    //         let pos = cursor[d];
    //         perm[pos] = row as u32;
    //         cursor[d] += 1;
    //     }

    //     perm.iter()
    //         .enumerate()
    //         .for_each(|(i, v)| println!("q[{i}] = {v}"));

    //     println!();
    //     level_ptr
    //         .iter()
    //         .enumerate()
    //         .for_each(|(i, v)| println!("level[{i}] = {v}"));

    //     Ok(())
    // }
}
