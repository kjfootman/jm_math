use crate::error::Error;

#[derive(Debug)]
pub struct LevelSchedule {
    level_ptr: Vec<usize>,
    perm: Vec<u32>,
}

impl LevelSchedule {
    pub fn build(depth: &[u32]) -> Result<LevelSchedule, Error> {
        let n = depth.len();

        // 빈 입력 검증
        if n == 0 {
            return Err(Error::ValueError("depth must not be empty".into()));
        }

        // u32 인덱스 범위 검증
        if n > u32::MAX as usize {
            return Err(Error::ValueError("number of rows exceeds u32 range".into()));
        }

        let num_levels = depth
            .iter()
            .copied()
            .max()
            .ok_or_else(|| Error::ValueError("depth must not be empty".into()))?
            + 1;

        let mut level_ptr = vec![0usize; num_levels as usize + 1];

        // 1. 레벨별 행 개수 집계
        for &d in depth.iter() {
            level_ptr[d as usize + 1] += 1;
        }

        // 2. 누적합 -> 각 레벨의 시작 오프셋
        for lev in 0..num_levels {
            level_ptr[lev as usize + 1] += level_ptr[lev as usize];
        }

        // 3. O(n) 버킷 배치 (동일 레벨 내 0..n 순서 보존)
        let mut cursor = level_ptr[..num_levels as usize].to_vec();
        let mut perm = vec![0u32; n];
        for (row, &d) in depth.iter().enumerate() {
            let pos = cursor[d as usize];
            // perm[pos] = row as u32;
            perm[pos] = u32::try_from(row)
                .map_err(|_| Error::ValueError("row index exceeds u32".into()))?;
            cursor[d as usize] += 1;
        }

        Ok(LevelSchedule { level_ptr, perm })
    }

    pub fn num_levels(&self) -> usize {
        self.level_ptr.len() - 1
    }

    pub fn rows(&self, level: usize) -> &[u32] {
        // 해당 레벨에 속한 행 인덱스 반환
        let start = self.level_ptr[level];
        let end = self.level_ptr[level + 1];

        &self.perm[start..end]
    }

    pub fn level_ptr(&self) -> &[usize] {
        &self.level_ptr
    }

    pub fn permutation(&self) -> &[u32] {
        &self.perm
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    #[test]
    fn build_level_schedule() -> Result<(), Error> {
        let depth = vec![0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5];
        let level_schedule = LevelSchedule::build(&depth)?;

        let level_ptr: &[usize] = &level_schedule.level_ptr;
        let perm: &[u32] = &level_schedule.perm;

        // build 테스트
        assert_eq!(vec![0, 1, 3, 6, 9, 11, 12], level_ptr);
        assert_eq!(vec![0, 1, 4, 2, 5, 8, 3, 6, 9, 7, 10, 11], perm);

        // 총 레벨 개수 테스트
        assert_eq!(level_schedule.num_levels(), 6);

        // 각 레벨에 포함된 행 테스트
        assert_eq!(level_schedule.rows(0), &[0]);
        assert_eq!(level_schedule.rows(1), &[1, 4]);
        assert_eq!(level_schedule.rows(2), &[2, 5, 8]);
        assert_eq!(level_schedule.rows(3), &[3, 6, 9]);
        assert_eq!(level_schedule.rows(4), &[7, 10]);
        assert_eq!(level_schedule.rows(5), &[11]);

        Ok(())
    }
}
