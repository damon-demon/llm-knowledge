/**
 * 带种子的伪随机数：mulberry32（32 位状态，每次加一个奇数常数再混合）。rl-basics 的图（随机游走、多臂老虎机）用它，
 * 同一个种子给出同一串数，读数才能写死在测试里。solutions/rl-basics/mulberry32.py 是逐位相同的 Python 版本，两边的测试锁同样的前几个数。
 */
export function mulberry32(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
