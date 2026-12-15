import { describe, expect, it } from 'vitest';
import { fsdpFrame, FSDP_STEP_COUNT, heldCount, isSharded, zeroBytesPerParam, zeroCommPerParam } from '../../src/lib/zero';

describe('zeroBytesPerParam', () => {
  it('reproduces the ZeRO paper numbers for 7.5B parameters on 64 GPUs', () => {
    const gb = (stage: 0 | 1 | 2 | 3) => (7.5e9 * zeroBytesPerParam(stage, 64)) / 1e9;
    expect(gb(0)).toBeCloseTo(120, 6);
    expect(gb(1)).toBeCloseTo(31.4, 1);
    expect(gb(2)).toBeCloseTo(16.6, 1);
    expect(gb(3)).toBeCloseTo(1.875, 6);
  });
  it('gives 16, 7, 5.5 and 4 bytes per parameter on 4 GPUs', () => {
    expect([0, 1, 2, 3].map((s) => zeroBytesPerParam(s as 0 | 1 | 2 | 3, 4))).toEqual([16, 7, 5.5, 4]);
  });
  it('rejects a non-integer GPU count', () => {
    expect(() => zeroBytesPerParam(1, 0)).toThrow('gpus must be a positive integer');
  });
});

describe('isSharded / zeroCommPerParam', () => {
  it('shards optimizer states, then gradients, then parameters', () => {
    expect([0, 1, 2, 3].map((s) => isSharded(s as 0 | 1 | 2 | 3, 'optim'))).toEqual([false, true, true, true]);
    expect([0, 1, 2, 3].map((s) => isSharded(s as 0 | 1 | 2 | 3, 'grad'))).toEqual([false, false, true, true]);
    expect([0, 1, 2, 3].map((s) => isSharded(s as 0 | 1 | 2 | 3, 'param'))).toEqual([false, false, false, true]);
  });
  it('costs 2Ψ per step up to ZeRO-2 and 3Ψ for ZeRO-3', () => {
    expect([0, 1, 2, 3].map((s) => zeroCommPerParam(s as 0 | 1 | 2 | 3))).toEqual([2, 2, 2, 3]);
  });
});

describe('fsdpFrame', () => {
  const held = (step: number) => {
    const f = fsdpFrame(step);
    return [heldCount(f.param[0]), heldCount(f.grad[0])];
  };
  it('gathers parameters before forward and backward, and keeps only one shard otherwise', () => {
    expect(Array.from({ length: FSDP_STEP_COUNT }, (_, s) => held(s))).toEqual([
      [1, 0],
      [4, 0],
      [1, 0],
      [4, 0],
      [4, 4],
      [1, 1],
      [1, 1],
    ]);
  });
  it('names the collective of each step', () => {
    expect(Array.from({ length: FSDP_STEP_COUNT }, (_, s) => fsdpFrame(s).collective)).toEqual([
      null,
      'all-gather',
      null,
      'all-gather',
      null,
      'reduce-scatter',
      null,
    ]);
  });
  it('keeps GPU g on shard g after reduce-scatter and marks the update on that shard', () => {
    const rs = fsdpFrame(5);
    expect(rs.grad.map((row) => row.indexOf('new'))).toEqual([0, 1, 2, 3]);
    expect(fsdpFrame(6).param.map((row) => row.indexOf('new'))).toEqual([0, 1, 2, 3]);
  });
  it('rejects steps outside the range', () => {
    expect(() => fsdpFrame(7)).toThrow('step must be in [0, 6]');
  });
});
