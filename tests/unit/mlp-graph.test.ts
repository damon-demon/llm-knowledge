import { describe, expect, it } from 'vitest';
import { edgeEnds, MLP_EDGES, MLP_EQ, MLP_FORWARD, MLP_ORDER, MLP_STEP_COUNT, MLP_USES, mlpCurrent, mlpPhase, MG } from '../../src/lib/mlp-graph';

describe('mlpPhase', () => {
  it('runs 4 forward steps and then 5 backward steps', () => {
    expect(MLP_STEP_COUNT).toBe(9);
    expect(MLP_ORDER.slice(0, MLP_FORWARD)).toEqual(['z1', 'h', 'z2', 'loss']);
    expect(MLP_ORDER.slice(MLP_FORWARD)).toEqual(['dz2', 'dw2', 'dh', 'dz1', 'dw1']);
  });
  it('marks earlier nodes done, the current one now, later ones todo', () => {
    expect(mlpPhase('z1', 0)).toBe('now');
    expect(mlpPhase('h', 0)).toBe('todo');
    expect(mlpPhase('loss', 4)).toBe('done');
    expect(mlpPhase('dz2', 4)).toBe('now');
    expect(mlpPhase('dw1', 8)).toBe('now');
    expect(MLP_ORDER.map((n) => mlpPhase(n, 8)).filter((p) => p === 'done')).toHaveLength(8);
  });
  it('names the node computed at each step', () => {
    expect(mlpCurrent(0)).toBe('z1');
    expect(mlpCurrent(4)).toBe('dz2');
    expect(mlpCurrent(8)).toBe('dw1');
    expect(() => mlpCurrent(9)).toThrow('mlpCurrent: step must be an integer in [0, 8], got 9');
  });
  it('rejects steps outside the graph', () => {
    expect(() => mlpPhase('z1', 9)).toThrow('mlpPhase: step must be an integer in [0, 8], got 9');
    expect(() => mlpPhase('z1', -1)).toThrow('got -1');
    expect(() => mlpPhase('z1', 1.5)).toThrow('got 1.5');
  });
});

describe('graph wiring', () => {
  it('feeds every node from exactly one edge, in an order where inputs come first', () => {
    for (const n of MLP_ORDER) expect(MLP_EDGES.filter((e) => e.to === n)).toHaveLength(1);
    for (const e of MLP_EDGES) {
      if (e.from !== 'x') expect(MLP_ORDER.indexOf(e.from)).toBeLessThan(MLP_ORDER.indexOf(e.to));
    }
  });
  it('only reads forward values from the cache during backward', () => {
    for (const [node, uses] of Object.entries(MLP_USES)) {
      expect(MLP_ORDER.indexOf(node as (typeof MLP_ORDER)[number])).toBeGreaterThanOrEqual(MLP_FORWARD);
      for (const u of uses ?? []) if (u !== 'x') expect(MLP_ORDER.indexOf(u)).toBeLessThan(MLP_FORWARD);
    }
    expect(MLP_USES.dw2).toEqual(['h']);
  });
  it('has an equation for every step', () => {
    expect(Object.keys(MLP_EQ).sort()).toEqual([...MLP_ORDER].sort());
  });
  it('connects same-row nodes side to side and rows top to bottom', () => {
    expect(edgeEnds(MLP_EDGES[0])).toEqual({ x1: 44, y1: 25, x2: 76, y2: 25 });
    // backward 在中间一行从右往左：dz2 → dh
    expect(edgeEnds(MLP_EDGES[6])).toEqual({ x1: 224, y1: 77, x2: 190, y2: 77 });
    // L 的底边 → dz₂ 的右边
    expect(edgeEnds(MLP_EDGES[4])).toEqual({ x1: 316, y1: 36, x2: 264, y2: 77 });
    // dz₂ 的底边 → dW₂ 的顶边
    expect(edgeEnds(MLP_EDGES[5])).toEqual({ x1: 244, y1: 88, x2: 207, y2: MG.ROWS[2] });
  });
});
