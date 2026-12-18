import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { MdpBellmanFigure, MB_STEP_DEFS, mbPolicyCounts, mbPolicyDiff } from '../../src/components/viz/MdpBellmanStepper';
import {
  MB,
  MB_CELLS,
  MB_GAMMA,
  MB_GOAL,
  MB_LEAF,
  MB_TRAP,
  MB_VSTAR,
  mbBackup,
  mbBestPath,
  mbCell,
  mbFmt,
  mbGreedy,
  mbHistory,
  mbLevel,
  mbMove,
  mbNodeX,
  mbQ,
  mbReadout,
  mbSolve,
  mbStar,
  mbSub,
  mbSup,
  mbTransitions,
  mbUniform,
  supDist,
} from '../../src/lib/mdp-bellman';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('the grid world', () => {
  it('moves stay inside the grid, the slips add up to one, and the two terminal cells do not move', () => {
    expect(mbMove(0, 0)).toBe(0); // 左上角往上撞墙
    expect(mbMove(0, 3)).toBe(1);
    expect(mbMove(15, 1)).toBe(15);
    for (let s = 0; s < MB_CELLS; s++)
      for (let a = 0; a < 4; a++) expect(mbTransitions(s, a).reduce((t, [, p]) => t + p, 0)).toBeCloseTo(1, 12);
    expect(mbTransitions(MB_GOAL, 2)).toEqual([[MB_GOAL, 1]]);
    expect(mbQ(new Array(MB_CELLS).fill(5), MB_TRAP, 0)).toBe(0);
  });
  it('V1 is the expected one-step reward: 0.792 left of the goal, −0.04 elsewhere (the cell left of the trap steers clear)', () => {
    const V1 = mbHistory(1)[1];
    expect(V1[2]).toBeCloseTo(0.8 - 0.004 - 0.004, 12);
    for (let s = 0; s < MB_CELLS; s++) if (![2, MB_GOAL, MB_TRAP].includes(s)) expect(V1[s], `cell ${s}`).toBeCloseTo(-0.04, 12);
    expect(V1[MB_GOAL]).toBe(0);
  });
  it('V2 uses V1 everywhere (a synchronous sweep): 0.52304 and 0.43064 next to that cell, −0.076 elsewhere', () => {
    const V2 = mbHistory(2)[2];
    expect(V2[1]).toBeCloseTo(0.52304, 12);
    expect(V2[6]).toBeCloseTo(0.43064, 12);
    expect(V2[2]).toBeCloseTo(0.86, 3);
    expect(V2[0]).toBeCloseTo(-0.076, 12);
    expect(V2[15]).toBeCloseTo(-0.076, 12);
  });
  it('the readouts of the figure: residual, error and the γ^k bound at k = 0, 1, 2, 5', () => {
    const r = (k: number) => {
      const x = mbReadout(k);
      return [x.residual === null ? null : mbFmt(x.residual), mbFmt(x.error), mbFmt(x.bound)];
    };
    expect(r(0)).toEqual([null, '0.928', '0.928']);
    expect(r(1)).toEqual(['0.792', '0.789', '0.835']);
    expect(r(2)).toEqual(['0.563', '0.673', '0.752']);
    expect(r(5)).toEqual(['0.283', '0.461', '0.548']);
  });
  it('the error shrinks by at least γ every sweep and stays under γ^k times the first error', () => {
    const h = mbHistory(40);
    const e = h.map((V) => supDist(V, MB_VSTAR));
    for (let k = 1; k <= 40; k++) {
      expect(e[k]).toBeLessThanOrEqual(MB_GAMMA * e[k - 1] + 1e-12);
      expect(e[k]).toBeLessThanOrEqual(MB_GAMMA ** k * e[0] + 1e-12);
    }
  });
  it('V* is a fixed point; the residual first drops below 1e−6 at sweep 24', () => {
    expect(supDist(mbBackup(MB_VSTAR), MB_VSTAR)).toBeLessThan(1e-12);
    expect(mbSolve(1e-6).iters).toBe(24);
    expect([0, 1, 2, 4, 11, 12, 15].map((s) => mbFmt(MB_VSTAR[s]))).toEqual(['0.597', '0.749', '0.928', '0.488', '0.204', '0.297', '0.238']);
  });
  it('the greedy policy: right along the top row, up elsewhere, left in the two cells under the trap', () => {
    expect(mbGreedy(MB_VSTAR)).toEqual([3, 3, 3, -1, 0, 0, 0, -1, 0, 0, 0, 2, 0, 0, 0, 2]);
    expect(mbPolicyCounts()).toEqual([9, 0, 2, 3]);
    expect(mbPolicyDiff(5)).toBe(0); // 对 V₅ 贪心已经是最优策略，误差还有 0.461
    expect(mbGreedy(new Array(MB_CELLS).fill(0))[0]).toBe(0); // V = 0 时四个 Q 都是 −0.04，并列取编号小的（往上）
  });
  it('the cell labels: two decimals, a real minus sign, and 0 for tiny values', () => {
    expect(mbCell(0.792)).toBe('0.79');
    expect(mbCell(-0.04)).toBe('−0.04');
    expect(mbCell(-0.004)).toBe('0');
    expect(mbSub(5) + mbSup(12)).toBe('₅¹²');
  });
});

describe('the token tree', () => {
  it('backward induction gives the best of the 8 answers; the uniform policy averages instead', () => {
    expect(mbLevel(2)).toEqual(['aa', 'ab', 'ba', 'bb']);
    expect(mbStar('')).toBe(Math.max(...MB_LEAF));
    expect(mbStar('ab')).toBe(0.9);
    expect(mbStar('b')).toBe(0.7);
    expect(mbBestPath()).toBe('abb');
    expect(mbFmt(mbUniform('a'))).toBe('0.450');
    expect(mbFmt(mbUniform('b'))).toBe('0.475');
  });
  it('the tree and the grid fit the board', () => {
    expect(mbNodeX('')).toBe(160);
    expect(mbNodeX('a')).toBe(84);
    expect(mbNodeX('bbb') + MB.NODE_W / 2).toBeLessThanOrEqual(MB.W);
    expect(mbNodeX('aaa') - MB.NODE_W / 2).toBeGreaterThanOrEqual(0);
    expect(MB.GX + 4 * MB.CELL).toBeLessThan(MB.LEG_X);
    expect(MB.TREE_Y[3] + MB.NODE_H + 11).toBeLessThan(MB.H);
  });
});

describe('MdpBellmanFigure', () => {
  const html = (step: number) => renderToStaticMarkup(<MdpBellmanFigure step={step} />);
  it('seven steps; the first has V0 = 0 and no linked values', () => {
    expect(MB_STEP_DEFS).toHaveLength(7);
    const h = html(0);
    expect(h).toContain('<div class="mdb" data-step="0">');
    expect(h).not.toContain('data-hl="vi"');
    expect(h).toContain('<b data-v="err0">0.928</b>');
    expect(count(h, /class="mdb__v"/g)).toBe(14);
    expect(h).not.toContain('<!-- -->');
  });
  it('steps 2–4: the values, the residual row and the bound', () => {
    const h = html(1);
    expect(count(h, /data-hl="vi"/g)).toBe(1);
    expect(h).toContain('>0.79</text>');
    expect(h).toContain('<p class="mdb__row" data-hl="res">Bellman 残差 ‖V₁ − V₀‖∞ = <b data-v="res">0.792</b></p>');
    expect(h).toContain('离 V* 的误差 ‖V₁ − V*‖∞ = <b data-v="err">0.789</b> ≤ γ¹‖V₀ − V*‖∞ = <b data-v="bound">0.835</b>');
    expect(html(3)).toContain('<b data-v="bound">0.548</b>');
    expect(html(3)).toContain('<p class="mdb__row" data-hl="greedy">对 V₅ 贪心：和最优策略有 <b data-v="diff">0</b> 格不同</p>');
    expect(html(2)).not.toContain('data-v="diff"');
    expect(count(html(3), /mdb__bar--neg/g)).toBe(1); // 只剩左下角是负的
    const topLeft = (h: string) => /data-s="0"><rect[^>]*><\/rect><text class="mdb__v"[^>]*>([^<]*)<\/text>/.exec(h)![1];
    expect([1, 2, 3, 4].map((k) => topLeft(html(k)))).toEqual(['−0.04', '−0.08', '0.53', '0.60']);
    expect(html(3)).not.toContain('<!-- -->');
  });
  it('step 5: the greedy arrows and the counts', () => {
    const h = html(4);
    expect(count(h, /class="mdb__arrow"/g)).toBe(14);
    expect(count(h, /data-a="2"/g)).toBe(2);
    expect(h).toContain('<b data-v="iters">24</b>');
    expect(h).toContain('<p class="mdb__row" data-hl="greedy">对 V* 贪心：<b data-v="up">9</b> 格往上，<b data-v="right">3</b> 格往右，<b data-v="left">2</b> 格往左</p>');
    expect(count(h, /data-hl="greedy"/g)).toBe(2);
    expect(h).not.toContain('<!-- -->');
  });
  it('steps 6–7: the leaves, then V* at every node and the best path', () => {
    const six = html(5);
    expect(count(six, /data-hl="leaf"/g)).toBe(9);
    expect(six).toContain('<b data-v="argmax">abb</b>，<b data-v="max">0.900</b>');
    expect(six).not.toContain('data-hl="backup"');
    expect(six).toContain('>题目</text>');
    const seven = html(6);
    expect(count(seven, /data-hl="backup"/g)).toBe(8);
    expect(count(seven, /mdb__node--best/g)).toBe(4);
    expect(count(seven, /mdb__edge--best/g)).toBe(3);
    expect(seven).toContain('<b data-v="root">0.900</b>，最优回答 <b data-v="path">abb</b>');
    expect(seven).toContain('<b data-v="pia">0.450</b>，V^π(b) = <b data-v="pib">0.475</b>');
    expect(seven).not.toContain('<!-- -->');
  });
});
