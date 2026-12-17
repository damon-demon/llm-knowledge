import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import DeltaRulePanel from '../../src/components/viz/DeltaRulePanel';
import { cellX, cellY, columnHl, combo, DK, DN, DN_KINDS, deltaState, deltaStep, DV, GRID_H, GRID_W, read, readouts, step } from '../../src/lib/delta-toy';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const close = (a: number[][], b: number[][]) => a.forEach((row, i) => row.forEach((x, j) => expect(x).toBeCloseTo(b[i][j], 12)));
const S0 = [
  [1, 2, 3],
  [4, 5, 6],
  [7, 8, 9],
  [1, 0, 1],
];
const v = [2, -1, 0, 3];
const k = [0.6, 0.8, 0];

describe('delta-toy data', () => {
  it('after the same four writes, the four rules leave these states', () => {
    expect(DN_KINDS.map(deltaState)).toEqual([
      [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
      ],
      [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
      ],
      [
        [0, 0, 0],
        [0, 0.5, 0],
        [0, 0, 0.5],
        [1, 0, 0],
      ],
      [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0.25],
        [1, 0, 0],
      ],
    ]);
  });
  it('reading the three keys: linear attention keeps the old value under k₁, the delta rules keep only the new one', () => {
    expect(DN_KINDS.map(readouts)).toEqual([
      ['v₁ + v₁′', 'v₂', 'v₃'],
      ['v₁′', 'v₂', 'v₃'],
      ['v₁′', '0.5 v₂', '0.5 v₃'],
      ['v₁′', 'v₂', '0.25 v₃'],
    ]);
    expect(combo([0, 0, 0, 0])).toBe('0');
  });
  it('a delta step with a unit-norm key and β = 1 makes that key read exactly v; β = 0.5 moves the read halfway', () => {
    read(deltaStep(S0, k, v, 1), k).forEach((x, i) => expect(x).toBeCloseTo(v[i], 12));
    const old = read(S0, k);
    read(deltaStep(S0, k, v, 0.5), k).forEach((x, i) => expect(x).toBeCloseTo(old[i] + 0.5 * (v[i] - old[i]), 12));
    // 和 k 正交的方向不受影响
    const kp = [0.8, -0.6, 0];
    read(deltaStep(S0, k, v, 1), kp).forEach((x, i) => expect(x).toBeCloseTo(read(S0, kp)[i], 12));
  });
  it('reductions: gate 1 is DeltaNet, equal channel gates are Gated DeltaNet, β = 0 leaves only the decay', () => {
    close(step('gated', S0, k, v, 0.7, 1), step('delta', S0, k, v, 0.7));
    close(step('kda', S0, k, v, 0.7, [0.3, 0.3, 0.3]), step('gated', S0, k, v, 0.7, 0.3));
    close(step('delta', S0, k, v, 0), S0);
    close(step('gated', S0, k, v, 0, 0.3), S0.map((r) => r.map((x) => 0.3 * x)));
    close(step('kda', S0, k, v, 0, [1, 1, 0.25]), S0.map((r) => [r[0], r[1], 0.25 * r[2]]));
    close(step('linear', S0, k, v), S0.map((r, i) => r.map((x, j) => x + v[i] * k[j])));
  });
  it('the gate acts before the write: the new value under k₁ is not decayed', () => {
    for (const kind of ['gated', 'kda'] as const) expect(deltaState(kind).map((r) => r[0])).toEqual([0, 0, 0, 1]);
  });
  it('link keys: k₁ is erase everywhere, Gated DeltaNet decays k₂ and k₃, KDA only k₃', () => {
    expect(DN_KINDS.map((kind) => [0, 1, 2].map((j) => columnHl(kind, j)))).toEqual([
      ['erase', undefined, undefined],
      ['erase', undefined, undefined],
      ['erase', 'decay', 'decay'],
      ['erase', undefined, 'channel'],
    ]);
  });
  it('the grid and the labels fit in the board', () => {
    expect(GRID_W).toBe(52);
    expect(GRID_H).toBe(70);
    expect(cellX(DK - 1) + DN.CELL).toBe(DN.X0 + GRID_W);
    expect(DN.X0 + GRID_W).toBeLessThanOrEqual(DN.W - 4);
    expect(cellY(DV - 1) + DN.CELL).toBe(DN.Y0 + GRID_H);
    expect(DN.Y0 + GRID_H).toBeLessThanOrEqual(DN.H - 4);
    expect(DN.Y0).toBeGreaterThanOrEqual(14);
  });
});

describe('DeltaRulePanel', () => {
  it('linear: 12 cells, column k₁ holds both v₁ and v₁′', () => {
    const out = renderToStaticMarkup(<DeltaRulePanel kind="linear" />);
    expect(out).toContain('<div class="dnx" data-dnx="linear">');
    expect(count(out, /class="dnx__cell"/g)).toBe(12);
    expect(count(out, /class="dnx__label"/g)).toBe(7);
    expect(count(out, /data-w="1"/g)).toBe(4);
    expect(out).toContain('<g class="dnx__col" data-j="0" data-hl="erase">');
    expect(out).toContain('<g class="dnx__col" data-j="1">');
    expect(out).toContain(`<rect class="dnx__cell" data-i="0" data-j="0" data-w="1" x="${cellX(0)}" y="${cellY(0)}" width="${DN.CELL}" height="${DN.CELL}" fill-opacity="1"></rect>`);
    expect(out).toContain('<p class="dnx__row" data-hl="erase">读 k₁：<b data-v="k1">v₁ + v₁′</b></p>');
    expect(out).toContain('<p class="dnx__row">读 k₂：<b data-v="k2">v₂</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('delta: the old v₁ under k₁ is erased', () => {
    const out = renderToStaticMarkup(<DeltaRulePanel kind="delta" />);
    expect(count(out, /data-w="1"/g)).toBe(3);
    expect(out).toContain(`<rect class="dnx__cell" data-i="0" data-j="0" data-w="0" x="${cellX(0)}" y="${cellY(0)}" width="${DN.CELL}" height="${DN.CELL}" fill-opacity="0"></rect>`);
    expect(out).toContain('<b data-v="k1">v₁′</b>');
    expect(count(out, /data-hl=/g)).toBe(2);
    expect(out).not.toContain('<!-- -->');
  });
  it('gated: one scalar gate halves k₂ and k₃', () => {
    const out = renderToStaticMarkup(<DeltaRulePanel kind="gated" />);
    expect(count(out, /data-w="0.5"/g)).toBe(2);
    expect(out).toContain('<g class="dnx__col" data-j="1" data-hl="decay">');
    expect(out).toContain('<g class="dnx__col" data-j="2" data-hl="decay">');
    expect(out).toContain('<p class="dnx__row" data-hl="decay">读 k₃：<b data-v="k3">0.5 v₃</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('kda: the channel gate decays only k₃', () => {
    const out = renderToStaticMarkup(<DeltaRulePanel kind="kda" />);
    expect(count(out, /data-w="0.25"/g)).toBe(1);
    expect(out).toContain('<g class="dnx__col" data-j="1">');
    expect(out).toContain('<g class="dnx__col" data-j="2" data-hl="channel">');
    expect(out).toContain('<p class="dnx__row">读 k₂：<b data-v="k2">v₂</b></p>');
    expect(out).toContain('<p class="dnx__row" data-hl="channel">读 k₃：<b data-v="k3">0.25 v₃</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
});
