import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import FineGrainedPanel from '../../src/components/viz/FineGrainedPanel';
import { activeUnits, bigX, bigY, choose, combos, FG, FG_H, FG_SMALL_H, FG_SMALL_W, FINE, FINE_KINDS, smallX, smallY, thousands, totalUnits } from '../../src/lib/fine-grained';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('fine-grained data', () => {
  it('C(n, k) is exact, including the DeepSeekMoE example of 16 experts top-2 against 64 top-8', () => {
    expect(choose(8, 2)).toBe(28);
    expect(choose(32, 8)).toBe(10518300);
    expect(choose(31, 7)).toBe(2629575);
    expect(choose(16, 2)).toBe(120);
    expect(choose(64, 8)).toBe(4426165368);
    expect(choose(5, 0)).toBe(1);
    expect(choose(3, 4)).toBe(0);
  });
  it('splitting keeps the total and the active parameters; only the number of combinations grows', () => {
    expect(FINE_KINDS.map((k) => totalUnits(FINE[k]))).toEqual([8, 8, 8]);
    expect(FINE_KINDS.map((k) => activeUnits(FINE[k]))).toEqual([2, 2, 2]);
    // 共享 expert 每个 token 都经过，不算在组合里：是 C(31, 7)，不是 C(32, 8) 或 C(31, 8)
    expect(FINE_KINDS.map((k) => combos(FINE[k]))).toEqual([28, 10518300, 2629575]);
    for (const k of FINE_KINDS) {
      const s = FINE[k];
      expect(s.picked).toHaveLength(s.k);
      expect(new Set(s.picked).size).toBe(s.k);
      for (const p of s.picked) expect(p).toBeGreaterThanOrEqual(s.shared);
      for (const p of s.picked) expect(p).toBeLessThan(s.routed + s.shared);
    }
    expect(thousands(10518300)).toBe('10,518,300');
    expect(thousands(28)).toBe('28');
  });
  it('four small blocks tile one big block, and every block fits in the board', () => {
    expect(FG_SMALL_W * 2 + FG.SMALL_GAP).toBe(FG.BIG_W);
    expect(FG_SMALL_H * 2 + FG.SMALL_GAP).toBe(FG.BIG_H);
    for (let b = 0; b < 8; b++) {
      expect(smallX(4 * b)).toBe(bigX(b));
      expect(smallY(4 * b)).toBe(bigY(b));
      expect(smallX(4 * b + 3) + FG_SMALL_W).toBe(bigX(b) + FG.BIG_W);
      expect(smallY(4 * b + 3) + FG_SMALL_H).toBe(bigY(b) + FG.BIG_H);
    }
    expect(bigX(3) + FG.BIG_W).toBeLessThanOrEqual(FG.W - FG.X0);
    expect(bigY(7) + FG.BIG_H).toBeLessThan(FG_H);
  });
});

describe('FineGrainedPanel', () => {
  it('coarse: 8 experts, 2 picked, 28 combinations, no shared expert', () => {
    const out = renderToStaticMarkup(<FineGrainedPanel kind="coarse" />);
    expect(out).toContain('<div class="fgx" data-fgx="coarse">');
    expect(count(out, /class="viz-block /g)).toBe(8);
    expect(count(out, /class="viz-block viz-tone-accent"/g)).toBe(2);
    expect(out).toContain('<g class="fgx__picked" data-hl="active">');
    expect(out).not.toContain('data-hl="shared"><rect');
    expect(out).toContain('<b data-v="active">2</b>');
    expect(out).toContain('份 = 2 × 1</p>');
    expect(out).toContain('<p class="fgx__row" data-hl="combo">路由组合 <b data-v="combo">28</b></p>');
    expect(out).toContain('<p class="fgx__row" data-hl="shared">共享 expert：<b data-v="shared">没有</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('fine: 32 quarter-size experts, 8 picked, 10,518,300 combinations', () => {
    const out = renderToStaticMarkup(<FineGrainedPanel kind="fine" />);
    expect(count(out, /class="viz-block /g)).toBe(32);
    expect(count(out, /class="viz-block viz-tone-accent"/g)).toBe(8);
    expect(out).toMatch(new RegExp(`<rect class="viz-block__rect" x="${smallX(2)}" y="${smallY(2)}" width="${FG_SMALL_W}" height="${FG_SMALL_H}"`));
    expect(out).toContain('<b data-v="active">2</b>');
    expect(out).toContain('份 = 8 × 1/4</p>');
    expect(out).toContain('<b data-v="combo">10,518,300</b>');
    expect(out).not.toContain('<!-- -->');
  });
  it('shared: block 0 is the shared expert every token goes through, 7 of the other 31 are picked', () => {
    const out = renderToStaticMarkup(<FineGrainedPanel kind="shared" />);
    expect(count(out, /class="viz-block /g)).toBe(32);
    expect(count(out, /class="viz-block viz-tone-accent"/g)).toBe(7);
    expect(out).toMatch(new RegExp(`<g class="viz-block viz-tone-latent fgx__shared" data-hl="shared"><rect class="viz-block__rect" x="${smallX(0)}" y="${smallY(0)}"`));
    expect(out).toContain('份 = (1+7) × 1/4</p>');
    expect(out).toContain('<b data-v="active">2</b>');
    expect(out).toContain('<b data-v="combo">2,629,575</b>');
    expect(out).toContain('<b data-v="shared">1 个</b>');
    expect(out).not.toContain('<!-- -->');
  });
});
