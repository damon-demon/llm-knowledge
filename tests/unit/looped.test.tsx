import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import LoopDepthPanel from '../../src/components/viz/LoopDepthPanel';
import { cellOf, kvEntries, layerCount, LP, LP_CAPS, LP_KINDS, LP_ROWS, LP_SCORES, LP_T, lpDepths, lpX, lpY, passOf, rowLabel, tokenLayers, uniqueLayers } from '../../src/lib/looped';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('looped data', () => {
  it('the router keeps 6, 4, 2 tokens and only re-scores the ones it kept last time', () => {
    expect(LP_CAPS).toEqual([6, 4, 2]);
    expect(lpDepths()).toEqual([3, 1, 2, 3, 2, 1]);
    // 第 3 遍 token 5 的打分最高，可它第 2 遍已经退出，不能回来
    expect(LP_SCORES[2][5]).toBeGreaterThan(Math.max(...LP_SCORES[2].slice(0, 5)));
    const d = lpDepths();
    for (let t = 0; t < LP_T; t++) expect(d[t]).toBeGreaterThanOrEqual(1);
    expect([1, 2, 3].map((k) => d.filter((x) => x >= k).length)).toEqual(LP_CAPS);
  });
  it('rows: prelude, the 2-layer block three times, coda; the standard model has 8 different layers', () => {
    expect(LP_ROWS).toBe(8);
    expect(Array.from({ length: LP_ROWS }, (_, r) => rowLabel('dense', r))).toEqual(['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L7', 'L8']);
    expect(Array.from({ length: LP_ROWS }, (_, r) => rowLabel('loop', r))).toEqual(['前段', '块 1', '块 2', '块 1', '块 2', '块 1', '块 2', '后段']);
    expect(Array.from({ length: LP_ROWS }, (_, r) => passOf(r))).toEqual([0, 1, 1, 2, 2, 3, 3, 0]);
  });
  it('cells: MoR skips the passes after a token exits, the other two never skip', () => {
    for (let r = 0; r < LP_ROWS; r++) for (let t = 0; t < LP_T; t++) expect(cellOf('dense', r, t)).toBe('layer');
    expect([0, 1, 7].map((r) => cellOf('loop', r, 0))).toEqual(['pre', 'shared', 'post']);
    expect(Array.from({ length: LP_ROWS }, (_, r) => cellOf('mor', r, 1))).toEqual(['pre', 'shared', 'shared', 'exit', 'exit', 'exit', 'exit', 'post']);
    expect(Array.from({ length: LP_ROWS }, (_, r) => cellOf('mor', r, 2))).toEqual(['pre', 'shared', 'shared', 'shared', 'shared', 'exit', 'exit', 'post']);
    expect(cellOf('mor', 6, 0)).toBe('shared');
  });
  it('readouts: 8, 4, 4 distinct layers; 48, 48, 36 layer passes; KV entries follow the passes', () => {
    expect(LP_KINDS.map(uniqueLayers)).toEqual([8, 4, 4]);
    expect(LP_KINDS.map((k) => tokenLayers(k))).toEqual([[8, 8, 8, 8, 8, 8], [8, 8, 8, 8, 8, 8], [8, 4, 6, 8, 6, 4]]);
    expect(LP_KINDS.map(layerCount)).toEqual([48, 48, 36]);
    expect(LP_KINDS.map(kvEntries)).toEqual([48, 48, 36]);
    // 只看循环块：MoR 的 KV 是 2 × (6 + 4 + 2) = 24，循环块 × 3 是 36，比例 (3 + 1)/(2 · 3)
    expect((kvEntries('mor') - 12) / (kvEntries('loop') - 12)).toBeCloseTo(4 / 6, 12);
  });
  it('the geometry fits: header, 8 rows and the pass labels inside the board', () => {
    expect(lpX(LP_T - 1) + LP.CW).toBe(LP.X0 + 99);
    expect(LP.X0 + 99 + LP.BR_GAP).toBe(LP.BR_X);
    expect(LP.BR_X + 4 + 34).toBeLessThanOrEqual(LP.W);
    expect(LP.HEAD_Y).toBeLessThan(LP.Y0);
    expect(lpY(LP_ROWS - 1) + LP.CH).toBeLessThanOrEqual(LP.H - 4);
  });
});

describe('LoopDepthPanel', () => {
  it('standard: 48 independent layer cells, no shared block, no pass brackets', () => {
    const out = renderToStaticMarkup(<LoopDepthPanel kind="dense" />);
    expect(out).toContain('<div class="lpx" data-lpx="dense">');
    expect(count(out, /class="lpx__cell lpx__cell--layer"/g)).toBe(48);
    expect(out).not.toContain('data-hl="shared"');
    expect(out).not.toContain('lpx__pass');
    expect(count(out, /class="lpx__rowlabel"/g)).toBe(8);
    expect(out).toContain('<p class="lpx__row">独立的层 <b data-v="unique">8</b></p>');
    expect(out).toContain('<p class="lpx__row" data-v="depth">每个 token 过 <b>8</b> 层</p>');
    expect(out).toContain('<p class="lpx__row">层计算 <b data-v="compute">48</b> 次</p>');
    expect(out).toContain('<p class="lpx__row" data-hl="kv">KV 存 <b data-v="kv">48</b> 份</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('looped: one block drawn three times under shared, with three pass brackets', () => {
    const out = renderToStaticMarkup(<LoopDepthPanel kind="loop" />);
    expect(out).toContain('<g class="lpx__g lpx__g--shared" data-hl="shared">');
    expect(count(out, /class="lpx__cell lpx__cell--shared"/g)).toBe(36);
    expect(count(out, /class="lpx__cell lpx__cell--pre"/g)).toBe(6);
    expect(count(out, /class="lpx__cell lpx__cell--post"/g)).toBe(6);
    expect(count(out, /class="lpx__pass"/g)).toBe(3);
    expect(out).toContain('第 3 遍');
    expect(out).not.toContain('data-hl="route"');
    expect(out).toContain('<b data-v="unique">4</b>');
    expect(out).toContain('<p class="lpx__row" data-hl="kv">KV 存 <b data-v="kv">48</b> 份</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('MoR: router depths in the header, skipped cells after exit, fewer passes and KV entries', () => {
    const out = renderToStaticMarkup(<LoopDepthPanel kind="mor" />);
    expect(out).toContain('<g class="lpx__head" data-hl="route">');
    expect(count(out, /class="lpx__cell lpx__cell--shared"/g)).toBe(24);
    expect(count(out, /class="lpx__cell lpx__cell--exit"/g)).toBe(12);
    expect(out).toContain('<g class="lpx__g lpx__g--exit" data-hl="exit">');
    expect(out).toContain(`<rect class="lpx__cell lpx__cell--exit" data-r="3" data-t="1" x="${lpX(1)}" y="${lpY(3)}"`);
    expect(out).toContain('<p class="lpx__row" data-v="depth" data-hl="route">每个 token 过 <b>4</b> 到 <b>8</b> 层</p>');
    expect(out).toContain('<b data-v="compute">36</b>');
    expect(out).toContain('<p class="lpx__row" data-hl="kv">KV 存 <b data-v="kv">36</b> 份</p>');
    expect(out).not.toContain('<!-- -->');
  });
});
