import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { FA_STEP_DEFS, FlashFigure } from '../../src/components/viz/FlashAttentionStepper';
import {
  FA_BLOCK,
  FA_BW,
  FA_GRID,
  FA_MINI,
  FA_N,
  FA_S,
  FA_STEP_COUNT,
  faX,
  faY,
  frameAt,
  FX,
  kvBlocks,
  logsumexp,
  loopTrace,
  mX,
  mY,
  onlineRow,
  pairCount,
  rescales,
  splitKv,
  standardTraffic,
  tiledTraffic,
} from '../../src/lib/flash-attention';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const r4 = (x: number) => Number(x.toFixed(4));
const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('flash-attention data', () => {
  it('standard attention reads and writes 4Nd + 4N² numbers: 320 for 8 tokens and d = 2, 256 of them S and P', () => {
    expect(standardTraffic(8, 2)).toEqual({ qkvo: 64, sp: 256, total: 320 });
    expect(standardTraffic(1024, 64).sp / standardTraffic(1024, 64).qkvo).toBe(16);
  });
  it('causal: Q block i needs K/V blocks 0..i, 10 of 16 pairs; with a block size that does not divide the length, 9 of 12', () => {
    expect([0, 1, 2, 3].map((i) => kvBlocks(i, 8, 2, 2, true))).toEqual([1, 2, 3, 4]);
    expect([0, 1, 2, 3].map((i) => kvBlocks(i, 8, 2, 2, false))).toEqual([4, 4, 4, 4]);
    expect(pairCount(8, 2, 2, true)).toBe(10);
    expect(pairCount(8, 2, 2, false)).toBe(16);
    // 7 个 token、Q 块长 3、K/V 块长 2：Q 块的最后一行是 2、5、6，要算 2、3、4 个 K/V 块
    expect([0, 1, 2].map((i) => kvBlocks(i, 7, 3, 2, true))).toEqual([2, 3, 4]);
    expect(pairCount(7, 3, 2, true)).toBe(9);
  });
  it('the tiled forward reads Q once, K and V once per pair, writes O and one logsumexp per row: 168, causal 120', () => {
    expect(tiledTraffic(8, 2, 2, 2, false)).toEqual({ q: 16, kv: 128, o: 16, lse: 8, total: 168 });
    expect(tiledTraffic(8, 2, 2, 2, true)).toEqual({ q: 16, kv: 80, o: 16, lse: 8, total: 120 });
    // 最后一块不满时只读它实际的 1 个位置
    expect(tiledTraffic(7, 2, 3, 2, true)).toEqual({ q: 14, kv: 68, o: 14, lse: 7, total: 103 });
    expect(tiledTraffic(7, 2, 3, 2, false).kv).toBe(84);
  });
  it('online softmax over rows 6 and 7: m, ℓ after each block, three rescales, and the logsumexp of the whole row', () => {
    const [a, b] = [6, 7].map((r) => onlineRow(FA_S[r], FA_BLOCK));
    expect(a.steps.map((s) => s.m)).toEqual([1, 1, 2.5, 2.5]);
    expect(b.steps.map((s) => s.m)).toEqual([1, 2, 2, 3]);
    expect(r4(a.steps[0].l)).toBe(1.6065);
    expect(r4(b.steps[0].l)).toBe(1.3679);
    expect(a.steps[0].scale).toBe(0);
    expect(rescales(a.steps).map((s) => [s.j, s.argmax, r4(s.scale)])).toEqual([[2, 4, 0.2231]]);
    expect(rescales(b.steps).map((s) => [s.j, s.argmax, r4(s.scale)])).toEqual([
      [1, 2, 0.3679],
      [3, 6, 0.3679],
    ]);
    expect(r4(a.lse)).toBe(3.3339);
    expect(r4(b.lse)).toBe(3.7303);
    for (const r of [6, 7]) expect(r4(onlineRow(FA_S[r], FA_BLOCK).lse)).toBe(r4(logsumexp(FA_S[r])));
    // 每个块里最大分数的位置是整行里的列号：块 1 的 [0, 3] 里最大的 3 在第 3 列，不是 j * 块长
    expect(onlineRow([0, 1, 0, 3], 2).steps[1].argmax).toBe(3);
    // 分数整体加上一个很大的数也不溢出，logsumexp 跟着加上同一个数
    expect(r4(onlineRow(FA_S[7].map((s) => s + 1000), FA_BLOCK).lse)).toBe(r4(b.lse + 1000));
  });
  it('split-KV: four partial logsumexps merge into the full row, the weights add up to 1', () => {
    const s = splitKv(FA_S[7], FA_BLOCK);
    expect(s.parts.map(r4)).toEqual([1.3133, 2.2014, 1.4741, 3.2014]);
    expect(r4(s.lse)).toBe(3.7303);
    expect(s.weights.map((w) => Number(w.toFixed(3)))).toEqual([0.089, 0.217, 0.105, 0.589]);
    expect(r4(s.weights.reduce((x, y) => x + y, 0))).toBe(1);
    // 每段的 logsumexp 和合并都先减最大值：分数加上 1000 也不溢出
    expect(r4(splitKv(FA_S[7].map((x) => x + 1000), FA_BLOCK).lse)).toBe(r4(s.lse + 1000));
  });
  it('loop order: FlashAttention visits K/V blocks in the outer loop and writes O back 16 times, FlashAttention-2 the other way round, 4 times', () => {
    const fa1 = loopTrace('fa1', 4);
    const fa2 = loopTrace('fa2', 4);
    expect(fa1.visit[0]).toEqual([1, 5, 9, 13]);
    expect(fa1.visit.map((row) => row[0])).toEqual([1, 2, 3, 4]);
    expect(fa2.visit[0]).toEqual([1, 2, 3, 4]);
    expect(fa2.visit[3]).toEqual([13, 14, 15, 16]);
    expect(fa1.oWrites).toBe(16);
    expect(fa2.oWrites).toBe(4);
  });
  it('the six frames: layouts, which cells are in SRAM, which raise m, which are masked or skipped', () => {
    const frames = Array.from({ length: FA_STEP_COUNT }, (_, i) => frameAt(i));
    expect(frames.map((f) => f.layout)).toEqual(['grid', 'grid', 'grid', 'grid', 'order', 'decode']);
    expect(frames[0].cells.flat().every((k) => k === 'hbm')).toBe(true);
    expect(frames[1].cells[6]).toEqual(['tile', 'tile', 'todo', 'todo', 'todo', 'todo', 'todo', 'todo']);
    expect(frames[1].cells.slice(0, 6).flat().every((k) => k === 'idle')).toBe(true);
    expect(frames[2].cells[6].map((k, c) => (k === 'max' ? c : -1)).filter((c) => c >= 0)).toEqual([4]);
    expect(frames[2].cells[7].map((k, c) => (k === 'max' ? c : -1)).filter((c) => c >= 0)).toEqual([2, 6]);
    const causal = frames[3].cells;
    expect(causal.flat().filter((k) => k === 'skip').length).toBe(24);
    expect(causal.flat().filter((k) => k === 'mask').length).toBe(4);
    expect(causal.map((row) => row.map((k) => k[0]).join(''))).toEqual(['dmssssss', 'ddssssss', 'dddmssss', 'ddddssss', 'dddddmss', 'ddddddss', 'dddddddm', 'dddddddd']);
    expect(frames.map((f) => f.numbered)).toEqual([[], [6, 7], [6, 7], [], [], [7]]);
    expect(() => frameAt(FA_STEP_COUNT)).toThrow();
    expect(FA_STEP_DEFS).toHaveLength(FA_STEP_COUNT);
  });
  it('the geometry fits: the 8 × 8 grid, the two loop-order grids and the decode box are inside the board', () => {
    expect(FA_BW).toBe(46);
    expect(FA_GRID).toBe(202);
    expect(faX(FA_N - 1) + FX.CELL).toBeLessThanOrEqual(FX.W);
    expect(faY(FA_N - 1) + FX.CELL).toBeLessThanOrEqual(FX.H - 4);
    expect(faX(FA_BLOCK) - faX(FA_BLOCK - 1) - FX.CELL).toBe(FX.BGAP);
    expect(FX.M_X[0] + FA_MINI).toBeLessThan(FX.M_X[1] - 34);
    expect(mX(1, 3) + FX.M_CELL).toBeLessThanOrEqual(FX.W - 8);
    expect(mY(3) + FX.M_CELL + 13).toBeLessThanOrEqual(FX.H);
    expect(FX.D_BOX_Y + FX.D_BOX_H).toBeLessThanOrEqual(FX.H);
  });
});

describe('FlashFigure', () => {
  it('step 1: 64 cells in HBM and the standard traffic', () => {
    const html = renderToStaticMarkup(<FlashFigure step={0} />);
    expect(html).not.toContain('<!-- -->');
    expect(count(html, /class="fax__cell fax__cell--hbm"/g)).toBe(64);
    expect(v(html, 'hbm')).toBe('320');
    expect(v(html, 'sp')).toBe('256');
    expect(v(html, 'qkvo')).toBe('64');
    expect(count(html, /fax__head"[^>]*>K、V 块</g)).toBe(1);
    expect(count(html, /fax__head"[^>]*>\d</g)).toBe(4);
    expect(count(html, /fax__label"[^>]*>Q 块 \d</g)).toBe(4);
    expect(html).toContain('示意：');
  });
  it('step 2: the tile in SRAM is linked to the code, rows 6 and 7 show their scores', () => {
    const html = renderToStaticMarkup(<FlashFigure step={1} />);
    expect(html).not.toContain('<!-- -->');
    expect(count(html, /class="fax__cell fax__cell--tile" data-rc="\d-\d" data-hl="tile"/g)).toBe(4);
    expect(count(html, /class="fax__cell fax__cell--todo"/g)).toBe(12);
    expect(count(html, /<p class="fax__row" data-hl="tile">/g)).toBe(1);
    expect([v(html, 'm6'), v(html, 'l6'), v(html, 'm7'), v(html, 'l7')]).toEqual(['1.0', '1.607', '1.0', '1.368']);
    expect([v(html, 'hbm'), v(html, 'kv')]).toEqual(['168', '128']);
    expect(html).toContain('data-rc="6-4"><rect');
    expect(html).toMatch(/data-rc="7-6"><rect[^>]*><\/rect><text[^>]*>3\.0<\/text>/);
  });
  it('step 3: the three cells that raise m and the rescale row are linked, logsumexp of rows 6 and 7', () => {
    const html = renderToStaticMarkup(<FlashFigure step={2} />);
    expect(html).not.toContain('<!-- -->');
    expect([...html.matchAll(/fax__cell--max" data-rc="(\d-\d)" data-hl="rescale"/g)].map((m) => m[1])).toEqual(['6-4', '7-2', '7-6']);
    expect(count(html, /<p class="fax__row" data-hl="rescale">/g)).toBe(1);
    expect([v(html, 'm6'), v(html, 'm7')]).toEqual(['1.0 → 1.0 → 2.5 → 2.5', '1.0 → 2.0 → 2.0 → 3.0']);
    expect([v(html, 'rescales'), v(html, 'f6'), v(html, 'f7')]).toEqual(['3', '0.223', '0.368、0.368']);
    expect([v(html, 'lse6'), v(html, 'lse7')]).toEqual(['3.334', '3.730']);
  });
  it('step 4: six skipped blocks linked to the code, four masked cells, the causal traffic', () => {
    const html = renderToStaticMarkup(<FlashFigure step={3} />);
    expect(html).not.toContain('<!-- -->');
    expect([...html.matchAll(/class="fax__skip" data-hl="skip" data-ij="(\d-\d)"/g)].map((m) => m[1])).toEqual(['0-1', '0-2', '0-3', '1-2', '1-3', '2-3']);
    expect(count(html, /class="fax__cell fax__cell--mask"/g)).toBe(4);
    expect(count(html, /class="fax__cell fax__cell--done"/g)).toBe(36);
    expect(count(html, />跳过</g)).toBe(6);
    expect([v(html, 'blocks'), v(html, 'skip'), v(html, 'masked'), v(html, 'hbm')]).toEqual(['10 / 16', '6', '4', '120']);
    expect(html).toContain('（不带 causal 是 168，标准实现是 320）');
  });
  it('step 5: the two loop orders, FlashAttention-2 linked to the code', () => {
    const html = renderToStaticMarkup(<FlashFigure step={4} />);
    expect(html).not.toContain('<!-- -->');
    expect(count(html, /class="fax__mc"/g)).toBe(32);
    expect(count(html, /<g class="fax__mini fax__mini--fa2" data-hl="order">/g)).toBe(1);
    expect(count(html, /<p class="fax__row" data-hl="order">/g)).toBe(1);
    expect([v(html, 'o1'), v(html, 'o2'), v(html, 'par')]).toEqual(['16', '4', '4']);
    // 左图第 0 行是 1、5、9、13，右图第 0 行是 1、2、3、4
    const rows = [...html.matchAll(/data-ij="0-\d"><rect[^>]*><\/rect><text[^>]*>(\d+)</g)].map((m) => m[1]);
    expect(rows).toEqual(['1', '5', '9', '13', '1', '2', '3', '4']);
    expect(html).toContain('>FlashAttention-2</text>');
  });
  it('step 6: one decode row in four segments, each with its logsumexp, merged into the full row', () => {
    const html = renderToStaticMarkup(<FlashFigure step={5} />);
    expect(html).not.toContain('<!-- -->');
    expect(count(html, /class="fax__cell fax__cell--done" data-rc="7-\d"/g)).toBe(8);
    expect(count(html, /class="fax__seg"/g)).toBe(4);
    expect(count(html, /<g class="fax__merge" data-hl="merge">/g)).toBe(1);
    expect(count(html, /<p class="fax__row" data-hl="merge">/g)).toBe(1);
    expect([...html.matchAll(/class="fax__lse"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['1.313', '2.201', '1.474', '3.201']);
    expect(v(html, 'parts')).toBe('1.313、2.201、1.474、3.201');
    expect(v(html, 'weights')).toBe('0.089、0.217、0.105、0.589');
    expect([v(html, 'lse'), v(html, 'full')]).toEqual(['3.730', '3.730']);
    expect(html).toContain('按 logsumexp 合并：3.730');
  });
  it('every step has its own data-hl keys and no step links a key it does not draw', () => {
    const keys = Array.from({ length: FA_STEP_COUNT }, (_, i) => [...new Set([...renderToStaticMarkup(<FlashFigure step={i} />).matchAll(/data-hl="(\w+)"/g)].map((m) => m[1]))]);
    expect(keys).toEqual([[], ['tile'], ['rescale'], ['skip'], ['order'], ['merge']]);
  });
});
