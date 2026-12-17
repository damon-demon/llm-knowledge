import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import PagedKvPanel from '../../src/components/viz/PagedKvPanel';
import {
  allocate,
  blockNotes,
  kvSlots,
  PKV,
  PKV_BLOCK,
  PKV_BLOCKS,
  PKV_KINDS,
  PKV_MAX_LEN,
  pkvCells,
  pkvX,
  pkvY,
  promptSlots,
  rowLabel,
  wasted,
} from '../../src/lib/paged-attention';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const kinds = (k: (typeof PKV_KINDS)[number]) => pkvCells(k).map((row) => row.map((c) => c.kind).join(' '));

describe('paged-attention data', () => {
  it('paged without sharing: blocks are taken one at a time from the free list, B and C each keep a copy of the prompt', () => {
    const a = allocate(false);
    expect(a.tables).toEqual({ A: [0, 5], B: [1, 2], C: [3, 4] });
    expect(a.lens).toEqual({ A: 7, B: 7, C: 7 });
    expect(a.ref).toEqual([1, 1, 1, 1, 1, 1, 0, 0]);
    expect(a.copies).toEqual([]);
    // 每个序列 ⌈7 / 4⌉ = 2 块
    for (const s of ['A', 'B', 'C'] as const) expect(a.tables[s]).toHaveLength(Math.ceil(a.lens[s] / PKV_BLOCK));
  });
  it('copy-on-write: C forks B, the full prompt block stays shared and only the partial block is copied, by the first writer', () => {
    const a = allocate(true);
    expect(a.tables).toEqual({ A: [0, 3], B: [1, 4], C: [1, 2] });
    expect(a.ref).toEqual([1, 2, 1, 1, 1, 0, 0, 0]);
    expect(a.copies).toEqual([[2, 4]]);
  });
  it('cells: the contiguous layout reserves 10 slots per sequence; paging leaves one empty slot per sequence', () => {
    expect(PKV_MAX_LEN).toBe(10);
    expect(kinds('contiguous')).toEqual([
      'a a a a',
      'a a a waste',
      'waste waste r2 r2',
      'r2 r2 r2 r2',
      'r2 waste waste waste',
      'r2 r2 r2 r2',
      'r2 r2 r2 waste',
      'waste waste ext ext',
    ]);
    expect(kinds('paged')).toEqual(['a a a a', 'r2 r2 r2 r2', 'r2 r2 r2 waste', 'r2 r2 r2 r2', 'r2 r2 r2 waste', 'a a a waste', 'free free free free', 'free free free free']);
    expect(kinds('cow')).toEqual(['a a a a', 'shared shared shared shared', 'r2 r2 r2 waste', 'a a a waste', 'copy copy copy waste', 'free free free free', 'free free free free', 'free free free free']);
    // 格子里写的是这个 token 在自己序列里的位置
    expect(pkvCells('cow')[4].map((c) => c.text)).toEqual(['4', '5', '6', '']);
    expect(pkvCells('contiguous')[2].map((c) => c.text)).toEqual(['', '', '0', '1']);
  });
  it('readouts: KV slots, wasted slots, prompt slots', () => {
    expect(PKV_KINDS.map(kvSlots)).toEqual([21, 21, 17]);
    expect(PKV_KINDS.map((k) => wasted(k).internal)).toEqual([9, 3, 3]);
    expect(PKV_KINDS.map((k) => wasted(k).external)).toEqual([2, 0, 0]);
    expect(PKV_KINDS.map(promptSlots)).toEqual([12, 12, 8]);
    // 槽数对得上：存了 KV 的 + 浪费的 + 空闲块的槽 = 32
    expect(kvSlots('cow') + wasted('cow').internal + 3 * PKV_BLOCK).toBe(PKV_BLOCKS * PKV_BLOCK);
  });
  it('notes on the right say what each physical block holds', () => {
    expect(blockNotes('paged')).toEqual(['A 块 0', 'B 块 0', 'B 块 1', 'C 块 0', 'C 块 1', 'A 块 1', '空闲', '空闲']);
    expect(blockNotes('cow')).toEqual(['A 块 0', 'B、C 块 0 ×2', 'C 块 1', 'A 块 1', 'B 块 1（复制）', '空闲', '空闲', '空闲']);
    expect(blockNotes('contiguous')).toEqual(['A 预留 10 槽', '', 'B 预留 10 槽', '', '', 'C 预留 10 槽', '', '剩 2 槽']);
    expect([0, 7].map((r) => rowLabel('paged', r))).toEqual(['块 0', '块 7']);
    expect([0, 7].map((r) => rowLabel('contiguous', r))).toEqual(['槽 0', '槽 28']);
  });
  it('the geometry fits: header, 8 rows of 4 slots and the notes inside the board', () => {
    expect(pkvX(3) + PKV.CW).toBeLessThanOrEqual(PKV.NOTE_X - 4);
    expect(PKV.HEAD_Y).toBeLessThan(PKV.Y0);
    expect(pkvY(PKV_BLOCKS - 1) + PKV.CH).toBeLessThanOrEqual(PKV.H - 4);
  });
});

describe('PagedKvPanel', () => {
  it('contiguous: 21 token slots, 9 internal and 2 external fragments under waste, no block table', () => {
    const out = renderToStaticMarkup(<PagedKvPanel kind="contiguous" />);
    expect(out).toContain('<div class="pkv" data-pkv="contiguous">');
    expect(count(out, /class="pkv__cell pkv__cell--(a|r2)"/g)).toBe(21);
    expect(count(out, /class="pkv__cell pkv__cell--waste"/g)).toBe(9);
    expect(count(out, /class="pkv__cell pkv__cell--ext"/g)).toBe(2);
    expect(out).toContain('<g class="pkv__g pkv__g--waste" data-hl="waste">');
    expect(out).toContain('<g class="pkv__g pkv__g--ext" data-hl="waste">');
    expect(out).toContain(`<g class="pkv__cell pkv__cell--ext" data-bo="7-3"><rect x="${pkvX(3)}" y="${pkvY(7)}"`);
    expect(out).not.toContain('data-hl="table"');
    expect(out).toContain('<p class="pkv__row">存了 KV 的槽 <b data-v="kv">21</b> / 32</p>');
    expect(out).toContain('<p class="pkv__row" data-hl="waste">按最大长度 10 预留，没用上的 <b data-v="internal">9</b> 个槽是内部碎片</p>');
    expect(out).toContain('<p class="pkv__row" data-hl="waste">最后剩 <b data-v="external">2</b> 个槽，放不下下一个要 10 个槽的请求（外部碎片）</p>');
    expect(out).toContain('<b data-v="prompt">12</b>');
    expect(out).not.toContain('<!-- -->');
  });
  it('paged: 6 blocks in use, one empty slot at the end of each sequence, two free blocks and the block tables', () => {
    const out = renderToStaticMarkup(<PagedKvPanel kind="paged" />);
    expect(count(out, /class="pkv__cell pkv__cell--waste"/g)).toBe(3);
    expect(count(out, /class="pkv__cell pkv__cell--free"/g)).toBe(8);
    expect(out).not.toContain('data-hl="cow"');
    expect(out).not.toContain('data-hl="shared"');
    expect(out).toContain('<p class="pkv__row" data-hl="waste">每个序列最后一块没填满，空着 <b data-v="internal">3</b> 个槽</p>');
    expect(out).toContain('<p class="pkv__row">空闲 <b data-v="free">2</b> 块，哪个序列都能接着用</p>');
    expect(out).toContain('<p class="pkv__row" data-hl="table">块表 A <b data-v="ta">0、5</b> · B <b data-v="tb">1、2</b> · C <b data-v="tc">3、4</b></p>');
    expect(count(out, /class="pkv__note"/g)).toBe(8);
    expect(out).not.toContain('<!-- -->');
  });
  it('copy-on-write: the shared block and its note under shared, the copied block and its note under cow', () => {
    const out = renderToStaticMarkup(<PagedKvPanel kind="cow" />);
    expect(out).toContain('<g class="pkv__g pkv__g--shared" data-hl="shared">');
    expect(out).toContain('<g class="pkv__g pkv__g--copy" data-hl="cow">');
    expect(count(out, /class="pkv__cell pkv__cell--shared"/g)).toBe(4);
    expect(count(out, /class="pkv__cell pkv__cell--copy"/g)).toBe(3);
    expect(out).toContain('<text class="pkv__note" data-hl="shared"');
    expect(out).toContain('<text class="pkv__note" data-hl="cow"');
    expect(out).toContain('<b data-v="kv">17</b>');
    expect(out).toContain('<b data-v="prompt">8</b>');
    expect(out).toContain('<p class="pkv__row" data-hl="cow">写时复制 <b data-v="copies">1</b> 次：B 写新 token 之前，先把共用的块 2 复制成块 4</p>');
    expect(out).toContain('<p class="pkv__row" data-hl="shared">块 1 由 B、C 共用，引用计数 <b data-v="ref">2</b></p>');
    expect(out).toContain('块表 A <b data-v="ta">0、3</b> · B <b data-v="tb">1、4</b> · C <b data-v="tc">1、2</b>');
    expect(out).toContain('空闲 <b data-v="free">3</b> 块');
    expect(out).toContain('空着 <b data-v="internal">3</b> 个槽');
    expect(out).not.toContain('<!-- -->');
  });
});
