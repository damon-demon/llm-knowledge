import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import SparseMaskPanel from '../../src/components/viz/SparseMaskPanel';
import { cellOf, countCells, finePairs, scoreText, selectedBlocks, selectedTokens, SP, SP_FULL, SP_GRID, SP_KINDS, SP_T, spX, spY } from '../../src/lib/sparse-attention';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('sparse-attention data', () => {
  it('no panel reads the future, and the cells of each panel add up to the 136 causal pairs', () => {
    expect(SP_FULL).toBe(136);
    for (const k of SP_KINDS) {
      expect(countCells(k, 'future')).toBe(120);
      for (let i = 0; i < SP_T; i++) for (let j = i + 1; j < SP_T; j++) expect(cellOf(k, i, j)).toBe('future');
    }
    expect(['win', 'block', 'cmp'].map((c) => countCells('nsa', c as 'win'))).toEqual([58, 36, 42]);
    expect(['block', 'skip'].map((c) => countCells('moba', c as 'block'))).toEqual([88, 48]);
    expect(['token', 'skip'].map((c) => countCells('dsa', c as 'token'))).toEqual([58, 78]);
    expect(SP_KINDS.map(finePairs)).toEqual([94, 88, 58]);
  });
  it('block selection: the current block is always chosen and counts toward k = 2; the other block comes from before it', () => {
    expect(selectedBlocks(0)).toEqual([0]);
    expect(selectedBlocks(3)).toEqual([0]);
    expect(selectedBlocks(5)).toEqual([0, 1]);
    expect(selectedBlocks(8)).toEqual([1, 2]);
    // 第 3 块的 query：第 1 块的平均最高，选中；key 9 所在的第 2 块被块内平均拉低，落选
    for (const i of [12, 13, 14, 15]) expect(selectedBlocks(i)).toEqual([1, 3]);
    expect(cellOf('moba', 15, 9)).toBe('skip');
    expect(cellOf('moba', 15, 15)).toBe('block');
  });
  it('token selection: exactly 4 tokens per query (all of them before that), and the needle is always kept once it is visible', () => {
    for (let i = 0; i < SP_T; i++) expect(selectedTokens(i)).toHaveLength(Math.min(4, i + 1));
    expect(selectedTokens(2)).toEqual([0, 1, 2]);
    expect(selectedTokens(12)).toEqual([0, 6, 9, 12]);
    expect(selectedTokens(15)).toEqual([0, 9, 14, 15]);
    for (let i = 9; i < SP_T; i++) expect(cellOf('dsa', i, 9)).toBe('token');
  });
  it('NSA: the window covers the last 4 tokens across block borders; the rest of the complete blocks are only seen through the compressed branch', () => {
    expect(cellOf('nsa', 13, 10)).toBe('win');
    expect(cellOf('nsa', 13, 9)).toBe('cmp');
    expect(cellOf('nsa', 13, 5)).toBe('block');
    expect(cellOf('nsa', 13, 0)).toBe('cmp');
    expect(cellOf('nsa', 4, 0)).toBe('block');
    expect(SP_KINDS.map(scoreText)).toEqual(['打分 28 个块摘要', '打分 24 个块', 'indexer 打分 136 对']);
  });
  it('the key strip and the grid fit in the board', () => {
    expect(SP_GRID).toBe(133);
    expect(spX(SP_T - 1) + SP.CELL).toBe(SP.X0 + SP_GRID);
    expect(SP.X0 + SP_GRID).toBeLessThanOrEqual(SP.W - 4);
    expect(SP.IMP_Y + SP.CELL).toBeLessThan(SP.Y0);
    expect(spY(SP_T - 1) + SP.CELL).toBeLessThanOrEqual(SP.H - 4);
    expect(spX(4) - spX(3)).toBe(SP.CELL + SP.BGAP);
  });
});

describe('SparseMaskPanel', () => {
  it('NSA: window, selected blocks and compressed blocks, with the key strip on top', () => {
    const out = renderToStaticMarkup(<SparseMaskPanel kind="nsa" />);
    expect(out).toContain('<div class="spx" data-spx="nsa">');
    expect(count(out, /class="spx__key"/g)).toBe(16);
    expect(out).toContain(`<rect class="spx__key" data-j="9" x="${spX(9)}" y="${SP.IMP_Y}" width="7" height="7" fill-opacity="0.9"></rect>`);
    expect(count(out, /class="spx__cell spx__cell--win"/g)).toBe(58);
    expect(count(out, /class="spx__cell spx__cell--block"/g)).toBe(36);
    expect(count(out, /class="spx__cell spx__cell--cmp"/g)).toBe(42);
    expect(count(out, /class="spx__cell spx__cell--future"/g)).toBe(120);
    expect(out).not.toContain('spx__cell--skip');
    expect(out).toContain('<g class="spx__g spx__g--block" data-hl="block">');
    expect(out).toContain('<g class="spx__g spx__g--win" data-hl="win">');
    expect(out).toContain('<g class="spx__g spx__g--cmp">');
    expect(out).toContain('<p class="spx__row">逐个读 <b data-v="fine">94</b> 对</p>');
    expect(out).toContain('<p class="spx__row" data-v="score">打分 28 个块摘要</p>');
    expect(out).toContain('<p class="spx__row" data-hl="kv">KV 存 <b data-v="kv">16</b> 个 token</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('MoBA: only whole blocks, the rest is skipped', () => {
    const out = renderToStaticMarkup(<SparseMaskPanel kind="moba" />);
    expect(count(out, /class="spx__cell spx__cell--block"/g)).toBe(88);
    expect(count(out, /class="spx__cell spx__cell--skip"/g)).toBe(48);
    expect(out).not.toContain('data-hl="win"');
    expect(out).toContain(`<rect class="spx__cell spx__cell--skip" data-i="15" data-j="9" x="${spX(9)}" y="${spY(15)}"`);
    expect(out).toContain('<b data-v="fine">88</b>');
    expect(out).toContain('打分 24 个块');
    expect(out).toContain('<p class="spx__row" data-hl="kv">KV 存 <b data-v="kv">16</b> 个 token</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('DSA: single tokens, scattered, and the indexer scores every visible pair', () => {
    const out = renderToStaticMarkup(<SparseMaskPanel kind="dsa" />);
    expect(count(out, /class="spx__cell spx__cell--token"/g)).toBe(58);
    expect(count(out, /class="spx__cell spx__cell--skip"/g)).toBe(78);
    expect(out).toContain('<g class="spx__g spx__g--token" data-hl="token">');
    expect(out).not.toContain('data-hl="block"');
    expect(out).toContain(`<rect class="spx__cell spx__cell--token" data-i="15" data-j="9" x="${spX(9)}" y="${spY(15)}"`);
    expect(out).toContain('<p class="spx__row" data-v="score">indexer 打分 136 对</p>');
    expect(out).toContain('<p class="spx__row" data-hl="kv">KV 存 <b data-v="kv">16</b> 个 token</p>');
    expect(out).not.toContain('<!-- -->');
  });
});
