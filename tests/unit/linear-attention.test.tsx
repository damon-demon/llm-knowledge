import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import LinAttnPanel from '../../src/components/viz/LinAttnPanel';
import { cellX, cellY, chipX, countVia, decodeMemory, GRID, LIN_C, LIN_KINDS, LIN_T, LN, S_X, via } from '../../src/lib/linear-attention';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('linear-attention data', () => {
  it('every form sees the same 36 causal pairs; only how each pair is computed differs', () => {
    for (const k of LIN_KINDS) expect(countVia(k, 'pair') + countVia(k, 'state')).toBe((LIN_T * (LIN_T + 1)) / 2);
    for (const k of LIN_KINDS) expect(countVia(k, null)).toBe((LIN_T * (LIN_T - 1)) / 2);
    expect(LIN_KINDS.map((k) => countVia(k, 'pair'))).toEqual([36, 36, 0, 20]);
    expect(LIN_KINDS.map((k) => countVia(k, 'state'))).toEqual([0, 0, 36, 16]);
  });
  it('chunkwise computes pairs inside a chunk explicitly and pairs across chunks through the state', () => {
    expect(LIN_C).toBe(4);
    expect(via('chunk', 3, 0)).toBe('pair');
    expect(via('chunk', 3, 3)).toBe('pair');
    expect(via('chunk', 4, 3)).toBe('state');
    expect(via('chunk', 4, 4)).toBe('pair');
    expect(via('chunk', 7, 0)).toBe('state');
    expect(via('chunk', 2, 3)).toBeNull();
    expect(via('recurrent', 5, 5)).toBe('state');
    expect(via('softmax', 0, 1)).toBeNull();
  });
  it('decode memory: all keys and values for softmax, one state for the recurrent forms', () => {
    expect(LIN_KINDS.map(decodeMemory)).toEqual(['8 组 k、v', '改用 recurrent', '1 个 S', '1 个 S']);
  });
  it('the grid, the chips and the state block fit in the board', () => {
    expect(GRID).toBe(87);
    expect(cellX(LIN_T - 1) + LN.CELL).toBe(LN.X0 + GRID);
    expect(LN.X0 + GRID).toBeLessThanOrEqual(LN.W - 4);
    expect(cellY(LIN_T - 1) + LN.CELL).toBeLessThan(LN.MEM_Y - LN.S_H / 2);
    expect(chipX(LIN_T - 1) + LN.CHIP).toBeLessThanOrEqual(LN.X0 + GRID);
    expect(S_X + LN.S_W / 2).toBe(LN.X0 + GRID / 2);
    expect(LN.MEM_Y + LN.S_H / 2).toBeLessThanOrEqual(LN.H - 4);
  });
});

describe('LinAttnPanel', () => {
  it('softmax: 36 explicit pairs, 28 masked cells, 8 key-value chips and no state', () => {
    const out = renderToStaticMarkup(<LinAttnPanel kind="softmax" />);
    expect(out).toContain('<div class="lna" data-lna="softmax">');
    expect(count(out, /class="lna__cell lna__cell--pair"/g)).toBe(36);
    expect(count(out, /class="lna__cell lna__cell--masked"/g)).toBe(28);
    expect(count(out, /class="lna__cell lna__cell--state"/g)).toBe(0);
    expect(count(out, /class="lna__chip"/g)).toBe(8);
    expect(out).not.toContain('lna__s');
    expect(out).toContain('<g class="lna__pairs" data-hl="pair">');
    expect(out).toContain('<p class="lna__row" data-hl="pair">显式算 <b data-v="pair">36</b> 对</p>');
    expect(out).toContain('<p class="lna__row">解码存 <b data-v="mem">8 组 k、v</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('parallel: the same 36 explicit pairs, nothing kept for decoding', () => {
    const out = renderToStaticMarkup(<LinAttnPanel kind="parallel" />);
    expect(count(out, /class="lna__cell lna__cell--pair"/g)).toBe(36);
    expect(count(out, /class="lna__chip"/g)).toBe(0);
    expect(out).not.toContain('lna__s');
    expect(out).toContain('<p class="lna__row">解码<b data-v="mem">改用 recurrent</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('recurrent: no explicit pair, all 36 pairs go through one state S', () => {
    const out = renderToStaticMarkup(<LinAttnPanel kind="recurrent" />);
    expect(count(out, /class="lna__cell lna__cell--pair"/g)).toBe(0);
    expect(out).not.toContain('data-hl="pair"><rect');
    expect(count(out, /class="lna__cell lna__cell--state"/g)).toBe(36);
    expect(out).toContain('<g class="lna__via" data-hl="state">');
    expect(out).toContain(`<g class="viz-block viz-tone-latent lna__s" data-hl="state"><rect class="viz-block__rect" x="${S_X}"`);
    expect(out).toContain('<b data-v="pair">0</b>');
    expect(out).toContain('<p class="lna__row" data-hl="state">解码存 <b data-v="mem">1 个 S</b></p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('chunkwise: 20 pairs inside the two chunks, 16 across them through the state', () => {
    const out = renderToStaticMarkup(<LinAttnPanel kind="chunk" />);
    expect(count(out, /class="lna__cell lna__cell--pair"/g)).toBe(20);
    expect(count(out, /class="lna__cell lna__cell--state"/g)).toBe(16);
    expect(out).toContain('<g class="lna__via" data-hl="chunk">');
    expect(out).toContain(`<rect class="lna__cell lna__cell--state" data-i="4" data-j="0" x="${cellX(0)}" y="${cellY(4)}"`);
    expect(out).toContain('<b data-v="pair">20</b>');
    expect(out).toContain('data-hl="state"><rect');
    expect(out).not.toContain('<!-- -->');
  });
});
