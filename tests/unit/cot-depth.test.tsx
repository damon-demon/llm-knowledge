import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import CotPanel from '../../src/components/viz/CotPanel';
import { cellY, colX, COT, COT_BOTTOM, COT_H, COT_IN_Y, COT_W, cotColumns, decodeFlops, generatedTokens, LAYERS, serialDepth, writeBackPath } from '../../src/lib/cot-depth';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('cot-depth data', () => {
  it('direct answering reads the prompt and answers at the last position; CoT writes two thoughts back first', () => {
    expect(cotColumns('direct')).toEqual([
      { input: '23×', output: null, onPath: false },
      { input: '17=', output: '391', onPath: true },
    ]);
    expect(cotColumns('cot').map((c) => [c.input, c.output])).toEqual([
      ['23×', null],
      ['17=', '230'],
      ['230', '161'],
      ['161', '391'],
    ]);
    // 写回：每一列生成的 token 就是下一列的输入
    const cols = cotColumns('cot');
    for (let i = 1; i < cols.length - 1; i++) expect(cols[i + 1].input).toBe(cols[i].output);
  });
  it('the serial depth before the answer is L times the number of generated tokens', () => {
    expect(generatedTokens('direct')).toBe(1);
    expect(generatedTokens('cot')).toBe(3);
    expect(serialDepth(LAYERS, generatedTokens('direct'))).toBe(4);
    expect(serialDepth(LAYERS, generatedTokens('cot'))).toBe(12);
    expect(cotColumns('cot').filter((c) => c.onPath).length * LAYERS).toBe(12);
    // cot-depth-calc：32 层的模型，先写 200 个 token 再写 1 个答案 token
    expect(serialDepth(32, 201)).toBe(6432);
    expect(decodeFlops(8e9, 1)).toBe(1.6e10);
    expect(decodeFlops(8e9, 201)).toBeCloseTo(3.216e12, 0);
  });
  it('cells, labels and write-back arrows fit in the board', () => {
    expect(colX(3) + COT.COL_W).toBe(COT_W);
    expect(cellY(LAYERS - 1)).toBe(COT.TOP);
    expect(cellY(0) + COT.CELL_H).toBe(COT_BOTTOM);
    expect(COT_IN_Y).toBeGreaterThan(COT_BOTTOM);
    expect(COT_IN_Y).toBeLessThan(COT_H);
    const p = writeBackPath(1);
    expect(p.from.x).toBeGreaterThan(colX(1) + COT.COL_W);
    expect(p.from.x).toBeLessThan(colX(2));
    expect(p.end.x).toBeGreaterThan(p.from.x);
  });
});

describe('CotPanel', () => {
  it('direct: the last prompt column is the whole serial path and its top layer writes the answer', () => {
    const out = renderToStaticMarkup(<CotPanel kind="direct" />);
    expect(out).toContain('<div class="cot" data-cot="direct">');
    expect(count(out, /class="viz-block viz-tone-muted cot__cell"/g)).toBe(4);
    expect(count(out, /class="viz-block viz-tone-accent cot__cell cot__cell--path" data-hl="depth"/g)).toBe(4);
    expect(count(out, /class="cot__out" data-hl="tokens"/g)).toBe(1);
    expect(out).toContain('>391</text>');
    expect(out).not.toContain('cot__back');
    expect(out).toContain('<p class="cot__row" data-hl="depth">答案之前的串行深度：<b data-v="depth">4</b> 层</p>');
    expect(out).toContain('<p class="cot__row" data-hl="tokens">生成的 token：<b data-v="tokens">1</b> 个（391）</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('CoT: three columns on the path, two write-back arrows and three generated tokens', () => {
    const out = renderToStaticMarkup(<CotPanel kind="cot" />);
    expect(count(out, /class="viz-block viz-tone-muted cot__cell"/g)).toBe(4);
    expect(count(out, /cot__cell--path" data-hl="depth"/g)).toBe(12);
    expect(count(out, /<g class="cot__back" data-hl="depth">/g)).toBe(2);
    expect(count(out, /class="cot__out" data-hl="tokens"/g)).toBe(3);
    expect(count(out, /class="cot__in"/g)).toBe(4);
    expect(out).toContain('<b data-v="depth">12</b> 层（4 × 3）</p>');
    expect(out).toContain('<b data-v="tokens">3</b> 个（230、161、391）</p>');
    expect(out).not.toContain('<!-- -->');
  });
});
