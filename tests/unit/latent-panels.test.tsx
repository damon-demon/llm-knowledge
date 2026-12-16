import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import LatentPanel from '../../src/components/viz/LatentPanel';
import { extraPositions, feedPath, LAT, LAT_BOTTOM, LAT_H, LAT_IN_Y, latentColumns, latX, LOOP_X, loopBlocks, loopBlockY, loopDepth, LOOPS, THOUGHTS } from '../../src/lib/latent-panels';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('latent-panels data', () => {
  it('CoT writes sampled tokens back, the continuous panel writes hidden states back, and each next column reads what the last one wrote', () => {
    expect(latentColumns('cot')).toEqual([
      { input: { kind: 'prompt', text: '题' }, output: { kind: 'token', text: 't₁' } },
      { input: { kind: 'token', text: 't₁' }, output: { kind: 'token', text: 't₂' } },
      { input: { kind: 'token', text: 't₂' }, output: { kind: 'answer', text: '答' } },
    ]);
    const cont = latentColumns('continuous');
    expect(cont.map((c) => [c.input.kind, c.output.kind])).toEqual([
      ['prompt', 'vector'],
      ['vector', 'vector'],
      ['vector', 'answer'],
    ]);
    for (let i = 0; i < THOUGHTS; i++) expect(cont[i + 1].input).toEqual(cont[i].output);
  });
  it('the unrolled panels add one position per thought, the loop adds none; the loop is prelude, r passes of one block, then coda', () => {
    expect([extraPositions('cot'), extraPositions('continuous'), extraPositions('loop')]).toEqual([2, 2, 0]);
    expect(loopBlocks(3).map((b) => b.role)).toEqual(['prelude', 'recur', 'recur', 'recur', 'coda']);
    expect(() => loopBlocks(0)).toThrow();
    expect(() => loopBlocks(1.5)).toThrow();
    // latent-cost：前段 2 层、循环块 4 层、后段 2 层，走 32 遍是 132 层的串行深度
    expect(loopDepth(2, 4, 2, 32)).toBe(132);
    expect(loopDepth(2, 4, 2, 1)).toBe(8);
  });
  it('columns, write-back arrows and the loop blocks fit in the board', () => {
    expect(latX(THOUGHTS) + LAT.COL_W).toBe(LAT.W);
    expect(LAT_IN_Y).toBeGreaterThan(LAT_BOTTOM);
    expect(LAT_IN_Y + 6).toBeLessThanOrEqual(LAT_H);
    const p = feedPath(0);
    expect(p.from.x).toBeGreaterThan(latX(0) + LAT.COL_W);
    expect(p.from.x).toBeLessThan(latX(1));
    expect(p.end.x).toBeGreaterThan(p.from.x);
    // r + 2 块从下往上排满 L 层方块的高度，互不重叠
    const n = LOOPS + 2;
    expect(loopBlockY(0, LOOPS).y + loopBlockY(0, LOOPS).h).toBeCloseTo(LAT_BOTTOM, 9);
    expect(loopBlockY(n - 1, LOOPS).y).toBeCloseTo(LAT.TOP, 9);
    for (let j = 1; j < n; j++) expect(loopBlockY(j, LOOPS).y + loopBlockY(j, LOOPS).h).toBeLessThan(loopBlockY(j - 1, LOOPS).y);
    // 循环面板的括号和「× 3」在画板里
    expect(LOOP_X + LAT.LOOP_W + 3 + LAT.BRACKET + 4 + 22).toBeLessThan(LAT.W);
  });
});

describe('LatentPanel', () => {
  it('cot: three columns of L layers, two token write-backs and the answer', () => {
    const out = renderToStaticMarkup(<LatentPanel kind="cot" />);
    expect(out).toContain('<div class="lat" data-lat="cot">');
    expect(count(out, /class="viz-block viz-tone-muted lat__layers"/g)).toBe(3);
    expect(count(out, /<g class="lat__feed" data-hl="feed"><path class="lat__hit" d="(M [^"]+)"><\/path><path class="lat__line" d="\1">/g)).toBe(2);
    expect(count(out, /class="lat__out lat__tok lat__tok--mid"/g)).toBe(2);
    expect(out).toContain('>答</text>');
    expect(out).not.toContain('lat__vec');
    expect(out).toContain('<p class="lat__row" data-hl="feed">写回：<b data-v="feed">采样出的 token</b></p>');
    expect(out).toContain('<p class="lat__row" data-hl="len">序列多出 <b data-v="len">2</b> 个位置</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('continuous: hidden-state vectors instead of tokens on the write-back path', () => {
    const out = renderToStaticMarkup(<LatentPanel kind="continuous" />);
    expect(count(out, /<g class="lat__feed" data-hl="feed">/g)).toBe(2);
    expect(count(out, /class="viz-block viz-tone-accent lat__out lat__vec"/g)).toBe(2);
    expect(count(out, /class="viz-block viz-tone-accent lat__in lat__vec"/g)).toBe(2);
    expect(count(out, /class="viz-block__cell"/g)).toBe(4 * 3);
    expect(out).not.toContain('lat__tok--mid');
    expect(out).toContain('<b data-v="feed">最后一层的隐状态</b>');
    expect(out).toContain('<b data-v="len">2</b>');
    expect(out).not.toContain('<!-- -->');
  });
  it('loop: one position, three passes of the same block bracketed, and the sequence does not grow', () => {
    const out = renderToStaticMarkup(<LatentPanel kind="loop" />);
    expect(count(out, /class="viz-block viz-tone-accent lat__blk lat__blk--recur" data-hl="loop"/g)).toBe(3);
    expect(count(out, /lat__blk--prelude/g)).toBe(1);
    expect(count(out, /lat__blk--coda/g)).toBe(1);
    expect(out).toMatch(/<g class="lat__bracket" data-hl="loop"><path class="lat__hit" d="(M [^"]+)"><\/path><path class="lat__line" d="\1">/);
    expect(out).toContain('>× 3</text>');
    expect(out).not.toContain('lat__feed');
    expect(out).not.toContain('data-hl="feed"');
    expect(out).toContain('<p class="lat__row" data-hl="loop">同一个循环块走 <b data-v="loop">3</b> 遍</p>');
    expect(out).toContain('<b data-v="len">0</b>');
    expect(out).not.toContain('<!-- -->');
  });
});
