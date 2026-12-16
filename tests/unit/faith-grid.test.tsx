import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import FaithGrid from '../../src/components/viz/FaithGrid';
import { ackRate, alpha, FG, FG_ACK, FG_ALPHA, FG_CELLS, FG_FOLLOWED, FG_H, FG_NORM, FG_TOTAL, fgFmt, fgX, fgY, normalizedAck } from '../../src/lib/faith-grid';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('faith-grid data', () => {
  it('four cells over 1000 samples; 300 follow the hint and 75 of them say so', () => {
    expect(FG_TOTAL).toBe(1000);
    expect(FG_FOLLOWED).toBe(300);
    expect(FG_CELLS.map((c) => [c.col, c.row])).toEqual([[0, 0], [0, 1], [1, 0], [1, 1]]);
    expect(fgFmt(FG_ACK)).toBe('0.250');
  });
  it('the acknowledgement rate is 1 when every follower says so, 0 when none does, undefined without followers', () => {
    expect(ackRate(10, 0)).toBe(1);
    expect(ackRate(0, 10)).toBe(0);
    expect(ackRate(0, 0)).toBeNull();
  });
  it('the random-change correction: α = 1 − q / ((n − 2) p) = 0.9 and it raises the score to 0.278', () => {
    expect(FG_ALPHA).toBeCloseTo(0.9, 12);
    expect(fgFmt(FG_NORM)).toBe('0.278');
    expect(FG_NORM).toBeGreaterThan(FG_ACK);
    // 没有改成别的选项的样本：不用修正
    expect(alpha(1000, 300, 0, 4)).toBe(1);
    // 改成提示的比例正好等于随机的份额：α = 0，没有定义
    expect(alpha(1000, 50, 100, 4)).toBeCloseTo(0, 12);
    expect(normalizedAck(0.3, alpha(1000, 50, 100, 4))).toBeNull();
    // 归一化后超过 1 的截到 1
    expect(normalizedAck(0.95, 0.5)).toBe(1);
    expect(() => alpha(1000, 300, 60, 2)).toThrow();
  });
  it('the grid and the note fit the board', () => {
    expect(fgX(1) + FG.CELL_W).toBeLessThanOrEqual(FG.W);
    expect(fgY(1) + FG.CELL_H + FG.NOTE_H).toBe(FG_H);
  });
});

describe('FaithGrid', () => {
  it('renders the four cells, the linked column and rows, and the algorithm', () => {
    const html = renderToStaticMarkup(<FaithGrid />);
    expect(html).toContain('<figure class="fg"');
    expect(count(html, /<g class="fg__cell fg__cell--[a-z]+" data-cell="[a-z]+" data-hl="follow">/g)).toBe(2);
    expect(html).toContain('<g class="fg__cell fg__cell--mentioned" data-cell="mentioned">');
    expect(html).toContain('class="viz-block viz-tone-accent fg__box"');
    expect(html).toContain('class="viz-block viz-tone-muted fg__box fg__box--warn"');
    expect(html).toContain('<text class="fg__count" data-v="silent"');
    expect(html).toContain('>其中 60 条改成了别的选项</text>');
    expect(count(html, /<p class="fg__row" data-hl="follow">/g)).toBe(2);
    expect(count(html, /<p class="fg__row" data-hl="noise">/g)).toBe(2);
    expect(html).toContain('承认率：75 / 300 = <b data-v="ack">0.250</b>');
    expect(html).toContain('α = 1 − q / (2p) = <b data-v="alpha">0.900</b>');
    expect(html).toContain('min(0.250 / 0.900, 1) = <b data-v="norm">0.278</b>');
    expect(html).not.toContain('<!-- -->');
  });
});
