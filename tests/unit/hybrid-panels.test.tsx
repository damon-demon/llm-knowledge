import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import HybridPanel from '../../src/components/viz/HybridPanel';
import { HYB, HYB_H, HYBRID, HYBRID_KINDS, hybY, leftCx, rightCx, SKIP_ROWS, THINK_ROWS } from '../../src/lib/hybrid-panels';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('hybrid-panels data', () => {
  it('the user, the model and an outside router decide; only the router costs an extra call and sits outside the model', () => {
    expect(HYBRID_KINDS.map((k) => HYBRID[k].who)).toEqual(['用户', '模型自己', '外面的路由器']);
    expect(HYBRID_KINDS.map((k) => HYBRID[k].cost)).toEqual(['没有', '没有', '多一次判断']);
    expect(HYBRID_KINDS.map((k) => HYBRID[k].external)).toEqual([false, false, true]);
    expect(HYBRID_KINDS.map((k) => HYBRID[k].skip)).toEqual(['空思考块', '</think>', '不思考模式']);
  });
  it('the thinking side is longer than the skipping side, and both fit in the board', () => {
    expect(THINK_ROWS).toBe(5);
    expect(SKIP_ROWS).toBe(2);
    expect(hybY(THINK_ROWS - 1) + HYB.NODE_H).toBeLessThan(HYB_H);
    expect(HYB.X0 + HYB.COL_W).toBeLessThan(HYB.RIGHT_X);
    expect(HYB.RIGHT_X + HYB.COL_W).toBe(HYB.W - HYB.X0);
    expect(leftCx).toBeLessThan(HYB.DEC_X + HYB.DEC_W / 2);
    expect(rightCx).toBeGreaterThan(HYB.DEC_X + HYB.DEC_W / 2);
    expect(HYB.DEC_Y + HYB.DEC_H).toBeLessThan(HYB.LABEL_Y - 4);
    expect(HYB.LABEL_Y + 5).toBeLessThan(HYB.TOP);
  });
});

describe('HybridPanel', () => {
  it('switch: the user flag decides, and skipping writes an empty thinking block', () => {
    const out = renderToStaticMarkup(<HybridPanel kind="switch" />);
    expect(out).toContain('<div class="hyb" data-hyb="switch">');
    expect(out).toContain('>题目 + 用户的标记</text>');
    expect(out).not.toContain('hyb__dec--ext');
    expect(out).toMatch(/<g class="viz-block viz-tone-accent hyb__dec" data-hl="who"><rect class="viz-block__rect" [^>]*><\/rect><text [^>]*>按用户的标记<\/text>/);
    expect(out).toContain('<g class="viz-block viz-tone-accent hyb__skip" data-hl="skip">');
    expect(out).toContain('>空思考块</text>');
    expect(count(out, /class="viz-block viz-tone-muted hyb__step"/g)).toBe(3);
    expect(count(out, /class="viz-block viz-tone-muted hyb__ans"/g)).toBe(2);
    expect(out).toContain('>少写 3 格</text>');
    expect(out).toContain('<p class="hyb__row" data-hl="who">谁决定：<b data-v="who">用户</b></p>');
    expect(out).toContain('<p class="hyb__row" data-hl="cost">额外开销：<b data-v="cost">没有</b></p>');
    expect(out).not.toContain('stroke-dasharray');
    expect(out).not.toContain('<!-- -->');
  });
  it('self: the first token decides, and skipping means writing </think> first', () => {
    const out = renderToStaticMarkup(<HybridPanel kind="self" />);
    expect(out).toContain('>第一个 token</text>');
    expect(out).not.toContain('hyb__dec--ext');
    expect(out).toContain('>&lt;/think&gt;</text>');
    expect(out).toContain('>开始推理</text>');
    expect(out).toContain('<b data-v="who">模型自己</b>');
    expect(out).not.toContain('stroke-dasharray');
    expect(out).not.toContain('<!-- -->');
  });
  it('route: a dashed router outside the model picks the mode and costs one more decision', () => {
    const out = renderToStaticMarkup(<HybridPanel kind="route" />);
    expect(out).toMatch(/<g class="viz-block viz-tone-accent hyb__dec hyb__dec--ext" data-hl="who"><rect class="viz-block__rect" [^>]*stroke-dasharray="4 3"/);
    expect(out).toContain('>路由器选模式</text>');
    expect(out).toContain('>不思考模式</text>');
    expect(out).toContain('<b data-v="who">外面的路由器</b>');
    expect(out).toContain('<b data-v="cost">多一次判断</b>');
    expect(count(out, /stroke-dasharray/g)).toBe(1);
    expect(out).not.toContain('<!-- -->');
  });
});
