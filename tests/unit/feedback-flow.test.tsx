import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import FeedbackFlow from '../../src/components/viz/FeedbackFlow';
import { FF, FF_H, FLOWS, rowY, SIDE } from '../../src/lib/feedback-flow';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('FLOWS', () => {
  it('the three flows share rows 2, 4 and 5; only the labeler row and the CAI start row differ', () => {
    const roles = ['start', 'sample', 'label', 'rm', 'rl'];
    for (const f of Object.values(FLOWS)) expect(f.rows.map((r) => r.role)).toEqual(roles);
    for (const i of [1, 3, 4]) {
      expect(new Set(Object.values(FLOWS).map((f) => f.rows[i].text)).size).toBe(1);
      for (const f of Object.values(FLOWS)) expect(f.rows[i].tone).toBe('muted');
    }
    expect(Object.values(FLOWS).map((f) => f.rows[2].text)).toEqual(['人来判断哪个更好', 'LLM 判断哪个更好', 'LLM 按原则判断']);
    for (const f of Object.values(FLOWS)) expect(f.rows[2]).toMatchObject({ tone: 'accent', hl: 'label' });
    expect(FLOWS.rlhf.rows[0].text).toBe(FLOWS.rlaif.rows[0].text);
    expect(FLOWS.cai.rows[0]).toMatchObject({ tone: 'latent', hl: 'sl' });
  });
  it('the rows stack inside the board, and the principles box sits to the right of the rows it points at', () => {
    for (let i = 1; i < 5; i++) expect(rowY(i)).toBe(rowY(i - 1) + FF.ROW_H + FF.GAP);
    expect(rowY(4) + FF.ROW_H).toBeLessThan(FF_H);
    expect(FF.SIDE_X).toBeGreaterThan(FF.BOX_X + FF.BOX_W + 10);
    expect(FF.SIDE_X + FF.SIDE_W).toBeLessThanOrEqual(FF.W);
    expect(SIDE.y + SIDE.h).toBe(rowY(2) + FF.ROW_H);
  });
});

describe('FeedbackFlow', () => {
  it('RLHF: five boxes, humans label the pair, no principles box', () => {
    const out = renderToStaticMarkup(<FeedbackFlow kind="rlhf" />);
    expect(out).toContain('<div class="fbf" data-fbf="rlhf">');
    expect(count(out, /class="viz-block viz-tone-/g)).toBe(5);
    expect(count(out, /<g class="viz-arrow /g)).toBe(4);
    expect(out).toContain('class="viz-block viz-tone-accent fbf__box fbf__box--label" data-hl="label"');
    expect(out).not.toContain('fbf__side');
    expect(out).not.toContain('data-hl="sl"');
    expect(out).toContain('<span>偏好标签：<b data-v="labeler">人</b></span><span>人工：<b data-v="human">每一对都要标</b></span>');
  });
  it('RLAIF: the same flow, but an LLM labels the pair', () => {
    const out = renderToStaticMarkup(<FeedbackFlow kind="rlaif" />);
    expect(out).toContain('>LLM 判断哪个更好</text>');
    expect(out).toContain('<b data-v="labeler">LLM</b>');
    expect(out).not.toContain('fbf__side');
  });
  it('CAI: starts from the critique-and-revise SFT model, and a principles box feeds rows 1 and 3', () => {
    const out = renderToStaticMarkup(<FeedbackFlow kind="cai" />);
    expect(out).toContain('class="viz-block viz-tone-muted fbf__box fbf__box--start" data-hl="sl"');
    expect(out).toContain('<g class="fbf__row fbf__row--latent" data-role="start">');
    expect(out).toContain('<g class="fbf__side">');
    expect(count(out, /<tspan /g)).toBe(4);
    expect(count(out, /<g class="viz-arrow viz-tone-accent"/g)).toBe(2);
    expect(out).toContain('<b data-v="human">有害性只写原则</b>');
  });
});
