import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { LB_STEPS, LoadBalanceFigure } from '../../src/components/viz/LoadBalanceStepper';
import { auxLoss, biasHistory, gateOf, globalAux, LB, LB_E, LB_GATE_TOKEN, LB_PROBS, LB_STEP_COUNT, LB_T, lbBarY, loads, microAux, movedAt, routeTop1, snapshotAt, updateBias } from '../../src/lib/load-balance';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const ZERO = [0, 0, 0, 0];

describe('load-balance data', () => {
  it('without a bias the toy router collapses onto expert 0', () => {
    for (const s of LB_PROBS) expect(s.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    const idx = routeTop1(LB_PROBS, ZERO);
    expect(idx).toEqual([0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 3, 0, 2, 2, 0]);
    expect(loads(idx)).toEqual([10, 3, 2, 1]);
  });
  it('the auxiliary loss is N · Σ f · P: 1 when balanced, N when collapsed', () => {
    expect(auxLoss(LB_PROBS, routeTop1(LB_PROBS, ZERO))).toBeCloseTo(1.312854, 6);
    // f 均匀时等于 Σ P = 1，和 P 是多少无关
    const even = Array.from({ length: LB_T }, (_, t) => t % LB_E);
    expect(auxLoss(LB_PROBS, even)).toBeCloseTo(1, 12);
    // 全部塌缩到一个 expert、概率也全给它：等于 expert 数
    const onehot = Array.from({ length: LB_T }, () => [1, 0, 0, 0]);
    expect(auxLoss(onehot, Array.from({ length: LB_T }, () => 0))).toBeCloseTo(LB_E, 12);
  });
  it('the aux-loss-free update lowers overloaded experts, raises underloaded ones and leaves exact ones alone', () => {
    const b = updateBias(ZERO, routeTop1(LB_PROBS, ZERO));
    expect(b[0]).toBeCloseTo(-0.03, 12);
    for (const e of [1, 2, 3]) expect(b[e]).toBeCloseTo(0.03, 12);
    // 负载 6 / 4 / 4 / 2：只看符号，过载 2 个和欠载 2 个都只动 γ；e1、e2 正好是平均负载 4，不动
    const b2 = updateBias([0.1, 0.2, 0.3, 0.4], [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3], 0.01);
    expect(b2.map((v) => Math.round(v * 1000) / 1000)).toEqual([0.09, 0.2, 0.3, 0.41]);
  });
  it('three updates balance the toy batch exactly', () => {
    const h = biasHistory();
    expect(h.map((s) => s.load)).toEqual([
      [10, 3, 2, 1],
      [7, 4, 4, 1],
      [5, 4, 4, 3],
      [4, 4, 4, 4],
    ]);
    const last = h[3].bias;
    [-0.09, 0.03, 0.03, 0.09].forEach((v, e) => expect(last[e]).toBeCloseTo(v, 12));
    expect(h[3].idx).toEqual([0, 1, 0, 1, 0, 1, 1, 0, 3, 3, 2, 3, 3, 2, 2, 2]);
  });
  it('the stepper shows the routing before, after one update and once balanced, and outlines the tokens that moved', () => {
    const h = biasHistory();
    expect([0, 1, 2, 3, 4, 5].map((s) => snapshotAt(s))).toEqual([h[0], h[0], h[1], h[3], h[3], h[3]]);
    expect(movedAt(2)).toEqual([3, 8, 15]);
    expect(movedAt(3)).toEqual([8, 9, 10, 12]);
    expect([0, 1, 4, 5].map(movedAt)).toEqual([[], [], [], []]);
  });
  it('the bias decides which expert, the gate stays the original score', () => {
    const before = gateOf(LB_GATE_TOKEN, ZERO);
    expect(before.expert).toBe(0);
    const after = gateOf(LB_GATE_TOKEN, biasHistory()[3].bias);
    expect(after.expert).toBe(3);
    expect(after.gate).toBeCloseTo(LB_PROBS[LB_GATE_TOKEN][3], 12);
    expect(after.gate).toBeCloseTo(0.332, 3);
  });
  it('per-sequence statistics penalize a batch that is balanced only as a whole', () => {
    const last = biasHistory()[3].idx;
    expect(microAux(last)).toBeCloseTo(1.3412043, 6);
    expect(globalAux(last)).toBeCloseTo(1, 12);
    // 一样长的序列：按整个 batch 统计就是整个 batch 的辅助损失
    const first = biasHistory()[0].idx;
    expect(globalAux(first)).toBeCloseTo(auxLoss(LB_PROBS, first), 12);
    expect(microAux(first)).toBeCloseTo(1.4762154, 6);
  });
});

describe('LoadBalanceFigure', () => {
  it('step 1: 16 chips, four load bars 10 / 3 / 2 / 1 and the mean line at 4', () => {
    const html = renderToStaticMarkup(<LoadBalanceFigure step={0} />);
    expect(count(html, /class="lbx__chip[" ]/g)).toBe(LB_T);
    const heights = [...html.matchAll(/<rect class="lbx__bar" x="[^"]+" y="[^"]+" width="[^"]+" height="([^"]+)"/g)].map((m) => Number(m[1]));
    expect(heights).toEqual([10, 3, 2, 1].map((n) => n * LB.UNIT));
    expect(html).toContain(`y1="${lbBarY(4)}"`);
    expect(html).toContain('<b data-v="load">10 / 3 / 2 / 1</b>');
    expect(html).toContain('<b data-v="max">2.50</b>');
    expect(count(html, /class="lbx__row"/g)).toBe(1);
    expect(html).not.toContain('data-hl="bias"');
    expect(html).not.toContain('<!-- -->');
  });
  it('steps 2–4: the aux readout, the bias labels and the outlined tokens', () => {
    const s2 = renderToStaticMarkup(<LoadBalanceFigure step={1} />);
    expect(s2).toMatch(/<p class="lbx__row" data-hl="aux">[^<]*<b data-v="aux">1\.313<\/b>/);
    const s3 = renderToStaticMarkup(<LoadBalanceFigure step={2} />);
    expect(s3).toContain('<b data-v="aux">1.167</b>');
    expect(count(s3, /lbx__chip--moved/g)).toBe(3);
    expect([...s3.matchAll(/<text class="lbx__b"[^>]*>([^<]+)<\/text>/g)].map((m) => m[1])).toEqual(['−0.03', '+0.03', '+0.03', '+0.03']);
    expect(s3).toContain('<g class="lbx__bias" data-hl="bias">');
    const s4 = renderToStaticMarkup(<LoadBalanceFigure step={3} />);
    expect(s4).toContain('<b data-v="load">4 / 4 / 4 / 4</b>');
    expect(s4).toContain('<b data-v="aux">1.000</b>');
    expect(count(s4, /lbx__chip--moved/g)).toBe(4);
    expect([...s4.matchAll(/<text class="lbx__b"[^>]*>([^<]+)<\/text>/g)].map((m) => m[1])).toEqual(['−0.09', '+0.03', '+0.03', '+0.09']);
    for (const h of [s2, s3, s4]) expect(h).not.toContain('<!-- -->');
  });
  it('steps 5–6: the gate of token 9 and the two ways of counting', () => {
    const s5 = renderToStaticMarkup(<LoadBalanceFigure step={4} />);
    expect(count(s5, /data-hl="gate"/g)).toBe(2);
    expect(s5).toMatch(/<g class="lbx__chip lbx__chip--gate" data-hl="gate" data-t="9">/);
    expect(s5).toContain('<b data-v="pick">e3</b>');
    expect(s5).toContain('<b data-v="sb">0.422</b>');
    expect(s5).toContain('<b data-v="gate">0.332</b>');
    const s6 = renderToStaticMarkup(<LoadBalanceFigure step={5} />);
    expect(s6).toContain('<b data-v="seqA">1.607</b>');
    expect(s6).toContain('<b data-v="seqB">1.076</b>');
    expect(s6).toContain('<b data-v="micro">1.341</b>');
    expect(s6).toContain('<b data-v="global">1.000</b>');
    // 每个 expert 只接一条序列：A 的段在 e0、e1，B 的段在 e2、e3
    expect(count(s6, /class="lbx__seg lbx__seg--a"/g)).toBe(2);
    expect(count(s6, /class="lbx__seg lbx__seg--b"/g)).toBe(2);
    expect(count(s6, /class="lbx__bar"/g)).toBe(0);
    expect(s6).toContain('<g class="lbx__scope" data-hl="scope">');
    for (const h of [s5, s6]) expect(h).not.toContain('<!-- -->');
    expect(() => renderToStaticMarkup(<LoadBalanceFigure step={LB_STEP_COUNT} />)).toThrow();
  });
  it('six steps; the captions cite only papers from before June 2026', () => {
    expect(LB_STEPS).toHaveLength(LB_STEP_COUNT);
    const text = LB_STEPS.map((s) => `${s.title} ${s.caption ?? ''}`).join(' ');
    for (const id of ['1701.06538', '2101.03961', '2408.15664', '2412.19437', '2501.11873']) expect(text).toContain(id);
    expect(text).not.toMatch(/\b26(0[6-9]|1[0-2])\.\d{5}\b/);
    expect(renderToStaticMarkup(<LoadBalanceFigure step={0} />)).toMatch(/<p class="lbx__note">示意：/);
  });
});
