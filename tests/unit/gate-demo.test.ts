import { describe, expect, it } from 'vitest';
import { visible } from '../../src/lib/attention';
import { GATE_LOGITS, gateDemo, GATES, GH, SINK_BIAS } from '../../src/lib/gate-demo';

describe('gateDemo', () => {
  it('adds the sink bias to the first column only when there is no gate', () => {
    const base = gateDemo(false);
    const gated = gateDemo(true);
    // 第 2 行只有两个 key：权重之比就是 e^(logit 之差)
    const r = (row: (number | null)[]) => (row[0] as number) / (row[1] as number);
    expect(r(base.rows[1])).toBeCloseTo(Math.exp(GATE_LOGITS[1][0] + SINK_BIAS - GATE_LOGITS[1][1]), 12);
    expect(r(gated.rows[1])).toBeCloseTo(Math.exp(GATE_LOGITS[1][0] - GATE_LOGITS[1][1]), 12);
    for (const p of [base, gated]) for (const row of p.rows) expect(visible(row).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });
  it('gives the sink shares quoted in the figure: 57% without a gate, 17% with one', () => {
    expect(Math.round(gateDemo(false).sink * 100)).toBe(57);
    expect(Math.round(gateDemo(true).sink * 100)).toBe(17);
  });
  it('only the gated panel has gate values, all strictly between 0 and 1', () => {
    expect(gateDemo(false).gates).toBeNull();
    expect(gateDemo(true).gates).toEqual(GATES);
    expect(GATES).toHaveLength(GATE_LOGITS.length);
    for (const g of GATES) {
      expect(g).toBeGreaterThan(0);
      expect(g).toBeLessThan(1);
    }
  });
  it('fits the heatmap and the gate bars inside the board', () => {
    const size = GATE_LOGITS.length * (GH.CELL + GH.GAP) - GH.GAP;
    expect(GH.LEFT + size).toBeLessThan(GH.BAR_X);
    expect(GH.BAR_X + GH.BAR_W).toBeLessThanOrEqual(GH.W);
    expect(GH.TOP + size).toBeLessThanOrEqual(GH.H);
  });
});
