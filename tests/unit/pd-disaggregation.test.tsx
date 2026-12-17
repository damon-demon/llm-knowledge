import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import PdTimelinePanel from '../../src/components/viz/PdTimelinePanel';
import { fmtMs, maxGap, maxGapAt, ttft } from '../../src/lib/continuous-batching';
import { PD, PD_KINDS, PD_REQUESTS, PD_TICKS, PD_TX, pdRun, pdSimulate, pdX, pdY } from '../../src/lib/pd-disaggregation';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const col = (kind: (typeof PD_KINDS)[number], f: (r: ReturnType<typeof pdRun>['rows'][number]) => number) => pdRun(kind).rows.map(f);

describe('pd-disaggregation timelines', () => {
  it('co-located: A, C share the first GPU and B, D the second; C and D are prefilled in chunks of 63, 63, 63 and 3 next to the decodes of A and B', () => {
    const { rows, end, busy } = pdRun('colocated');
    expect(rows.map((r) => r.gpu)).toEqual([0, 1, 0, 1]);
    expect(rows[0].prefill).toEqual([[0, 4, 32]]);
    expect(rows[2].prefill).toEqual([
      [6.0625, 12.0625, 63],
      [12.0625, 18.0625, 63],
      [18.0625, 24.0625, 63],
      [24.0625, 26.3125, 3],
    ]);
    expect(rows[3].prefill.map((s) => s[0])).toEqual([10.1875, 16.1875, 22.1875, 28.1875]);
    expect(col('colocated', ttft)).toEqual([4, 4, 20.3125, 20.4375]);
    expect(col('colocated', maxGap)).toEqual([6, 6, 2.125, 2.125]);
    // A 最长的一段间隔是 C 的第一块 prefill 那一步（第 2、3 个 token 之间）
    expect(maxGapAt(rows[0])).toBe(1);
    expect(rows.every((r) => r.tx === null)).toBe(true);
    expect(end).toBe(38.875);
    expect(busy).toEqual([38.875, 38.875]);
  });
  it('disaggregated: the prefill GPU runs whole prompts, D waits 10 ms behind C, the KV goes over in prompt / 32 ms, and the decode GPU only decodes', () => {
    const { rows, end, busy } = pdRun('disagg');
    expect(rows.map((r) => r.prefill)).toEqual([[[0, 6, 32]], [[0, 6, 32]], [[6, 20, 192]], [[20, 34, 192]]]);
    expect(rows.map((r) => r.admit)).toEqual([0, 0, 6, 20]);
    expect(rows.map((r) => r.tx)).toEqual([
      [6, 7],
      [6, 7],
      [20, 26],
      [34, 40],
    ]);
    expect(col('disagg', ttft)).toEqual([6, 6, 14, 24]);
    expect(col('disagg', maxGap)).toEqual([3.125, 3.125, 8.3125, 8.0625]);
    // 最长的一段都是第一个间隔：KV 传输加 decode 卡的一步；之后的间隔只有 decode，2.0625 到 2.1875 毫秒
    expect(rows.map(maxGapAt)).toEqual([0, 0, 0, 0]);
    expect(rows[0].out[1] - rows[0].out[0]).toBe(32 * PD_TX + 2 + 2 / 16);
    for (const r of rows) for (let k = 2; k < r.out.length; k++) expect(r.out[k] - r.out[k - 1]).toBeLessThanOrEqual(2 + 3 / 16);
    expect(rows.map((r) => r.gpu)).toEqual([null, null, null, null]);
    expect(end).toBe(46.1875);
    expect(busy).toEqual([34, 31.75]);
  });
  it('every row has all its tokens and its whole prompt prefilled', () => {
    for (const kind of PD_KINDS) {
      for (const [i, r] of pdRun(kind).rows.entries()) {
        expect(r.out).toHaveLength(PD_REQUESTS[i].output);
        expect(r.prefill.reduce((a, s) => a + s[2], 0)).toBe(PD_REQUESTS[i].prompt);
        expect(r.out[0]).toBe(r.prefill[r.prefill.length - 1][1]);
        expect(r.release).toBe(r.out[r.out.length - 1]);
      }
    }
  });
  it('the options: no transfer time leaves one decode step as the first gap, a larger budget lengthens the co-located gaps, one prefill slot serialises A and B', () => {
    const free = pdSimulate(PD_REQUESTS, 'disagg', { tx: 0 }).rows;
    expect(free[0].tx).toEqual([6, 6]);
    expect(free[0].out[1] - free[0].out[0]).toBe(2 + 2 / 16);
    const big = pdSimulate(PD_REQUESTS, 'colocated', { budget: 128 }).rows;
    expect(big[2].prefill.map((s) => s[2])).toEqual([127, 65]);
    expect(maxGap(big[0])).toBe(10);
    const one = pdSimulate(PD_REQUESTS, 'disagg', { slots: 1 }).rows;
    expect(one.map(ttft)).toEqual([4, 8, 16, 26]);
  });
  it('the decode GPU queues requests by the time their KV arrives, not by their original order', () => {
    const rows = pdSimulate(
      [
        { name: 'C', arrival: 0, prompt: 192, output: 4 },
        { name: 'A', arrival: 1, prompt: 32, output: 3 },
      ],
      'disagg',
    ).rows;
    expect(rows.map((r) => r.tx)).toEqual([
      [14, 20],
      [18, 19],
    ]);
    // A 的 KV 19 毫秒到，C 的 20 毫秒到：A 先在 decode 卡上跑一步
    expect(rows[1].out[1]).toBe(19 + 2 + 1 / 16);
  });
  it('readouts: one decimal; the geometry fits: every token inside the axis, the labels inside the board', () => {
    expect([20.3125, 8.0625, 31.75, 46.1875].map(fmtMs)).toEqual(['20.3', '8.1', '31.8', '46.2']);
    expect(pdX(PD.TMAX)).toBe(PD.X1);
    for (const kind of PD_KINDS) expect(pdRun(kind).end).toBeLessThan(PD.TMAX);
    expect(pdY(3) + PD.BAR + 4).toBeLessThan(PD.AXIS_Y - 4);
    expect(PD.AXIS_Y + 12).toBeLessThanOrEqual(PD.H - 3);
    expect(pdX(PD_TICKS[PD_TICKS.length - 1]) + 6).toBeLessThan(PD.W - 2 - 17);
  });
});

describe('PdTimelinePanel', () => {
  it('co-located: prefill chunks, GPU tags, the short waits of C and D for a step boundary, no transfer, readouts', () => {
    const out = renderToStaticMarkup(<PdTimelinePanel kind="colocated" />);
    expect(out).toContain('<div class="pdt" data-pdt="colocated">');
    expect(count(out, /<rect data-req=/g)).toBe(10);
    expect(count(out, /class="pdt__tx"/g)).toBe(0);
    expect(count(out, />卡1</g)).toBe(2);
    expect(count(out, />卡2</g)).toBe(2);
    expect(count(out, /class="pdt__wait" data-hl="queue"/g)).toBe(2);
    expect(count(out, /<circle data-req=/g)).toBe(32);
    expect(count(out, /class="pdt__gap" data-hl="gap"/g)).toBe(4);
    expect(count(out, /class="pdt__hit"/g)).toBe(6);
    // A 最长的一段间隔画在第 2、3 个 token 之间（C 的第一块 prefill 那一步），不是第一个间隔
    expect(out).toContain(`<line class="pdt__gapline" x1="${pdX(6.0625)}" x2="${pdX(12.0625)}" y1="${pdY(0) + PD.BAR + 4}"`);
    expect(out).toContain('<b data-v="ttft-C">20.3</b>');
    expect(out).toContain('<b data-v="gap-A">6.0</b>');
    expect(out).toContain('<b data-v="end">38.9</b>');
    expect(out).toContain('<b data-v="busy0">38.9</b>');
    expect(out).toContain('<b data-v="busy1">38.9</b>');
    expect(out).toContain('两张卡各跑了 ');
    expect(out).not.toContain('<!-- -->');
  });
  it('disaggregated: one prefill block and one transfer bar per request, D’s wait, no GPU tags, readouts', () => {
    const out = renderToStaticMarkup(<PdTimelinePanel kind="disagg" />);
    expect(out).toContain('<div class="pdt" data-pdt="disagg">');
    expect(count(out, /<rect data-req=/g)).toBe(4);
    expect(count(out, /<rect class="pdt__tx" data-hl="transfer" data-req="[A-D]"/g)).toBe(4);
    expect(count(out, />卡[12]</g)).toBe(0);
    expect(count(out, /class="pdt__wait" data-hl="queue"/g)).toBe(1);
    expect(count(out, /<circle data-req=/g)).toBe(32);
    expect(out).toContain('<b data-v="ttft-D">24.0</b>');
    expect(out).toContain('<b data-v="gap-C">8.3</b>');
    expect(out).toContain('<b data-v="gap-A">3.1</b>');
    expect(out).toContain('<b data-v="end">46.2</b>');
    expect(out).toContain('prefill 卡跑了 <b data-v="busy0">34.0</b>，decode 卡跑了 <b data-v="busy1">31.8</b> 毫秒');
    expect(count(out, /class="pdt__cell" data-hl="queue"/g)).toBe(4);
    expect(count(out, /class="pdt__cell" data-hl="gap"/g)).toBe(4);
    expect(out).not.toContain('<!-- -->');
  });
});
