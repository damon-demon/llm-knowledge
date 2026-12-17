import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import BatchTimelinePanel from '../../src/components/viz/BatchTimelinePanel';
import {
  CB,
  CB_BUDGET,
  CB_POLICIES,
  CB_REQUESTS,
  CB_TICKS,
  cbRun,
  cbX,
  cbY,
  fmtMs,
  maxGap,
  maxGapAt,
  prefillSpans,
  simulate,
  ttft,
} from '../../src/lib/continuous-batching';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const col = (policy: (typeof CB_POLICIES)[number], f: (r: ReturnType<typeof cbRun>['reqs'][number]) => number) => cbRun(policy).reqs.map(f);

describe('continuous-batching simulator', () => {
  it('static: A, B, C prefill together in one 144-token step and leave together at 28 ms; D waits for the whole batch', () => {
    const { reqs, steps } = cbRun('static');
    expect(steps).toHaveLength(14);
    expect(steps[0]).toMatchObject({ start: 0, end: 11, tokens: 144 });
    expect(reqs.map((r) => r.release)).toEqual([28, 28, 28, 54.25]);
    expect(reqs[3].admit).toBe(28);
    expect(col('static', ttft)).toEqual([11, 11, 11, 38]);
    expect(col('static', maxGap)).toEqual([2.1875, 2.1875, 2.1875, 2.0625]);
    // B 在 15.375 毫秒、A 在 23.875 毫秒就出完了，位置一直占到 28 毫秒
    expect(reqs.map((r) => r.out[r.out.length - 1])).toEqual([23.875, 15.375, 28, 54.25]);
    // 一批开跑以后就不再收人：给 4 个位置，8 毫秒到达的 D 也要等到 28 毫秒
    expect(simulate(CB_REQUESTS, 'static', { slots: 4 }).reqs[3].admit).toBe(28);
  });
  it('iteration-level: D joins the step after B leaves, and its whole prompt shares a 258-token step with the decodes of A and C', () => {
    const { reqs, steps } = cbRun('iteration');
    expect(steps).toHaveLength(9);
    expect(reqs[3].admit).toBe(15.375);
    expect(steps[3]).toMatchObject({ start: 15.375, end: 33.5, tokens: 258 });
    expect(steps[3].work).toEqual([
      { name: 'A', kind: 'decode', tokens: 1 },
      { name: 'C', kind: 'decode', tokens: 1 },
      { name: 'D', kind: 'prefill', tokens: 256 },
    ]);
    expect(col('iteration', ttft)).toEqual([11, 11, 11, 25.5]);
    expect(col('iteration', maxGap)).toEqual([18.125, 2.1875, 18.125, 2.1875]);
    expect(steps[steps.length - 1].end).toBe(44.25);
  });
  it('chunked prefill: decodes first, then prefill chunks fill the 96-token budget; D is prefilled in chunks of 94, 94 and 68', () => {
    const { reqs, steps } = cbRun('chunked');
    expect(steps).toHaveLength(10);
    expect(Math.max(...steps.map((s) => s.tokens))).toBe(CB_BUDGET);
    expect(prefillSpans('chunked', 'D')).toEqual([
      [15.3125, 23.3125, 94],
      [23.3125, 31.3125, 94],
      [31.3125, 37.6875, 68],
    ]);
    // 第一步预算全给了 A、B，C 的 prompt 要等第二步
    expect(prefillSpans('chunked', 'C')).toEqual([[8, 13.125, 48]]);
    expect(col('chunked', ttft)).toEqual([8, 8, 13.125, 29.6875]);
    expect(col('chunked', maxGap)).toEqual([8, 5.125, 8, 2.1875]);
    expect(steps[steps.length - 1].end).toBe(46.25);
    expect(reqs.map((r) => r.out.length)).toEqual(CB_REQUESTS.map((r) => r.output));
  });
  it('every step: time is 2 + tokens / 16 ms, each running request decodes at most one token, prefill tokens add up to the prompt', () => {
    for (const p of CB_POLICIES) {
      const { reqs, steps } = cbRun(p);
      for (const s of steps) {
        expect(s.end - s.start).toBe(2 + s.tokens / 16);
        expect(s.work.reduce((a, w) => a + w.tokens, 0)).toBe(s.tokens);
        expect(new Set(s.work.map((w) => w.name)).size).toBe(s.work.length);
      }
      for (const r of reqs) expect(prefillSpans(p, r.name).reduce((a, x) => a + x[2], 0)).toBe(r.prompt);
      // 换一组时间常数，每一步的时间跟着变
      expect(simulate(CB_REQUESTS, p, { c0: 1, c1: 0.125 }).steps.every((s) => s.end - s.start === 1 + s.tokens / 8)).toBe(true);
    }
    // 空闲的 GPU 等到请求到达才开始下一步；一步中间到达的请求从下一步开始才加入
    const rs = [{ name: 'X', arrival: 0, prompt: 16, output: 2 }, { name: 'Y', arrival: 20, prompt: 16, output: 2 }, { name: 'Z', arrival: 21, prompt: 16, output: 2 }];
    for (const p of CB_POLICIES) {
      const { reqs, steps } = simulate(rs, p);
      expect(reqs[1].admit).toBe(20);
      expect(steps.some((s) => s.start === 20)).toBe(true);
      expect(reqs[2].admit).toBe(p === 'static' ? reqs[1].release : 23);
    }
  });
  it('the chunk budget trades the first token against the gaps: a larger budget never raises D’s TTFT and never shrinks A’s longest gap', () => {
    const budgets = [32, 48, 64, 96, 128, 160, 192, 256, 288];
    const runs = budgets.map((budget) => simulate(CB_REQUESTS, 'chunked', { budget }).reqs);
    const dTtft = runs.map((r) => ttft(r[3]));
    const aGap = runs.map((r) => maxGap(r[0]));
    expect(dTtft).toEqual([48, 37.875, 35.875, 29.6875, 29.6875, 27.625, 27.625, 27.625, 25.5]);
    expect(aGap).toEqual([4, 5, 6, 8, 10, 12, 14, 18, 18.125]);
    for (let i = 1; i < budgets.length; i++) {
      expect(dTtft[i]).toBeLessThanOrEqual(dTtft[i - 1]);
      expect(aGap[i]).toBeGreaterThan(aGap[i - 1]);
    }
    // 预算放得下 D 的整段 prompt 加上 decode（256 + 2），chunked 就和迭代级调度一样
    expect(simulate(CB_REQUESTS, 'chunked', { budget: 258 })).toEqual(cbRun('iteration'));
  });
  it('readouts: one decimal; the longest gap is found at the step that holds someone else’s prefill', () => {
    expect([54.25, 13.125, 29.6875, 2.1875, 18.125].map(fmtMs)).toEqual(['54.3', '13.1', '29.7', '2.2', '18.1']);
    expect(maxGapAt(cbRun('static').reqs[0])).toBe(0);
    expect(maxGapAt(cbRun('iteration').reqs[0])).toBe(2);
    expect(maxGapAt(cbRun('chunked').reqs[0])).toBe(2);
    expect(maxGapAt(cbRun('chunked').reqs[1])).toBe(0);
  });
  it('the geometry fits: 4 rows and their gap lines above the axis, the axis labels inside the board', () => {
    expect(cbX(CB.TMAX)).toBe(CB.X1);
    expect(cbX(cbRun('static').steps.at(-1)!.end)).toBeLessThanOrEqual(CB.X1);
    expect(cbY(3) + CB.BAR + 4).toBeLessThan(CB.AXIS_Y - 4);
    expect(CB.AXIS_Y + 12).toBeLessThanOrEqual(CB.H - 3);
    expect(cbX(CB_TICKS[CB_TICKS.length - 1]) + 6).toBeLessThan(CB.W - 2 - 17);
  });
});

describe('BatchTimelinePanel', () => {
  it('static: one prefill block per request, the idle tails of A and B, D’s wait, readouts', () => {
    const out = renderToStaticMarkup(<BatchTimelinePanel kind="static" />);
    expect(out).toContain('<div class="cbt" data-cbt="static">');
    expect(count(out, /<rect data-req=/g)).toBe(4);
    expect(count(out, /class="cbt__held"/g)).toBe(2);
    expect(count(out, /class="cbt__wait" data-hl="join"/g)).toBe(1);
    expect(count(out, /<circle data-req=/g)).toBe(24);
    expect(count(out, /class="cbt__gap" data-hl="gap"/g)).toBe(4);
    expect(count(out, /class="cbt__hit"/g)).toBe(5);
    expect(count(out, /<line x1="[\d.]+" x2="[\d.]+" y1="5" y2="106"><\/line>/g)).toBe(14);
    expect(out).toContain('<g class="cbt__pre" data-hl="chunk">');
    expect(out).toContain('<b data-v="ttft-D">38.0</b>');
    expect(out).toContain('<b data-v="gap-D">2.1</b>');
    expect(out).toContain('<p class="cbt__row">全部做完 <b data-v="end">54.3</b> 毫秒，共 14 步</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('iteration-level: D waits only until B leaves; A and C have the 18.1 ms gap', () => {
    const out = renderToStaticMarkup(<BatchTimelinePanel kind="iteration" />);
    expect(count(out, /<rect data-req=/g)).toBe(4);
    expect(count(out, /class="cbt__held"/g)).toBe(0);
    expect(out).toContain(`<line class="cbt__dash" x1="${cbX(8)}" x2="${cbX(15.375)}"`);
    expect(out).toContain('<b data-v="ttft-D">25.5</b>');
    expect(out).toContain('<b data-v="gap-A">18.1</b>');
    expect(out).toContain('<b data-v="gap-C">18.1</b>');
    // 最长的间隔画在 D 整段 prefill 的那一步下面
    expect(out).toContain(`<g class="cbt__gap" data-hl="gap" data-req="A"><line class="cbt__hit" x1="${cbX(15.375)}" x2="${cbX(33.5)}"`);
    expect(out).toContain('<span class="cbt__cell" data-hl="gap"><b data-v="gap-B">2.2</b></span>');
    expect(out).toContain('<span class="cbt__cell" data-hl="join"><b data-v="ttft-A">11.0</b></span>');
    expect(out).toContain('全部做完 <b data-v="end">44.3</b> 毫秒，共 9 步');
    expect(out).not.toContain('<!-- -->');
  });
  it('chunked prefill: D’s prompt in three blocks, shorter gaps for A and C, a later first token for C', () => {
    const out = renderToStaticMarkup(<BatchTimelinePanel kind="chunked" />);
    expect(count(out, /<rect data-req=/g)).toBe(6);
    expect(count(out, /<rect data-req="D" data-n="(94|68)"/g)).toBe(3);
    expect(out).toContain('<b data-v="ttft-C">13.1</b>');
    expect(out).toContain('<b data-v="ttft-D">29.7</b>');
    expect(out).toContain('<b data-v="gap-A">8.0</b>');
    expect(out).toContain('<b data-v="gap-B">5.1</b>');
    expect(out).toContain('全部做完 <b data-v="end">46.3</b> 毫秒，共 10 步');
    expect(out).not.toContain('<!-- -->');
  });
});
