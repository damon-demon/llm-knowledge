import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { PrefillDecodePlot } from '../../src/components/viz/PrefillDecodeExplorer';
import { batchOf, decodeRowY, decodeStep, fmtB, fmtBytes, fmtT, fmtTime, HW, kvBytes, memoryBound, PD_B, PD_T, prefillOne, prefillRowY, PX, RIDGE, tokensOf, weightBytes } from '../../src/lib/prefill-decode';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const GiB = 2 ** 30;
const MiB = 2 ** 20;
const BS = Array.from({ length: PD_B.max - PD_B.min + 1 }, (_, i) => batchOf(PD_B.min + i));
const TS = Array.from({ length: PD_T.max - PD_T.min + 1 }, (_, i) => tokensOf(PD_T.min + i));
const ms = (s: number) => Number((s * 1e3).toFixed(4));

describe('prefill-decode data', () => {
  it('the weights are 16 GB, the KV is 128 KiB per token and 512 MiB at 4K for one request (the attention-variants example), the ridge is 150', () => {
    expect(weightBytes()).toBe(16e9);
    expect(kvBytes(1, 1)).toBe(128 * 1024);
    expect(kvBytes(1, 4096)).toBe(512 * MiB);
    expect(kvBytes(16, 32768)).toBe(64 * GiB);
    expect(RIDGE).toBe(150);
  });
  it('the linear layers do B FLOPs per byte, attention does 4 whatever the batch and the length', () => {
    for (const B of BS) for (const T of TS) {
      const d = decodeStep(B, T);
      expect(d.linearIntensity).toBe(B);
      expect(d.attnIntensity).toBe(4);
      expect(memoryBound(d.attn)).toBe(true);
    }
  });
  it('one decode step at batch 16 and 4K is the weight read plus the KV read: 4.00 + 2.15 ms', () => {
    const d = decodeStep(16, 4096);
    expect(ms(d.linear.mem)).toBe(4);
    expect(ms(d.linear.compute)).toBe(0.4267);
    expect(ms(d.attn.mem)).toBe(2.1475);
    expect(ms(d.attn.compute)).toBe(0.0573);
    expect(ms(d.step)).toBe(6.1475);
    expect(Math.round(d.throughput)).toBe(2603);
  });
  it('at small batch the step hardly grows, so throughput grows almost with B; past the ridge the linear layers become compute-bound', () => {
    expect(ms(decodeStep(1, 1024).step)).toBe(4.0336);
    expect(ms(decodeStep(8, 1024).step)).toBe(4.2684);
    expect(decodeStep(8, 1024).throughput / decodeStep(1, 1024).throughput).toBeGreaterThan(7.5);
    for (const B of BS) expect(memoryBound(decodeStep(B, 1024).linear), String(B)).toBe(B < RIDGE);
    expect(ms(decodeStep(256, 1024).step)).toBe(15.4166);
    expect(Math.round(decodeStep(256, 1024).throughput)).toBe(16605);
  });
  it('the KV read grows with B × T and does not amortise: doubling the batch doubles the attention time', () => {
    for (const T of TS) for (const B of BS.slice(0, -1)) expect(decodeStep(2 * B, T).attn.mem).toBe(2 * decodeStep(B, T).attn.mem);
    expect(ms(decodeStep(1, 131072).step)).toBe(8.295);
    expect(decodeStep(16, 32768).attn.mem).toBeGreaterThan(4 * decodeStep(16, 32768).linear.mem);
  });
  it('the weights plus the KV must fit in 80 GiB: batch 16 fits at 32K, 32 does not; 256 fits at 1K, not at 4K', () => {
    expect(HW.memory).toBe(80 * GiB);
    expect(decodeStep(16, 32768)).toMatchObject({ fits: true });
    expect(decodeStep(16, 32768).total).toBe(16e9 + 64 * GiB);
    expect(decodeStep(32, 32768).fits).toBe(false);
    expect(decodeStep(256, 1024).fits).toBe(true);
    expect(decodeStep(256, 4096).fits).toBe(false);
  });
  it('prefill is compute-bound at every length; its attention grows with T² and passes the linear layers at 128K', () => {
    for (const T of TS) {
      const p = prefillOne(T);
      expect(memoryBound(p.linear)).toBe(false);
      expect(memoryBound(p.attn)).toBe(false);
      expect(p.linearIntensity).toBe(T);
      expect(p.ttft).toBe(p.linear.compute + p.attn.compute);
    }
    expect(ms(prefillOne(1024).ttft)).toBe(27.7652);
    expect(ms(prefillOne(4096).ttft)).toBe(116.5585);
    expect(ms(prefillOne(4096).attn.compute)).toBe(7.3319);
    expect(prefillOne(131072).attn.compute).toBeGreaterThan(2 * prefillOne(131072).linear.compute);
  });
  it('formats the slider values, times and sizes', () => {
    expect(BS.map((_, i) => fmtB(i))).toEqual(['1', '2', '4', '8', '16', '32', '64', '128', '256']);
    expect([10, 12, 15, 17].map(fmtT)).toEqual(['1K', '4K', '32K', '128K']);
    expect([0.0061475, 0.0154166, 0.1165585, 11.00131].map(fmtTime)).toEqual(['6.15 ms', '15.4 ms', '116.6 ms', '11.00 s']);
    expect([512 * MiB, 64 * GiB + 16e9, 80 * GiB].map(fmtBytes)).toEqual(['512 MiB', '78.90 GiB', '80.00 GiB']);
    expect([batchOf(PD_B.initial), tokensOf(PD_T.initial)]).toEqual([16, 4096]);
  });
  it('the rows fit in the board', () => {
    expect(PX.X0 + PX.BAR_W).toBeLessThanOrEqual(PX.W - 4);
    expect(PX.LABEL_W).toBeLessThan(PX.X0);
    expect(decodeRowY(0)).toBeGreaterThan(PX.HEAD1 + 2);
    expect(decodeRowY(3) + PX.BAR_H).toBeLessThan(PX.HEAD2 - 9);
    expect(prefillRowY(0)).toBeGreaterThan(PX.HEAD2 + 2);
    expect(prefillRowY(1) + PX.BAR_H).toBeLessThanOrEqual(PX.H - 4);
  });
});

describe('PrefillDecodePlot', () => {
  it('batch 16 at 4K: reading the weights and the KV decides the step, computing decides the prefill', () => {
    const out = renderToStaticMarkup(<PrefillDecodePlot B={16} T={4096} />);
    expect(out).toContain('<div class="pdx" data-b="16" data-t="4096">');
    expect(count(out, /class="pdx__bar /g)).toBe(6);
    expect(out).toContain('<rect class="pdx__bar pdx__bar--mem" data-hl="weight" data-bar="读权重" data-w="1"');
    expect(out).toContain('<rect class="pdx__bar pdx__bar--compute pdx__bar--slack" data-bar="线性层计算" data-w="0.107"');
    expect(out).toContain('<rect class="pdx__bar pdx__bar--mem" data-hl="kv" data-bar="读 KV" data-w="0.537"');
    expect(out).toContain('<rect class="pdx__bar pdx__bar--compute pdx__bar--slack" data-bar="attention 计算" data-w="0.014"');
    expect(out).toContain('<rect class="pdx__bar pdx__bar--mem pdx__bar--slack" data-hl="ttft" data-bar="读写" data-w="0.035"');
    expect(out).toContain('<rect class="pdx__bar pdx__bar--compute" data-hl="ttft" data-bar="计算" data-w="1"');
    expect(out).toContain('decode 一步（batch 16，每个请求出 1 个 token）');
    expect(out).toContain('prefill 一个请求（4K 个 token）');
    expect(out).toContain('<p class="pdx__row" data-hl="weight">线性层：算术强度 <b data-v="lin">16</b> FLOPs/字节（拐点 150），<b data-v="linbound">受带宽限制</b>，<b data-v="lint">4.00 ms</b></p>');
    expect(out).toContain('<p class="pdx__row" data-hl="kv">attention：读 KV <b data-v="kv">8.00 GiB</b>，算术强度 <b data-v="attn">4</b>，受带宽限制，<b data-v="attnt">2.15 ms</b></p>');
    expect(out).toContain('TPOT <b data-v="tpot">6.15 ms</b>，每秒输出 <b data-v="rate">2603</b> 个 token');
    expect(out).toContain('显存：权重 14.90 GiB + KV = <b data-v="total">22.90 GiB</b>，<b data-v="fit">装得下</b>（假设显存 80.00 GiB）');
    expect(out).toContain('<b data-v="ttft">116.6 ms</b>，线性层每字节权重做 <b data-v="plin">4096</b> FLOPs</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('batch 256: the linear layers turn compute-bound at 1K, and at 4K the KV no longer fits', () => {
    const a = renderToStaticMarkup(<PrefillDecodePlot B={256} T={1024} />);
    expect(a).toContain('<rect class="pdx__bar pdx__bar--mem pdx__bar--slack" data-hl="weight" data-bar="读权重"');
    expect(a).toContain('<rect class="pdx__bar pdx__bar--compute" data-bar="线性层计算"');
    expect(a).toContain('<b data-v="linbound">受算力限制</b>');
    expect(a).toContain('<b data-v="tpot">15.4 ms</b>');
    expect(a).toContain('<b data-v="fit">装得下</b>');
    const b = renderToStaticMarkup(<PrefillDecodePlot B={256} T={4096} />);
    expect(b).toContain('<b data-v="total">142.90 GiB</b>');
    expect(b).toContain('<b data-v="fit" class="pdx__over">装不下</b>');
    expect(count(b, /data-hl="kv"/g)).toBe(3);
  });
});
