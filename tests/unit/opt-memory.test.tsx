import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import OptMemoryExplorer, { OM_PARAMS, OptMemoryPlot } from '../../src/components/viz/OptMemoryExplorer';
import { OM_BLOCK, OM_DIM, OM_FP32, OM_INIT, OM_MASTER, OM_OPTS, OM_PARTS, OM_RANKS, OMX, omBytes, omFmt, omPct, omReadouts, omSegments, omState, omTotal, omxX, omxY } from '../../src/lib/opt-memory';
import { BYTES_PER_PARAM } from '../../src/lib/zero';

const render = (master: number, r: number) => renderToStaticMarkup(<OptMemoryPlot master={master} r={r} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const parts = (opt: number, master: number, r: number) => {
  const b = omBytes(opt, master, r);
  return OM_PARTS.map((p) => b[p]).join(' ');
};

describe('the bytes per parameter of six optimizers', () => {
  it('the settings, the sliders’ start, and FP32 read from zero.ts', async () => {
    expect(OM_PARTS).toEqual(['param', 'grad', 'master', 'm', 'v', 'extra']);
    expect(OM_OPTS).toEqual(['AdamW', '8-bit AdamW', 'GaLore', 'Lion / Muon', 'Adafactor', 'SGD']);
    expect(OM_RANKS).toEqual([128, 256, 512, 1024, 2048]);
    expect(OM_MASTER).toEqual(['FP32', '不存']);
    expect(OM_INIT).toEqual({ master: 0, r: 3 });
    expect([OM_DIM, OM_BLOCK, OM_FP32]).toEqual([4096, 2048, 4]);
    // zero-fsdp 的 16 字节：参数 2、梯度 2、优化器状态 12，本图的 AdamW 正好是它
    expect(BYTES_PER_PARAM).toEqual({ param: 2, grad: 2, optim: 12 });
    expect(omTotal(0, 0, 1024)).toBe(BYTES_PER_PARAM.param + BYTES_PER_PARAM.grad + BYTES_PER_PARAM.optim);
    // 换一份 zero.ts：图跟着它走，说明是读出来的、不是另写的一份
    vi.resetModules();
    vi.doMock('../../src/lib/zero', () => ({ BYTES_PER_PARAM: { param: 3, grad: 5, optim: 24 } }));
    const mocked = await import('../../src/lib/opt-memory');
    expect([mocked.OM_FP32, mocked.omTotal(0, 0, 1024), mocked.omTotal(5, 1, 1024)]).toEqual([8, 32, 8]);
    vi.doUnmock('../../src/lib/zero');
    vi.resetModules();
  });

  it('every part of every bar with the FP32 master copy, at r = 1024', () => {
    // 次序：参数、梯度、主参数、m、v、其他；都是 2 的幂的分数，在浮点里是精确的，用 toBe
    expect(OM_OPTS.map((_, i) => parts(i, 0, 1024))).toEqual(['2 2 4 4 4 0', '2 2 4 1 1 0.00390625', '2 2 4 1 1 1', '2 2 4 4 0 0', '2 2 4 0 0.001953125 0', '2 2 4 0 0 0']);
    expect(OM_OPTS.map((_, i) => omTotal(i, 0, 1024))).toEqual([16, 10.00390625, 11, 12, 8.001953125, 8]);
    // 不存主参数：每根条少 4 字节
    expect(OM_OPTS.map((_, i) => omTotal(i, 1, 1024))).toEqual([12, 6.00390625, 7, 8, 4.001953125, 4]);
    expect(omBytes(5, 1, 128)).toEqual({ param: 2, grad: 2, master: 0, m: 0, v: 0, extra: 0 });
  });

  it('8-bit: one byte for each moment and one FP32 scale per 2048 values; Adafactor: a row and a column of 4096', () => {
    const q = omBytes(1, 0, 1024);
    expect(q.extra).toBe((2 * 4) / 2048);
    // 不算缩放就少 0.0039 字节：合计 10.004 变成 10
    expect(omFmt(omTotal(1, 0, 1024) - q.extra)).toBe('10');
    expect(omBytes(4, 0, 1024).v).toBe((4 * (4096 + 4096)) / (4096 * 4096));
    // 和 r 无关
    for (const r of OM_RANKS) {
      expect(omBytes(1, 0, r)).toEqual(q);
      expect(omBytes(4, 0, r).v).toBe(1 / 512);
    }
  });

  it('GaLore: m, v and the projector each 4r/4096 bytes, the state 12r/4096, at most 3/4 of AdamW’s', () => {
    expect(OM_RANKS.map((r) => parts(2, 0, r))).toEqual(['2 2 4 0.125 0.125 0.125', '2 2 4 0.25 0.25 0.25', '2 2 4 0.5 0.5 0.5', '2 2 4 1 1 1', '2 2 4 2 2 2']);
    expect(OM_RANKS.map((r) => omState(2, r))).toEqual([0.375, 0.75, 1.5, 3, 6]);
    expect(OM_RANKS.map((r) => omState(2, r) / omState(0, r))).toEqual([0.046875, 0.09375, 0.1875, 0.375, 0.75]);
    // r 翻倍状态也翻倍；r = 2048 时也只有 AdamW 的状态（8 字节）的 3/4
    for (let i = 1; i < 5; i++) expect(omState(2, OM_RANKS[i])).toBe(2 * omState(2, OM_RANKS[i - 1]));
    expect(omState(0, 1024)).toBe(8);
    expect(OM_RANKS.map((r) => omTotal(2, 0, r))).toEqual([8.375, 8.75, 9.5, 11, 14]);
  });

  it('the guards on both sides', () => {
    for (const bad of [-1, 6, 2.5, NaN]) expect(() => omBytes(bad, 0, 1024)).toThrow(`the optimizer index is an integer in [0, 5], got ${bad}`);
    for (const ok of [0, 5]) expect(() => omBytes(ok, 0, 1024)).not.toThrow();
    for (const bad of [-1, 2, 0.5, NaN]) expect(() => omBytes(0, bad, 1024)).toThrow(`the master switch is 0 or 1, got ${bad}`);
    for (const bad of [64, 127, 129, 4096, 1000, NaN]) expect(() => omBytes(0, 0, bad)).toThrow(`the rank is one of 128, 256, 512, 1024, 2048, got ${bad}`);
    for (const ok of [128, 2048]) expect(() => omBytes(2, 1, ok)).not.toThrow();
    expect(() => omTotal(6, 0, 1024)).toThrow('the optimizer index is an integer in [0, 5], got 6');
    expect(() => omState(2, 4096)).toThrow('the rank is one of 128, 256, 512, 1024, 2048, got 4096');
  });

  it('the formats: at most three decimals for bytes, an exact percentage for ratios', () => {
    expect([16, 10.00390625, 8.001953125, 0.00390625, 0.001953125, 8.375, 0.125, 0].map(omFmt)).toEqual(['16', '10.004', '8.002', '0.004', '0.002', '8.375', '0.125', '0']);
    expect([0, 0.046875, 0.09375, 0.1875, 0.375, 0.75, 1].map(omPct)).toEqual(['0%', '4.6875%', '9.375%', '18.75%', '37.5%', '75%', '100%']);
    for (const bad of [-1e-9, NaN, Infinity]) expect(() => omFmt(bad)).toThrow(`a non-negative finite number of bytes, got ${bad}`);
    for (const bad of [-1e-9, NaN, Infinity]) expect(() => omPct(bad)).toThrow(`a non-negative finite ratio, got ${bad}`);
  });

  it('the readouts at every setting', () => {
    expect(omReadouts(0, 1024)).toEqual({ master: 'FP32，4\u00a0字节', adamw: '16\u00a0字节', fp32: '4\u00a0字节', int8: '1\u00a0字节', scale: '0.004\u00a0字节', r: '1024', each: '1\u00a0字节', ratio: '37.5%', totals: ['16', '10.004', '11', '12', '8.002', '8'] });
    expect(omReadouts(1, 128)).toEqual({ master: '不存', adamw: '12\u00a0字节', fp32: '4\u00a0字节', int8: '1\u00a0字节', scale: '0.004\u00a0字节', r: '128', each: '0.125\u00a0字节', ratio: '4.6875%', totals: ['12', '6.004', '4.375', '8', '4.002', '4'] });
    const line = (master: number) => OM_RANKS.map((r) => `${omReadouts(master, r).each}/${omReadouts(master, r).ratio}/${omReadouts(master, r).totals[2]}`).join(' ');
    expect(line(0)).toBe('0.125\u00a0字节/4.6875%/8.375 0.25\u00a0字节/9.375%/8.75 0.5\u00a0字节/18.75%/9.5 1\u00a0字节/37.5%/11 2\u00a0字节/75%/14');
    expect(line(1)).toBe('0.125\u00a0字节/4.6875%/4.375 0.25\u00a0字节/9.375%/4.75 0.5\u00a0字节/18.75%/5.5 1\u00a0字节/37.5%/7 2\u00a0字节/75%/10');
    // 每个读数在每个设定上都离进位的中点远：字节乘 1000 要么是整数（精确），要么离 .5 在末位的 0.4 以外（最近的是 10.00390625 的 0.40625）；比例乘 10⁶ 是整数
    for (const master of [0, 1])
      for (const r of OM_RANKS) {
        const xs = OM_OPTS.flatMap((_, i) => [omTotal(i, master, r), ...Object.values(omBytes(i, master, r))]);
        for (const x of xs) {
          const f = x * 1000 - Math.floor(x * 1000);
          expect(f === 0 || Math.abs(f - 0.5) > 0.4, `${x}`).toBe(true);
        }
        expect(Number.isInteger((omState(2, r) / omState(0, r)) * 1e6)).toBe(true);
      }
    expect(() => omReadouts(2, 1024)).toThrow('the master switch is 0 or 1, got 2');
    expect(() => omReadouts(0, 100)).toThrow('the rank is one of 128, 256, 512, 1024, 2048, got 100');
  });
});

describe('OptMemoryPlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect([omxX(0), omxX(1), omxX(4), omxX(10.00390625), omxX(16)]).toEqual([84, 101, 152, 254.07, 356]);
    expect([0, 1, 5].map(omxY)).toEqual([20, 42, 130]);
    for (const bad of [-0.01, 16.01, NaN]) expect(() => omxX(bad)).toThrow(`bytes in [0, 16], got ${bad}`);
    expect(() => omxY(6)).toThrow('the optimizer index is an integer in [0, 5], got 6');
    // 最长的名字「8-bit AdamW」（10px，约宽 58）在条的左边、离画板左边还有 10 以上；最长的合计 16 在 356 右边 4，约宽 12，离画板右边还有 28
    expect(OMX.LABEL_X - 58).toBeGreaterThanOrEqual(10);
    expect(OMX.X0 - OMX.LABEL_X).toBeGreaterThanOrEqual(6);
    expect(omxX(16) + 4 + 12 + 20).toBeLessThanOrEqual(OMX.W);
    // 最后一根条的下边在横轴上面；刻度的字框（9px，约高 10.8）在横轴的短线下面；名字比刻度低 12，图例比名字低 16，图例的字框离画板的下边还要 2
    expect(omxY(5) + OMX.BAR_H).toBeLessThan(OMX.AXIS_Y);
    expect(OMX.TICK_Y - 9).toBeGreaterThan(OMX.AXIS_Y + 3);
    expect(OMX.NAME_Y - OMX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(OMX.LEGEND_Y - OMX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(OMX.LEGEND_Y + 2.7 + 2).toBeLessThanOrEqual(OMX.H);
  });

  it('the segments of a bar, left to right, without the empty ones', () => {
    expect(omSegments(0, 0, 1024).map((s) => `${s.part}:${s.x}+${s.w}`)).toEqual(['param:84+34', 'grad:118+34', 'master:152+68', 'm:220+68', 'v:288+68']);
    expect(omSegments(1, 0, 1024).map((s) => `${s.part}:${s.x}+${s.w}`)).toEqual(['param:84+34', 'grad:118+34', 'master:152+68', 'm:220+17', 'v:237+17', 'extra:254+0.07']);
    expect(omSegments(2, 1, 256).map((s) => `${s.part}:${s.x}+${s.w}`)).toEqual(['param:84+34', 'grad:118+34', 'm:152+4.25', 'v:156.25+4.25', 'extra:160.5+4.25']);
    expect(omSegments(4, 0, 1024).map((s) => `${s.part}:${s.x}+${s.w}`)).toEqual(['param:84+34', 'grad:118+34', 'master:152+68', 'v:220+0.03']);
    expect(omSegments(5, 1, 128).map((s) => s.part)).toEqual(['param', 'grad']);
    expect(omSegments(3, 0, 1024).map((s) => s.bytes)).toEqual([2, 2, 4, 4]);
  });

  it('the labels, the totals at the bars’ ends, the axis and its ticks', () => {
    const h = render(0, 1024);
    expect(h).toContain('<text class="omx__title" x="84" y="12">每个参数占的字节</text>');
    expect([...h.matchAll(/class="omx__label" x="78" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['AdamW@30.5', '8-bit AdamW@52.5', 'GaLore@74.5', 'Lion / Muon@96.5', 'Adafactor@118.5', 'SGD@140.5']);
    expect([...h.matchAll(/class="omx__total" x="([^"]+)" y="([^"]+)">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual(['16@360,30.5', '10.004@258.07,52.5', '11@275,74.5', '12@292,96.5', '8.002@224.03,118.5', '8@224,140.5']);
    expect([...render(1, 128).matchAll(/class="omx__total" x="([^"]+)" y="[^"]+">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['12@292', '6.004@190.07', '4.375@162.38', '8@224', '4.002@156.03', '4@156']);
    expect(h).toContain('<line class="omx__axis" x1="84" y1="147" x2="356" y2="147"></line>');
    expect([...h.matchAll(/<line class="omx__axis" x1="([^"]+)" y1="147" x2="[^"]+" y2="150"><\/line><text class="omx__tick" x="[^"]+" y="161" text-anchor="middle">([^<]*)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['0@84', '4@152', '8@220', '12@288', '16@356']);
    expect(h).toContain('<text class="omx__tick" x="220" y="173" text-anchor="middle">每个参数的字节</text>');
  });

  it('the groups: BF16 outside any, the master copies, the moments of four bars, GaLore’s state', () => {
    const rect = (i: number, s: ReturnType<typeof omSegments>[number]) => `<rect class="omx__seg omx__seg--${s.part}" data-opt="${i}" data-b="${s.bytes}" x="${s.x}" y="${omxY(i)}" width="${s.w}" height="14"></rect>`;
    const of = (master: number, r: number, bars: number[], ps: string[]) => bars.flatMap((i) => omSegments(i, master, r).filter((s) => ps.includes(s.part)).map((s) => rect(i, s))).join('');
    for (const [master, r] of [[0, 1024], [1, 128], [0, 2048], [1, 512]]) {
      const h = render(master, r);
      const st = ['m', 'v', 'extra'];
      expect(h).toContain(
        `<g class="omx__bf16">${of(master, r, [0, 1, 2, 3, 4, 5], ['param', 'grad'])}</g><g class="omx__master" data-hl="master">${of(master, r, [0, 1, 2, 3, 4, 5], ['master'])}</g><g class="omx__moments" data-hl="moments">${of(master, r, [0, 1, 3, 4], st)}</g><g class="omx__galore" data-hl="galore">${of(master, r, [2], st)}</g>`,
      );
      expect(count(h, /class="omx__seg omx__seg--master"/g)).toBe(master === 0 ? 6 : 0);
      expect(count(h, /class="omx__seg omx__seg--param" data-opt/g)).toBe(6);
      expect(count(h, /class="omx__seg omx__seg--grad"/g)).toBe(6);
    }
    // 几段的位置：AdamW 的 v 从 288 画到 356；GaLore r = 2048 时 m 从 220 画 34
    expect(render(0, 1024)).toContain('<rect class="omx__seg omx__seg--v" data-opt="0" data-b="4" x="288" y="20" width="68" height="14"></rect>');
    expect(render(0, 2048)).toContain('<rect class="omx__seg omx__seg--m" data-opt="2" data-b="2" x="220" y="64" width="34" height="14"></rect>');
    expect(render(1, 128)).toContain('<g class="omx__master" data-hl="master"></g>');
  });

  it('the legend pairs, and each key on one figure group and one readout row', () => {
    const h = render(0, 1024);
    expect(h).toContain(
      '<g class="omx__key"><g class="omx__pair omx__pair--bf16"><rect class="omx__swatch omx__seg omx__seg--param" x="4" y="181" width="10" height="8"></rect><text class="omx__name" x="18" y="189">BF16 参数、梯度</text></g><g class="omx__pair omx__pair--master"><rect class="omx__swatch omx__seg omx__seg--master" x="106" y="181" width="10" height="8"></rect><text class="omx__name" x="120" y="189">主参数</text></g><g class="omx__pair omx__pair--m"><rect class="omx__swatch omx__seg omx__seg--m" x="158" y="181" width="10" height="8"></rect><text class="omx__name" x="172" y="189">一阶矩 m</text></g><g class="omx__pair omx__pair--v"><rect class="omx__swatch omx__seg omx__seg--v" x="226" y="181" width="10" height="8"></rect><text class="omx__name" x="240" y="189">二阶矩 v</text></g><g class="omx__pair omx__pair--extra"><rect class="omx__swatch omx__seg omx__seg--extra" x="294" y="181" width="10" height="8"></rect><text class="omx__name" x="308" y="189">缩放、投影矩阵</text></g></g>',
    );
    for (const [master, r] of [[0, 1024], [1, 128], [0, 2048]]) {
      const x = render(master, r);
      for (const key of ['master', 'moments', 'galore']) expect(count(x, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(x, /data-hl=/g)).toBe(6);
      expect(x).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h = render(0, 1024);
    expect(['master', 'adamw', 'fp32', 'int8', 'scale', 'r', 'each', 'ratio'].map((k) => v(h, k))).toEqual(['FP32，4\u00a0字节', '16\u00a0字节', '4\u00a0字节', '1\u00a0字节', '0.004\u00a0字节', '1024', '1\u00a0字节', '37.5%']);
    expect(h).toContain('<p class="omx__row-read" data-hl="master">主参数 <b data-v="master">FP32，4\u00a0字节</b>：AdamW 合计 <b data-v="adamw">16\u00a0字节</b></p>');
    expect(h).toContain('<p class="omx__row-read" data-hl="moments">AdamW 的 m、v 各 <b data-v="fp32">4\u00a0字节</b>；8-bit 的各 <b data-v="int8">1\u00a0字节</b>，每 2048\u00a0个数一个缩放，共 <b data-v="scale">0.004\u00a0字节</b></p>');
    expect(h).toContain('<p class="omx__row-read" data-hl="galore">GaLore，r = <b data-v="r">1024</b>：m、v 和投影矩阵各 <b data-v="each">1\u00a0字节</b>，状态是 AdamW 的 <b data-v="ratio">37.5%</b></p>');
    expect(h).toContain('aria-label="每个参数占的字节，主参数按 FP32 存，GaLore 的 r = 1024：AdamW 16，8-bit AdamW 10.004，GaLore 11，Lion / Muon 12，Adafactor 8.002，SGD 8"');
    expect(h).toContain('<div class="omx" data-master="0" data-r="1024">');
    // 三行的次序：主参数、两个矩、GaLore
    expect([...h.matchAll(/<p class="omx__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['master', 'moments', 'galore']);
    const c = render(1, 128);
    expect(['master', 'adamw', 'r', 'each', 'ratio'].map((k) => v(c, k))).toEqual(['不存', '12\u00a0字节', '128', '0.125\u00a0字节', '4.6875%']);
    expect(c).toContain('<p class="omx__row-read" data-hl="master">主参数 <b data-v="master">不存</b>，更新直接写进 BF16 的参数：AdamW 合计 <b data-v="adamw">12\u00a0字节</b></p>');
    expect(c).toContain('aria-label="每个参数占的字节，主参数不存，GaLore 的 r = 128：AdamW 12，8-bit AdamW 6.004，GaLore 4.375，Lion / Muon 8，Adafactor 4.002，SGD 4"');
    expect(c).toContain('<div class="omx" data-master="1" data-r="128">');
  });

  it('the explorer starts with the FP32 master copy and r = 1024, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<OptMemoryExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="每个参数占几个字节：切换要不要 FP32 的主参数、拖动 GaLore 的 r，看六种优化器的显存账">');
    expect(html).toContain(
      '<p class="omx__note">示意：按混合精度训练算，BF16 的参数和梯度各 2 字节，主参数和优化器状态按 FP32、每个数 4 字节，AdamW 合计 16 字节。8-bit AdamW 的 m、v 各 1 字节，每 2048 个数一个缩放，缩放按 FP32 算是本页的取法（论文没写缩放存成什么）。GaLore 和 Adafactor 的状态和矩阵的形状有关，这里按一个 4096 × 4096 的矩阵算：GaLore 存投影以后 r × 4096 的 m、v 和 4096 × r 的投影矩阵，都按 FP32；Adafactor 的二阶矩只存每行、每列一个数，不带动量。Lion 和 Muon 只存一个动量（Muon 只用于隐藏层的二维矩阵，其余的参数用 AdamW，这里不算）；SGD 不带动量。激活值不在图里。图里的数都按这些设定精确算出。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['主参数', 'GaLore 的 r']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['FP32', '1024']);
    expect(html).toContain('<div class="omx" data-master="0" data-r="1024">');
    expect(html).not.toContain('<!--');
  });

  it('OM_PARAMS: the master switch and the rank slider, with every step’s format', () => {
    expect(OM_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(OM_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['w', '主参数', 0, 1, 0],
      ['r', 'GaLore 的 r', 0, 4, 3],
    ]);
    expect([0, 1].map((i) => OM_PARAMS[0].format(i))).toEqual(['FP32', '不存']);
    expect([0, 1, 2, 3, 4].map((i) => OM_PARAMS[1].format(i))).toEqual(['128', '256', '512', '1024', '2048']);
  });
});
