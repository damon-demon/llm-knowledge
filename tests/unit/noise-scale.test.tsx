import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import NoiseScaleExplorer, { BN_PARAMS, NoiseScalePlot } from '../../src/components/viz/NoiseScaleExplorer';
import { BN_BATCHES, BN_INIT, BN_NOISES, BN_REF, BNX, bnCross, bnCurve, bnFmt, bnLin, bnOpt, bnReadouts, bnSamples, bnSqrt, bnSteps, bnxL, bnxR, bnxYL, bnxYR, type BnCurve } from '../../src/lib/noise-scale';

const render = (bi: number, ni: number) => renderToStaticMarkup(<NoiseScalePlot bi={bi} ni={ni} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
// 每一档噪声尺度（256、1024、4096）、九档 batch 的读数：步数/样本数/线性规则/平方根规则
const TABLE = [
  '5/1.25/1.00/1.00 3/1.5/1.20/0.849 2/2/1.60/0.800 1.5/3/2.40/0.849 1.25/5/4.00/1.00 1.125/9/7.20/1.27 1.0625/17/13.6/1.70 1.03125/33/26.4/2.33 1.015625/65/52.0/3.25',
  '17/1.0625/1.00/1.00 9/1.125/1.06/0.749 5/1.25/1.18/0.588 3/1.5/1.41/0.499 2/2/1.88/0.471 1.5/3/2.82/0.499 1.25/5/4.71/0.588 1.125/9/8.47/0.749 1.0625/17/16.0/1.00',
  '65/1.015625/1.00/1.00 33/1.03125/1.02/0.718 17/1.0625/1.05/0.523 9/1.125/1.11/0.392 5/1.25/1.23/0.308 3/1.5/1.48/0.261 2/2/1.97/0.246 1.5/3/2.95/0.261 1.25/5/4.92/0.308',
];
const line = (ni: number) =>
  BN_BATCHES.map((_, bi) => {
    const r = bnReadouts(bi, ni);
    return `${r.steps}/${r.samples}/${r.lin}/${r.sqrt}`;
  }).join(' ');
const LEFT: readonly BnCurve[] = ['steps', 'samples'];
const pts = (k: BnCurve, bn: number) =>
  bnCurve(k, bn)
    .map(([b, y]) => (LEFT.includes(k) ? `${bnxL(b)},${bnxYL(y)}` : `${bnxR(b)},${bnxYR(y)}`))
    .join(' ');
const VAL: Record<BnCurve, (b: number, bn: number) => number> = { steps: bnSteps, samples: bnSamples, lin: bnLin, sqrt: bnSqrt };

describe('the steps–examples trade-off and two learning-rate rules (1812.06162)', () => {
  it('the settings and the sliders’ start: B = 1024 on a noise scale of 1024, the critical point', () => {
    expect(BN_BATCHES).toEqual([64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]);
    expect(BN_NOISES).toEqual([256, 1024, 4096]);
    expect(BN_REF).toBe(64);
    expect(BN_INIT).toEqual({ b: 4, n: 1 });
    expect(BN_BATCHES[BN_INIT.b]).toBe(BN_NOISES[BN_INIT.n]);
  });

  it('S/S_min = 1 + B_noise/B and E/E_min = 1 + B/B_noise satisfy eq. 2.11, with E = B·S and B_crit = E_min/S_min = B_noise', () => {
    for (const bn of [...BN_NOISES, 100, 3000])
      for (const b of [...BN_BATCHES, 1, 50, 777, 1e6]) {
        const s = bnSteps(b, bn);
        const e = bnSamples(b, bn);
        // (S/S_min − 1)(E/E_min − 1) = 1；二的幂上是精确的，别的数有舍入：10⁻¹² 够，实测最多差 1.3 × 10⁻¹³（B = 10⁶、噪声尺度 256，1 + 2.56 × 10⁻⁴ 再减 1 丢掉了十几位）
        expect(Math.abs((s - 1) * (e - 1) - 1)).toBeLessThan(1e-12);
        // 样本数 E = B·S，最少的样本数 E_min = B_noise·S_min：E/E_min = (B/B_noise)·S/S_min
        // 10 位（5 × 10⁻¹¹）够，实测最多差 1.1 × 10⁻¹³（B = 10⁶、噪声尺度 1024，b/bn 和 1 + bn/b 各舍入一次，乘出来约 10⁴）
        expect(e).toBeCloseTo((b / bn) * s, 10);
        expect(bnOpt(b, bn)).toBe(1 / s);
        expect(s).toBeGreaterThan(1);
        expect(e).toBeGreaterThan(1);
      }
    for (const bn of BN_NOISES) {
      expect(bnSteps(bn, bn)).toBe(2);
      expect(bnSamples(bn, bn)).toBe(2);
      // 噪声尺度就是论文图 3 的「转折点」：训练速度降到最大的 50%
      expect(bnOpt(bn, bn)).toBe(0.5);
      for (const b of BN_BATCHES) {
        expect((bnSteps(b, bn) - 1) * (bnSamples(b, bn) - 1)).toBe(1);
        expect(bnSamples(b, bn)).toBe((b / bn) * bnSteps(b, bn));
      }
    }
    // 计算题的数：噪声尺度 10⁶，B = 2.5 × 10⁵、10⁶、4 × 10⁶
    expect([2.5e5, 1e6, 4e6].map((b) => [bnSteps(b, 1e6), bnSamples(b, 1e6)])).toEqual([
      [5, 1.25],
      [2, 2],
      [1.25, 5],
    ]);
    // 步数随 B 减少、样本数随 B 增加
    for (const bn of BN_NOISES)
      for (let i = 1; i < BN_BATCHES.length; i++) {
        expect(bnSteps(BN_BATCHES[i], bn)).toBeLessThan(bnSteps(BN_BATCHES[i - 1], bn));
        expect(bnSamples(BN_BATCHES[i], bn)).toBeGreaterThan(bnSamples(BN_BATCHES[i - 1], bn));
      }
  });

  it('the two rules from B = 64: ε_opt(64)·(B/64) and ε_opt(64)·√(B/64), each divided by ε_opt(B)', () => {
    for (const bn of [...BN_NOISES, 100])
      for (const b of [...BN_BATCHES, 100, 5000]) {
        // 规则的学习率除以这个 B 上的最优步长，按定义算一遍；13 位（5 × 10⁻¹⁴）够，实测最多差 3.6 × 10⁻¹⁵
        expect(bnLin(b, bn)).toBeCloseTo((bnOpt(64, bn) * (b / 64)) / bnOpt(b, bn), 13);
        expect(bnSqrt(b, bn)).toBeCloseTo((bnOpt(64, bn) * Math.sqrt(b / 64)) / bnOpt(b, bn), 13);
        expect(bnLin(b, bn) / bnSqrt(b, bn)).toBeCloseTo(Math.sqrt(b / 64), 13);
      }
    for (const bn of BN_NOISES) {
      expect(bnLin(64, bn)).toBe(1);
      expect(bnSqrt(64, bn)).toBe(1);
      // 线性规则在 B = B_noise + 128 时正好是 2 倍，之前不到、之后超过
      expect(bnCross(bn)).toBe(bn + 128);
      expect(bnLin(bnCross(bn), bn)).toBe(2);
      expect(bnLin(bnCross(bn) - 1, bn)).toBeLessThan(2);
      expect(bnLin(bnCross(bn) + 1, bn)).toBeGreaterThan(2);
      // 平方根规则在对数轴上以 B_noise 为中心对称，最低点在 B_noise，值是 2√(64·B_noise)/(64 + B_noise)，回到 1 是在 B = B_noise²/64
      // 噪声尺度是 2 的幂，两边的开方都是精确的，各只有一次除法，实测逐位相同；15 位（5 × 10⁻¹⁶）留几个 ulp
      expect(bnSqrt(bn, bn)).toBeCloseTo((2 * Math.sqrt(64 * bn)) / (64 + bn), 15);
      for (const b of [100, 300, 2000]) {
        expect(bnSqrt(b, bn)).toBeGreaterThan(bnSqrt(bn, bn));
        // 13 位（5 × 10⁻¹⁴）够，实测最多差 2.2 × 10⁻¹⁶（对称的两点各算一遍，√ 和除法各舍入一次）
        expect(bnSqrt((bn * bn) / b, bn)).toBeCloseTo(bnSqrt(b, bn), 13);
      }
      // B = B_noise²/64 也是 2 的幂，开方和 (B + B_noise)/(64 + B_noise) 都是精确的，实测差 0；14 位留几个 ulp
      expect(bnSqrt((bn * bn) / 64, bn)).toBeCloseTo(1, 14);
    }
    expect(bnSqrt(1024, 1024)).toBe(8 / 17);
    expect(bnSqrt(16384, 1024)).toBe(1);
    expect(bnSqrt(1024, 256)).toBe(1);
    // 默认（B = B_noise = 1024）：线性 2048/1088 = 32/17，平方根 8/17
    expect(bnLin(1024, 1024)).toBe(32 / 17);
  });

  it('the guards of the model and the format, on both sides', () => {
    for (const bad of [0, -1, NaN, Infinity, true as unknown as number]) {
      for (const f of [bnSteps, bnSamples, bnOpt, bnLin, bnSqrt]) {
        expect(() => f(bad, 1024)).toThrow(`a batch size must be a positive finite number, got ${bad}`);
        expect(() => f(1024, bad)).toThrow(`the noise scale must be a positive finite number, got ${bad}`);
      }
      expect(() => bnCross(bad)).toThrow(`the noise scale must be a positive finite number, got ${bad}`);
    }
    expect(bnSteps(1e-9, 1e-9)).toBe(2);
    expect(bnCross(1e-9)).toBe(128.000000001);
    expect([1, 1.6, 52, 8 / 17, 0.1, 99.94, 0.12345].map(bnFmt)).toEqual(['1.00', '1.60', '52.0', '0.471', '0.100', '99.9', '0.123']);
    for (const bad of [0.0999, 100, -1, NaN, Infinity]) expect(() => bnFmt(bad)).toThrow(`a ratio in [0.1, 100), got ${bad}`);
  });

  it('the readouts at every setting, none near a rounding midpoint', () => {
    for (let ni = 0; ni < 3; ni++) expect(line(ni)).toBe(TABLE[ni]);
    expect(bnReadouts(4, 1)).toEqual({ b: '1024', noise: '1024', steps: '2', samples: '2', crit: '1024', lin: '1.88', cross: '1152', sqrt: '0.471' });
    expect([0, 1, 2].map((ni) => [bnReadouts(0, ni).crit, bnReadouts(8, ni).cross, bnReadouts(3, ni).noise])).toEqual([
      ['256', '384', '256'],
      ['1024', '1152', '1024'],
      ['4096', '4224', '4096'],
    ]);
    expect(BN_BATCHES.map((_, bi) => bnReadouts(bi, 2).b)).toEqual(['64', '128', '256', '512', '1024', '2048', '4096', '8192', '16384']);
    for (const bad of [-1, 9, 0.5, NaN]) expect(() => bnReadouts(bad, 1)).toThrow(`the batch switch is an integer in [0, 8], got ${bad}`);
    for (const bad of [-1, 3, 0.5, NaN]) expect(() => bnReadouts(4, bad)).toThrow(`the noise switch is an integer in [0, 2], got ${bad}`);
    // 三位有效数字：每个读数离进位的中点都在末位的 0.02 以外（最近的是噪声尺度 256、B = 128 和 512 时平方根规则的 0.84853，差末位的 0.0281）
    let worst = 1;
    for (const bn of BN_NOISES)
      for (const b of BN_BATCHES)
        for (const x of [bnLin(b, bn), bnSqrt(b, bn)]) {
          const f = ((x / 10 ** Math.floor(Math.log10(x))) * 100) % 1;
          worst = Math.min(worst, Math.abs(f - 0.5));
        }
    expect(worst).toBeGreaterThan(0.02);
    expect(worst).toBeCloseTo(0.0281, 4);
  });

  it('the curves: 161 points from B = 64 to 16384, each inside its panel at every noise scale', () => {
    for (const k of ['steps', 'samples', 'lin', 'sqrt'] as const)
      for (const bn of BN_NOISES) {
        const c = bnCurve(k, bn);
        expect(c).toHaveLength(161);
        expect(c[0]).toEqual([64, VAL[k](64, bn)]);
        expect(c[80]).toEqual([1024, VAL[k](1024, bn)]);
        expect(c[160]).toEqual([16384, VAL[k](16384, bn)]);
        // 第二个点的 B 是 2 ** (6 + 1/20)，和 2 ** 6.05 是同一个数，实测差 0；12 位留余地
        expect(c[1][0]).toBeCloseTo(2 ** 6.05, 12);
        const ys = c.map(([, y]) => y);
        if (LEFT.includes(k)) {
          expect(Math.min(...ys)).toBeGreaterThanOrEqual(1);
          expect(Math.max(...ys)).toBeLessThanOrEqual(128);
        } else {
          expect(Math.min(...ys)).toBeGreaterThanOrEqual(0.125);
          expect(Math.max(...ys)).toBeLessThanOrEqual(64);
        }
      }
    // 最高的是样本数和步数的 65（4096 和 256 两头），右边最高 52、最低 0.246
    expect(bnSamples(16384, 256)).toBe(65);
    expect(bnSteps(64, 4096)).toBe(65);
    expect(Math.min(...bnCurve('sqrt', 4096).map(([, y]) => y))).toBeCloseTo(0.2462, 4);
    expect(() => bnCurve('loss' as BnCurve, 1024)).toThrow('the curve is one of steps, samples, lin, sqrt, got loss');
  });
});

describe('NoiseScalePlot', () => {
  it('the geometry helpers, with their guards and the layout', () => {
    expect(BN_BATCHES.map(bnxL)).toEqual([30, 48.75, 67.5, 86.25, 105, 123.75, 142.5, 161.25, 180]);
    expect(BN_BATCHES.map(bnxR)).toEqual([230, 248.75, 267.5, 286.25, 305, 323.75, 342.5, 361.25, 380]);
    expect([1, 2, 4, 8, 16, 64, 128].map(bnxYL)).toEqual([146, 128.29, 110.57, 92.86, 75.14, 39.71, 22]);
    expect([0.125, 0.25, 1, 2, 8, 64].map(bnxYR)).toEqual([146, 132.22, 104.67, 90.89, 63.33, 22]);
    for (const bad of [63.9, 16385, NaN]) {
      expect(() => bnxL(bad)).toThrow(`a batch size in [64, 16384], got ${bad}`);
      expect(() => bnxR(bad)).toThrow(`a batch size in [64, 16384], got ${bad}`);
    }
    for (const bad of [0.99, 128.1, NaN]) expect(() => bnxYL(bad)).toThrow(`a ratio in [1, 128], got ${bad}`);
    for (const bad of [0.124, 64.1, NaN]) expect(() => bnxYR(bad)).toThrow(`a ratio in [0.125, 64], got ${bad}`);
    expect(BNX).toEqual({ W: 400, H: 212, LX: 30, LW: 150, RX: 230, RW: 150, XMIN: 6, XMAX: 14, LYMAX: 7, RYMIN: -3, RYMAX: 6, PY: 22, PH: 124, TICK_Y: 157, NAME_Y: 169, LEGEND_Y: 189, LEGEND_Y2: 205 });
    // 左边横轴的「16384」（9px，约宽 25）的右端离右边纵轴的「1/8」（约宽 13）的左端还有 10 以上；右边的「16384」离画板的右边还有 4
    expect(BNX.LX + BNX.LW + 12.5 + 10 + 13 + 3).toBeLessThanOrEqual(BNX.RX);
    expect(BNX.RX + BNX.RW + 12.5 + 4).toBeLessThanOrEqual(BNX.W);
    // 两个标题（10px，各 11、12 个字）都在自己那一格里
    expect(BNX.LX + 12 * 10).toBeLessThanOrEqual(BNX.RX - 10);
    expect(BNX.RX + 11 * 10).toBeLessThanOrEqual(BNX.W);
    // 刻度的字框（9px，约高 10.8）在框的下面；横轴的名字比刻度低 12；两行图例和横轴的名字、彼此都隔 14 以上，第二行的字框离画板的下边还要 2
    expect(BNX.TICK_Y - 9).toBeGreaterThan(BNX.PY + BNX.PH);
    expect(BNX.NAME_Y - BNX.TICK_Y).toBeGreaterThanOrEqual(12);
    expect(BNX.LEGEND_Y - BNX.NAME_Y).toBeGreaterThanOrEqual(16);
    expect(BNX.LEGEND_Y2 - BNX.LEGEND_Y).toBeGreaterThanOrEqual(14);
    expect(BNX.LEGEND_Y2 + 2.7 + 2).toBeLessThanOrEqual(BNX.H);
    // 左边相邻两个纵轴刻度（1 和 2）隔 17.7，右边（1 和 2）隔 13.8，都比 9px 的字高
    expect(bnxYL(1) - bnxYL(2)).toBeGreaterThan(11);
    expect(bnxYR(1) - bnxYR(2)).toBeGreaterThan(11);
  });

  it('the frames, the grid, the reference lines, the ticks and the titles', () => {
    const h = render(4, 1);
    expect(h).toContain('<text class="bnx__title" x="30" y="16">步数、样本数是最少的几倍</text><text class="bnx__title" x="230" y="16">学习率是最优步长的几倍</text>');
    expect(h).toContain(
      '<rect class="bnx__frame" x="30" y="22" width="150" height="124"></rect><line class="bnx__grid" x1="30" y1="128.29" x2="180" y2="128.29"></line><line class="bnx__grid" x1="30" y1="110.57" x2="180" y2="110.57"></line><line class="bnx__grid" x1="30" y1="75.14" x2="180" y2="75.14"></line><line class="bnx__grid" x1="30" y1="39.71" x2="180" y2="39.71"></line>',
    );
    expect(h).toContain(
      '<rect class="bnx__frame" x="230" y="22" width="150" height="124"></rect><line class="bnx__grid" x1="230" y1="63.33" x2="380" y2="63.33"></line><line class="bnx__opt" x1="230" y1="104.67" x2="380" y2="104.67"></line><line class="bnx__twice" x1="230" y1="90.89" x2="380" y2="90.89"></line>',
    );
    expect([...h.matchAll(/class="bnx__ytick" x="([^"]+)" y="([^"]+)" text-anchor="end">([^<]*)</g)].map((m) => `${m[3]}@${m[1]},${m[2]}`)).toEqual([
      '1@27,149',
      '2@27,131.29',
      '4@27,113.57',
      '16@27,78.14',
      '64@27,42.71',
      '1/8@227,149',
      '1@227,107.67',
      '2@227,93.89',
      '8@227,66.33',
      '64@227,25',
    ]);
    // 横轴第一个刻度从框的左边往右写（start），别的居中：「64」（约宽 11）不压住纵轴最下面右对齐在 27、227 的「1」「1/8」
    expect([...h.matchAll(/class="bnx__tick" x="([^"]+)" y="([^"]+)" text-anchor="(\w+)">([^<]*)</g)].map((m) => `${m[4]}@${m[1]},${m[2]} ${m[3]}`)).toEqual([
      '64@30,157 start',
      '256@67.5,157 middle',
      '1024@105,157 middle',
      '4096@142.5,157 middle',
      '16384@180,157 middle',
      '64@230,157 start',
      '256@267.5,157 middle',
      '1024@305,157 middle',
      '4096@342.5,157 middle',
      '16384@380,157 middle',
      'batch B（对数刻度）@105,169 middle',
      'batch B（对数刻度）@305,169 middle',
    ]);
  });

  it('the current B is a dotted line in both panels, outside every group', () => {
    const now = (x: number, y: number) => `<line class="bnx__now" x1="${x}" y1="22" x2="${x}" y2="146"></line><line class="bnx__now" x1="${y}" y1="22" x2="${y}" y2="146"></line><g class="bnx__set bnx__set--steps"`;
    expect(render(4, 1)).toContain(now(105, 305));
    expect(render(0, 0)).toContain(now(30, 230));
    expect(render(8, 2)).toContain(now(180, 380));
    expect(render(2, 1)).toContain(now(67.5, 267.5));
    for (let bi = 0; bi < BN_BATCHES.length; bi++) for (let ni = 0; ni < BN_NOISES.length; ni++) expect(render(bi, ni)).toContain(now(bnxL(BN_BATCHES[bi]), bnxR(BN_BATCHES[bi])));
  });

  it('each curve is one group with its dot at the current B, drawn as steps, samples, lin, sqrt, and crit last', () => {
    for (const [bi, ni] of BN_BATCHES.flatMap((_, bi) => BN_NOISES.map((_, ni) => [bi, ni]))) {
      const b = BN_BATCHES[bi];
      const bn = BN_NOISES[ni];
      const dot = (k: BnCurve) =>
        LEFT.includes(k) ? `<circle class="bnx__dot bnx__dot--${k}" cx="${bnxL(b)}" cy="${bnxYL(VAL[k](b, bn))}" r="2.5"></circle>` : `<circle class="bnx__dot bnx__dot--${k}" cx="${bnxR(b)}" cy="${bnxYR(VAL[k](b, bn))}" r="2.5"></circle>`;
      const groups = (['steps', 'samples', 'lin', 'sqrt'] as const).map((k) => `<g class="bnx__set bnx__set--${k}" data-hl="${k}"><polyline class="bnx__hitline" points="${pts(k, bn)}"></polyline><polyline class="bnx__curve bnx__curve--${k}" points="${pts(k, bn)}"></polyline>${dot(k)}</g>`).join('');
      const crit = `<g class="bnx__set bnx__set--crit" data-hl="crit"><line class="bnx__critline" x1="${bnxR(bn)}" y1="22" x2="${bnxR(bn)}" y2="146"></line><circle class="bnx__hitring" cx="${bnxL(bn)}" cy="128.29" r="7"></circle><circle class="bnx__ring" cx="${bnxL(bn)}" cy="128.29" r="4"></circle></g>`;
      expect(render(bi, ni)).toContain(`></line>${groups}${crit}<g class="bnx__key">`);
    }
    // 几个点：默认设定下两条左边的线在 (1024, 2) 相交，点也在那里；线性规则的点在 1.88，平方根在 0.471；左边两头是 17（纵坐标 73.59）
    const h = render(4, 1);
    expect(h).toContain('<circle class="bnx__dot bnx__dot--steps" cx="105" cy="128.29" r="2.5"></circle>');
    expect(h).toContain('<circle class="bnx__dot bnx__dot--samples" cx="105" cy="128.29" r="2.5"></circle>');
    expect(h).toContain(`<circle class="bnx__dot bnx__dot--lin" cx="305" cy="${bnxYR(32 / 17)}" r="2.5"></circle>`);
    expect(h).toContain(`<circle class="bnx__dot bnx__dot--sqrt" cx="305" cy="${bnxYR(8 / 17)}" r="2.5"></circle>`);
    expect([bnxYR(32 / 17), bnxYR(8 / 17)]).toEqual([92.09, 119.65]);
    expect(pts('steps', 1024).split(' ')[0]).toBe('30,73.59');
    expect(pts('steps', 1024).split(' ')[80]).toBe('105,128.29');
    expect(pts('samples', 1024).split(' ')[160]).toBe('180,73.59');
    expect(pts('lin', 256).split(' ')[160]).toBe(`380,${bnxYR(52)}`);
    expect(pts('sqrt', 1024).split(' ')[160]).toBe('380,104.67');
    // 临界点：噪声尺度 256、1024、4096 时圈在左边的 67.5、105、142.5，右边的竖线在 267.5、305、342.5
    expect([0, 1, 2].map((ni) => /<circle class="bnx__ring" cx="([^"]+)"/.exec(render(4, ni))?.[1])).toEqual(['67.5', '105', '142.5']);
    expect([0, 1, 2].map((ni) => /<line class="bnx__critline" x1="([^"]+)"/.exec(render(0, ni))?.[1])).toEqual(['267.5', '305', '342.5']);
  });

  it('the legend pairs in two rows, and each key on one figure group and one readout row', () => {
    const h = render(4, 1);
    expect(h).toContain(
      '<g class="bnx__key"><g class="bnx__pair bnx__pair--steps"><line class="bnx__swatch bnx__curve bnx__curve--steps" x1="4" y1="186" x2="16" y2="186"></line><text class="bnx__name" x="20" y="189">步数</text></g><g class="bnx__pair bnx__pair--samples"><line class="bnx__swatch bnx__curve bnx__curve--samples" x1="54" y1="186" x2="66" y2="186"></line><text class="bnx__name" x="70" y="189">样本数</text></g><g class="bnx__pair bnx__pair--crit"><circle class="bnx__swatch bnx__ring" cx="120" cy="186" r="3"></circle><text class="bnx__name" x="130" y="189">临界 batch</text></g><g class="bnx__pair bnx__pair--now"><line class="bnx__swatch bnx__now" x1="200" y1="182" x2="200" y2="190"></line><text class="bnx__name" x="210" y="189">当前 B</text></g><g class="bnx__pair bnx__pair--lin"><line class="bnx__swatch bnx__curve bnx__curve--lin" x1="4" y1="202" x2="16" y2="202"></line><text class="bnx__name" x="20" y="205">线性规则</text></g><g class="bnx__pair bnx__pair--sqrt"><line class="bnx__swatch bnx__curve bnx__curve--sqrt" x1="74" y1="202" x2="86" y2="202"></line><text class="bnx__name" x="90" y="205">平方根规则</text></g><g class="bnx__pair bnx__pair--opt"><line class="bnx__swatch bnx__opt" x1="154" y1="202" x2="166" y2="202"></line><text class="bnx__name" x="170" y="205">最优步长</text></g><g class="bnx__pair bnx__pair--twice"><line class="bnx__swatch bnx__twice" x1="224" y1="202" x2="236" y2="202"></line><text class="bnx__name" x="240" y="205">2 倍：loss 的期望不再下降</text></g></g>',
    );
    for (const [bi, ni] of [[4, 1], [0, 0], [8, 2]]) {
      const r = render(bi, ni);
      for (const key of ['steps', 'samples', 'crit', 'lin', 'sqrt']) expect(count(r, new RegExp(`data-hl="${key}"`, 'g'))).toBe(2);
      expect(count(r, /data-hl=/g)).toBe(10);
      expect(count(r, /class="bnx__hitline"/g)).toBe(4);
      expect(count(r, /class="bnx__hitring"/g)).toBe(1);
      expect(count(r, /class="bnx__dot /g)).toBe(4);
      expect(count(r, /class="bnx__now"/g)).toBe(2);
      expect(count(r, /<text /g)).toBe(2 + 10 + 12 + 8);
      expect(r).not.toContain('<!--');
    }
  });

  it('the readout rows carry their keys and the numbers, and the aria-label says the same', () => {
    const h = render(4, 1);
    expect(['steps', 'samples', 'crit', 'lin', 'cross', 'sqrt'].map((k) => v(h, k))).toEqual(['2', '2', '1024', '1.88', '1152', '0.471']);
    expect(h).toContain('<p class="bnx__row-read" data-hl="steps">步数是最少步数的 <b data-v="steps">2</b>\u00a0倍</p>');
    expect(h).toContain('<p class="bnx__row-read" data-hl="samples">样本数是最少样本数的 <b data-v="samples">2</b>\u00a0倍</p>');
    expect(h).toContain('<p class="bnx__row-read" data-hl="crit">临界 batch：<b data-v="crit">1024</b>（这里取成等于噪声尺度），B 等于它时步数、样本数都是最少的 2\u00a0倍</p>');
    expect(h).toContain('<p class="bnx__row-read" data-hl="lin">线性规则（从 B = 64 起，学习率乘上 B/64）：最优步长的 <b data-v="lin">1.88</b>\u00a0倍；B 超过 <b data-v="cross">1152</b> 就过了 2\u00a0倍</p>');
    expect(h).toContain('<p class="bnx__row-read" data-hl="sqrt">平方根规则（学习率乘上 √(B/64)）：最优步长的 <b data-v="sqrt">0.471</b>\u00a0倍，B 等于噪声尺度时最低</p>');
    expect([...h.matchAll(/<p class="bnx__row-read" data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['steps', 'samples', 'crit', 'lin', 'sqrt']);
    expect(h).toContain('aria-label="batch 1024、噪声尺度 1024：步数是最少的 2 倍，样本数是最少的 2 倍；线性规则的学习率是最优步长的 1.88 倍，平方根规则是 0.471 倍"');
    expect(h).toContain('<div class="bnx" data-b="1024" data-n="1024">');
    const lo = render(0, 2);
    expect(['steps', 'samples', 'crit', 'lin', 'cross', 'sqrt'].map((k) => v(lo, k))).toEqual(['65', '1.015625', '4096', '1.00', '4224', '1.00']);
    expect(lo).toContain('<div class="bnx" data-b="64" data-n="4096">');
    const hi = render(8, 0);
    expect(['steps', 'samples', 'crit', 'lin', 'cross', 'sqrt'].map((k) => v(hi, k))).toEqual(['1.015625', '65', '256', '52.0', '384', '3.25']);
    expect(hi).toContain('aria-label="batch 16384、噪声尺度 256：步数是最少的 1.015625 倍，样本数是最少的 65 倍；线性规则的学习率是最优步长的 52.0 倍，平方根规则是 3.25 倍"');
    expect(v(render(5, 1), 'lin')).toBe('2.82');
  });

  it('the explorer starts at B = 1024 on a noise scale of 1024, with the two slider labels and the note', () => {
    const html = renderToStaticMarkup(<NoiseScaleExplorer />);
    expect(html).toContain('<figure class="viz-explorable" aria-label="batch 和噪声尺度：拖动 batch、切换噪声尺度，看步数、样本数和两条学习率规则怎样变">');
    expect(html).toContain(
      '<p class="bnx__note">示意：1812.06162 的模型。到同一个 loss，batch 为 B 时的步数是最少步数的 1 + 噪声尺度/B 倍，样本数是最少样本数的 1 + B/噪声尺度 倍；论文的临界 batch 是最少样本数除以最少步数，噪声尺度在训练中不变时它正好等于噪声尺度，这里就取成相等（真实训练里噪声尺度通常随 loss 下降而变大，论文说临界 batch 约等于它在训练中适当的平均）。右边是 SGD 在二次近似下的一步：最优步长是 batch 无穷大时的 1/(1 + 噪声尺度/B)，两条规则都从 B = 64、学习率取那里的最优步长起放大 batch，竖的虚线在 B 等于噪声尺度（临界 batch）处；学习率是最优步长的 c 倍时，这一步 loss 期望的下降是最优的 c(2 − c)，过了 2 倍就不降反升。Adam 的最优学习率随 batch 涨得更慢，平方根规则是给 Adam 的（2205.10287），这张图只画 SGD。</p>',
    );
    expect([...html.matchAll(/<span>([^<]*)<\/span>/g)].map((m) => m[1])).toEqual(['batch B', '噪声尺度']);
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['1024', '1024']);
    expect(html).toContain('<div class="bnx" data-b="1024" data-n="1024">');
    expect(html).not.toContain('<!--');
  });

  it('BN_PARAMS: the batch and noise-scale sliders, with every step’s format', () => {
    expect(BN_PARAMS.some((q) => 'step' in q)).toBe(false);
    expect(BN_PARAMS.map((q) => [q.key, q.label, q.min, q.max, q.initial])).toEqual([
      ['b', 'batch B', 0, 8, 4],
      ['n', '噪声尺度', 0, 2, 1],
    ]);
    expect(BN_BATCHES.map((_, i) => BN_PARAMS[0].format(i))).toEqual(['64', '128', '256', '512', '1024', '2048', '4096', '8192', '16384']);
    expect([0, 1, 2].map((i) => BN_PARAMS[1].format(i))).toEqual(['256', '1024', '4096']);
  });
});
