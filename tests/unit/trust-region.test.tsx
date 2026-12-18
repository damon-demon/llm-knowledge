import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { TrustRegionPlot } from '../../src/components/viz/TrustRegionExplorer';
import {
  TR_DIRS,
  TR_ETA,
  TR_P0,
  TR_SAMPLES,
  TRX,
  trAdvantages,
  trAt,
  trC,
  trDirection,
  trEtaForKl,
  trFisherNorm,
  trFmt,
  trKl,
  trPaths,
  trReturn,
  trVisits,
  trX,
  trY,
} from '../../src/lib/trust-region';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const etas = Array.from({ length: Math.round(TR_ETA.MAX / TR_ETA.STEP) + 1 }, (_, i) => +(i * TR_ETA.STEP).toFixed(2));

describe('the two-step MDP', () => {
  it('has J = 0.325, advantages that average to zero under the old policy, and C = 12.8', () => {
    expect(trReturn(TR_P0)).toBeCloseTo(0.325, 12);
    const A = trAdvantages(TR_P0);
    [
      [0.125, -0.125],
      [0.1, -0.9],
      [1.6, -0.4],
    ].forEach((row, k) => row.forEach((x, b) => expect(A[k][b]).toBeCloseTo(x, 12)));
    A.forEach((row, k) => expect(row.reduce((s, x, b) => s + TR_P0[k][b] * x, 0)).toBeCloseTo(0, 12));
    expect(trVisits(TR_P0)).toEqual([1, 0.25, 0.25]);
    expect(trC()).toBeCloseTo(12.8, 12);
  });

  it('gives the performance difference exactly: J(new) − J(old) = Σ_s d_new(s) Σ_a π_new(a|s) A_old(s, a)', () => {
    const A = trAdvantages(TR_P0);
    for (const dir of TR_DIRS)
      for (const eta of [0.3, 1, 2]) {
        const { p, gain } = trAt(dir, eta);
        const d = trVisits(p);
        expect(gain).toBeCloseTo(p.reduce((s, ps, k) => s + d[k] * ps.reduce((a, q, b) => a + q * A[k][b], 0), 0), 12);
      }
  });
});

describe('the two directions', () => {
  it('are normalised to uᵀF̄u = 1, the natural one is the advantage minus its mean in every state, and the vanilla one is dπA', () => {
    for (const dir of TR_DIRS) expect(trFisherNorm(trDirection(dir))).toBeCloseTo(1, 12);
    const A = trAdvantages(TR_P0);
    const nat = trDirection('natural');
    const scale = nat[2][0] / (A[2][0] - (A[2][0] + A[2][1]) / 2);
    nat.forEach((row, k) => row.forEach((x, b) => expect(x).toBeCloseTo(scale * (A[k][b] - (A[k][0] + A[k][1]) / 2), 12)));
    const van = trDirection('vanilla');
    const d = trVisits(TR_P0);
    const s2 = van[0][0] / (d[0] * TR_P0[0][0] * A[0][0]);
    van.forEach((row, k) => row.forEach((x, b) => expect(x).toBeCloseTo(s2 * d[k] * TR_P0[k][b] * A[k][b], 12)));
  });

  it('start with all four curves together, and the mean KL is about η²/2 for a small step', () => {
    for (const dir of TR_DIRS) {
      const z = trAt(dir, 0);
      for (const x of [z.gain, z.surr, z.bound, z.clip, z.klMean, z.klMax]) expect(Math.abs(x)).toBeLessThan(1e-12);
      const s = trAt(dir, 0.01);
      expect(s.klMean / 0.00005).toBeGreaterThan(0.99);
      expect(s.klMean / 0.00005).toBeLessThan(1.01);
      expect(Math.abs(s.surr - s.gain) / s.gain).toBeLessThan(0.02);
      expect(Math.abs(s.clip - s.surr)).toBeLessThan(1e-12);
    }
  });

  it('at η = 0.5: the natural direction gains 0.290 against 0.149 for the vanilla one, and the surrogate overestimates both', () => {
    const n = trAt('natural', 0.5);
    expect(n.gain).toBeCloseTo(0.2901, 4);
    expect(n.surr).toBeCloseTo(0.3378, 4);
    expect(n.bound).toBeCloseTo(-10.1478, 4);
    expect(n.clip).toBeCloseTo(0.0596, 4);
    expect(n.klMean).toBeCloseTo(0.1563, 4);
    expect(n.klMax).toBeCloseTo(0.8192, 4);
    const v = trAt('vanilla', 0.5);
    expect(v.gain).toBeCloseTo(0.149, 4);
    expect(v.surr).toBeCloseTo(0.2197, 4);
    expect(v.bound).toBeCloseTo(-2.2578, 4);
    expect(v.clip).toBeCloseTo(0.0623, 4);
    expect(v.klMean).toBeCloseTo(0.127, 4);
    // 普通梯度把力气花在 s₀，自然梯度花在 s₂
    expect(v.p[0][0]).toBeCloseTo(0.747, 3);
    expect(v.p[2][0]).toBeCloseTo(0.501, 3);
    expect(n.p[0][0]).toBeCloseTo(0.585, 3);
    expect(n.p[2][0]).toBeCloseTo(0.797, 3);
  });

  it('the true gain rises and then falls (peaks at η = 0.86 and 0.98) while the surrogate keeps rising; it never turns negative here', () => {
    for (const [dir, peak, top] of [
      ['natural', 0.86, 0.3377],
      ['vanilla', 0.98, 0.1841],
    ] as const) {
      const fine = Array.from({ length: 201 }, (_, i) => i / 100);
      const g = fine.map((e) => trAt(dir, e).gain);
      const i = g.indexOf(Math.max(...g));
      expect(fine[i], dir).toBeCloseTo(peak, 2);
      expect(g[i], dir).toBeCloseTo(top, 4);
      expect(trAt(dir, 2).gain).toBeLessThan(g[i] - 0.01);
      for (let k = 1; k < fine.length; k++) expect(trAt(dir, fine[k]).surr).toBeGreaterThan(trAt(dir, fine[k - 1]).surr);
      for (const e of fine) expect(trAt(dir, e).gain).toBeGreaterThan(-1e-12);
    }
  });

  it('the TRPO bound stays below the true gain at every step, and goes negative almost at once', () => {
    for (const dir of TR_DIRS) {
      for (let i = 0; i <= 200; i++) {
        const q = trAt(dir, i / 100);
        expect(q.bound).toBeLessThanOrEqual(q.gain + 1e-12);
      }
      expect(trAt(dir, 0.05).bound).toBeLessThan(0);
    }
    expect(trAt('vanilla', 0.04).bound).toBeGreaterThan(0);
    expect(trAt('natural', 0.01).bound).toBeGreaterThan(0);
  });

  it('the clip surrogate flattens once the ratios leave [0.8, 1.2] and stays below 0.065', () => {
    for (const dir of TR_DIRS) {
      expect(trAt(dir, 2).clip).toBeLessThan(0.065);
      expect(trAt(dir, 2).clip - trAt(dir, 1).clip).toBeLessThan(0.001);
    }
  });

  it('the step with mean KL = δ = 0.01 is η ≈ 0.14 for both, where the natural direction gains 1.6 times as much and the bound is already negative', () => {
    const n = trEtaForKl('natural');
    const v = trEtaForKl('vanilla');
    expect(n).toBeCloseTo(0.1344, 4);
    expect(v).toBeCloseTo(0.1405, 4);
    expect(trAt('natural', n).klMean).toBeCloseTo(0.01, 9);
    expect(trAt('natural', n).gain).toBeCloseTo(0.0818, 4);
    expect(trAt('vanilla', v).gain).toBeCloseTo(0.0512, 4);
    expect(trAt('natural', n).bound).toBeCloseTo(-0.557, 3);
    expect(trAt('vanilla', v).bound).toBeCloseTo(-0.1121, 4);
  });

  it('KL is zero only for equal distributions', () => {
    expect(trKl([0.5, 0.5], [0.5, 0.5])).toBe(0);
    expect(trKl([0.9, 0.1], [0.5, 0.5])).toBeCloseTo(0.9 * Math.log(1.8) + 0.1 * Math.log(0.2), 12);
  });
});

describe('the plot', () => {
  it('draws every curve inside the chart, and stops the bound where it crosses the lower edge', () => {
    for (const dir of TR_DIRS) {
      const p = trPaths(dir);
      for (const key of ['gain', 'surr', 'clip'] as const) {
        expect(p[key].split('L')).toHaveLength(TR_SAMPLES);
        const ys = p[key].match(/ -?[\d.]+/g)!.map(Number);
        expect(Math.min(...ys), key).toBeGreaterThanOrEqual(TRX.Y_TOP);
        expect(Math.max(...ys), key).toBeLessThanOrEqual(TRX.Y_BOT);
      }
      const ys = p.bound.match(/ -?[\d.]+/g)!.map(Number);
      expect(ys[ys.length - 1]).toBe(trY(TRX.Y_MIN));
      expect(Math.max(...ys)).toBeLessThanOrEqual(TRX.Y_BOT);
    }
    expect(trPaths('natural').bound.split('L').length).toBeLessThan(trPaths('vanilla').bound.split('L').length);
    expect(trX(0)).toBe(TRX.X0);
    expect(trX(TR_ETA.MAX)).toBe(TRX.X1);
    expect(trY(TRX.Y_MAX)).toBe(TRX.Y_TOP);
  });

  it('reads out the initial state (natural, η = 0.5)', () => {
    const html = renderToStaticMarkup(<TrustRegionPlot dir="natural" eta={0.5} />);
    expect(read(html, 'klmean')).toBe('0.1563');
    expect(read(html, 'klmax')).toBe('0.8192');
    expect(read(html, 'gain')).toBe('0.290');
    expect(read(html, 'surr')).toBe('0.338');
    expect(read(html, 'over')).toBe('0.048');
    expect(html).toContain('，比真实提升高 <b data-v="over">');
    expect(read(html, 'bound')).toBe('−10.148');
    expect(read(html, 'clip')).toBe('0.060');
    expect(read(html, 'etad')).toBe('0.134');
    expect(read(html, 'gaind')).toBe('0.082');
    expect(read(html, 'boundd')).toBe('−0.557');
    expect(html).toContain('（C = 12.8，低于纵轴的下限）');
    expect(html).toContain('（η²/2 = 0.1250）');
    expect(html).toContain('data-dir="natural" data-eta="0.50"');
    // 下界在纵轴下限以下时不画当前点
    expect(count(html, /class="trx__ring"/g)).toBe(1);
    expect(count(html, /class="trx__dot"/g)).toBe(2);
    expect(html).toContain(`<circle class="trx__dot" cx="${trX(0.5)}" cy="${trY(trAt('natural', 0.5).gain)}"`);
    expect(html).not.toContain('<!-- -->');
  });

  it('moves with the direction and the step, and marks the bound only when it is off the chart', () => {
    const z = renderToStaticMarkup(<TrustRegionPlot dir="vanilla" eta={0} />);
    expect(read(z, 'gain')).toBe('0.000');
    expect(read(z, 'bound')).toBe('0.000');
    expect(z).not.toContain('低于纵轴的下限');
    expect(count(z, /class="trx__ring"/g)).toBe(2);
    const v = renderToStaticMarkup(<TrustRegionPlot dir="vanilla" eta={0.5} />);
    expect(read(v, 'gain')).toBe('0.149');
    expect(read(v, 'etad')).toBe('0.141');
    expect(read(v, 'gaind')).toBe('0.051');
    const far = renderToStaticMarkup(<TrustRegionPlot dir="natural" eta={2} />);
    expect(read(far, 'gain')).toBe('0.276');
    expect(read(far, 'surr')).toBe('0.499');
    expect(read(far, 'over')).toBe('0.224');
    for (const e of etas) expect(trFmt(trAt('natural', e).gain)).not.toContain('−');
    for (const dir of TR_DIRS) for (let i = 1; i <= 40; i++) expect(trAt(dir, i * 0.05).surr - trAt(dir, i * 0.05).gain).toBeGreaterThan(0);
  });

  it('draws the bars of the new policy with the old one as ticks, and links the curves, the marker and the readouts by key', () => {
    const html = renderToStaticMarkup(<TrustRegionPlot dir="natural" eta={0.5} />);
    expect(count(html, /class="trx__bar"/g)).toBe(6);
    expect(count(html, /class="trx__old"/g)).toBe(6);
    for (const p of ['0.59', '0.41', '0.97', '0.03', '0.80', '0.20']) expect(html).toContain(`>${p}</text>`);
    for (const k of ['gain', 'surr', 'bound', 'clip', 'step']) expect(count(html, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(2);
    expect(count(html, /data-hl="kl"/g)).toBe(1);
    expect(count(html, /class="trx__hit"/g)).toBe(5);
    expect(html).toContain('去 s₂');
    expect(html).toContain('r = 2');
    // 哪组柱、哪条线是哪个：柱是走一步以后的策略、短横线是旧策略；四条曲线各画自己的值；短竖线在平均 KL = δ 的步长上，灰竖线在当前的步长上
    const pt = trAt('natural', 0.5);
    for (const k of [0, 1, 2]) {
      for (const b of [0, 1]) {
        const x = TRX.GROUP_X[k] + (b === 0 ? -TRX.BAR_W - TRX.BAR_GAP / 2 : TRX.BAR_GAP / 2);
        const old = TRX.BAR_Y0 - TR_P0[k][b] * TRX.BAR_H;
        expect(html).toContain(`<rect class="trx__bar" x="${x}" y="${TRX.BAR_Y0 - pt.p[k][b] * TRX.BAR_H}" width="${TRX.BAR_W}" height="${pt.p[k][b] * TRX.BAR_H}"></rect><line class="trx__old" x1="${x - 3}" y1="${old}" x2="${x + TRX.BAR_W + 3}" y2="${old}"></line>`);
      }
    }
    const paths = trPaths('natural');
    for (const k of ['clip', 'bound', 'surr', 'gain'] as const) {
      expect(html, k).toContain(`<g class="trx__${k}" data-hl="${k}"><path class="trx__hit" d="${paths[k]}"></path><path class="trx__curve trx__curve--${k}" d="${paths[k]}"></path>`);
    }
    const xd = trX(trEtaForKl('natural'));
    expect(html).toContain(`<g class="trx__step" data-hl="step"><line class="trx__hit" x1="${xd}" y1="${TRX.Y_BOT - 8}" x2="${xd}" y2="${TRX.Y_BOT}"></line><line class="trx__delta" x1="${xd}"`);
    expect(html).toContain(`<line class="trx__now" x1="${trX(0.5)}" y1="${TRX.Y_TOP}" x2="${trX(0.5)}" y2="${TRX.Y_BOT}"></line>`);
    expect([...html.split('trx__legend')[1].matchAll(/trx__key--(\w+)"[^>]*><\/line><text[^>]*>([^<]*)</g)].map((m) => `${m[1]}:${m[2]}`)).toEqual(['gain:真实提升', 'surr:代理目标 L', 'bound:TRPO 的下界', 'clip:PPO 的 clip 代理']);
    expect(trFmt(-0.0004)).toBe('0.000');
  });
});
