import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { PG_STEP_DEFS, PolicyGradientFigure } from '../../src/components/viz/PolicyGradientStepper';
import {
  PG,
  PG_ANSWERS,
  PG_P1,
  PG_P2,
  PG_SAMPLES,
  pgBar,
  pgExact,
  pgFmt,
  pgInitLogits,
  pgLogProb,
  pgObjective,
  pgObjectiveKl,
  pgPanel,
  pgPerToken,
  pgProb,
  pgReinforce,
  pgReward,
  pgRowY,
  pgScore,
  pgSft,
  pgSurrogate,
  pgTokenRewards,
  pgVariance,
  pgVec,
  type PgGrad,
} from '../../src/lib/policy-gradient';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const th = pgInitLogits();
const r3 = (v: number[]) => v.map((x) => +x.toFixed(3));
const flat = (g: PgGrad) => [...g.z1, ...g.z2.flat()];
/** 第 k 个参数（0–2 是 z₁，3–11 是 z₂ 按行）加上 h */
function bump(g: PgGrad, k: number, h: number): PgGrad {
  const z1 = [...g.z1];
  const z2 = g.z2.map((row) => [...row]);
  if (k < 3) z1[k] += h;
  else z2[Math.floor((k - 3) / 3)][(k - 3) % 3] += h;
  return { z1, z2 };
}
/** 中心差分 */
const fd = (f: (g: PgGrad) => number) => Array.from({ length: 12 }, (_, k) => (f(bump(th, k, 1e-6)) - f(bump(th, k, -1e-6))) / 2e-6);
/** 按 π 精确平均一个单条样本的估计 */
const expect9 = (est: (y: string) => PgGrad) =>
  PG_ANSWERS.reduce((t, y) => t.map((v, k) => v + pgProb(th, y) * flat(est(y))[k]), new Array(12).fill(0));

describe('the toy policy', () => {
  it('the logits are log probabilities, the 9 answers add up to one, and J = 0.49', () => {
    expect(PG_ANSWERS).toEqual(['AA', 'AB', 'AC', 'BA', 'BB', 'BC', 'CA', 'CB', 'CC']);
    expect(PG_ANSWERS.reduce((t, y) => t + pgProb(th, y), 0)).toBeCloseTo(1, 12);
    expect(pgProb(th, 'AA')).toBeCloseTo(PG_P1[0] * PG_P2[0][0], 12);
    expect(pgProb(th, 'CB')).toBeCloseTo(0.02, 12);
    expect(pgObjective(th)).toBeCloseTo(0.49, 12);
    expect(PG_ANSWERS.filter((y) => pgReward(y) === 1)).toEqual(['AB', 'BA', 'BC', 'CA', 'CC']);
  });

  it('the score is one-hot minus the probabilities, token by token, and has mean zero under π', () => {
    const s = pgScore(th, 'BA');
    expect(s.z1.map((v) => +v.toFixed(12))).toEqual([-0.5, 0.7, -0.2]);
    expect(s.z2[1].map((v) => +v.toFixed(12))).toEqual([0.5, -0.3, -0.2]);
    expect(s.z2[0]).toEqual([0, 0, 0]);
    expect(s.z2[2]).toEqual([0, 0, 0]);
    for (const v of expect9((y) => pgScore(th, y))) expect(Math.abs(v)).toBeLessThan(1e-12);
  });

  it('the exact gradient equals finite differences of J on all 12 logits, and P1 times (V − J) on z1', () => {
    const g = flat(pgExact(th));
    const num = fd((x) => pgObjective(x));
    g.forEach((v, k) => expect(v, `logit ${k}`).toBeCloseTo(num[k], 8));
    expect(r3(pgExact(th).z1)).toEqual([-0.145, 0.063, 0.082]);
    // 第 1 个 token 是 A、B、C 以后的期望 reward 是 0.2、0.7、0.9
    expect(pgExact(th).z1[2]).toBeCloseTo(0.2 * (0.9 - 0.49), 12);
    expect(r3(pgExact(th).z2[0])).toEqual([-0.06, 0.08, -0.02]);
  });
});

describe('the estimators', () => {
  it('REINFORCE on the 4 fixed samples, and its average over π is the exact gradient, with or without a constant added to R', () => {
    expect(r3(pgReinforce(th, PG_SAMPLES).z1)).toEqual([-0.25, 0.1, 0.15]);
    expect(r3(pgReinforce(th, PG_SAMPLES, 1).z1)).toEqual([-0.25, 0.05, 0.2]);
    const exact = flat(pgExact(th));
    for (const shift of [0, 1, -0.4]) {
      const m = expect9((y) => pgReinforce(th, [y], shift));
      m.forEach((v, k) => expect(v, `shift ${shift}, logit ${k}`).toBeCloseTo(exact[k], 12));
    }
  });

  it('with a per-token KL penalty, reward-to-go and the full return have the same mean, the gradient of J_β, and 0.755 against 0.732 variance', () => {
    expect(pgObjectiveKl(th)).toBeCloseTo(0.388, 3);
    const num = fd((x) => pgObjectiveKl(x));
    const full = pgVariance(th, (y) => pgPerToken(th, y, false));
    const rtg = pgVariance(th, (y) => pgPerToken(th, y, true));
    rtg.mean.forEach((v, k) => expect(v, `logit ${k}`).toBeCloseTo(num[k], 7));
    full.mean.forEach((v, k) => expect(v, `logit ${k}`).toBeCloseTo(num[k], 7));
    expect(full.variance.toFixed(3)).toBe('0.755');
    expect(rtg.variance.toFixed(3)).toBe('0.732');
    // z₁ 的部分两种做法一样：第 1 个 token 乘的都是 r₁ + r₂
    expect(pgPerToken(th, 'BA', true).z1).toEqual(pgPerToken(th, 'BA', false).z1);
    expect(pgTokenRewards(th, 'AA')[0].toFixed(4)).toBe('-0.2027');
  });

  it('with the outcome reward only, reward-to-go is the full return', () => {
    for (const y of PG_ANSWERS) expect(pgPerToken(th, y, true, 0)).toEqual(pgPerToken(th, y, false, 0));
    expect(pgVariance(th, (y) => pgPerToken(th, y, true, 0)).variance.toFixed(4)).toBe('0.6319');
  });

  it('the surrogate loss is 1.004 (2.885 with R + 1), and its gradient with R held fixed is minus the REINFORCE estimate', () => {
    expect(pgSurrogate(th, PG_SAMPLES).toFixed(3)).toBe('1.004');
    expect(pgSurrogate(th, PG_SAMPLES, 1).toFixed(3)).toBe('2.885');
    for (const shift of [0, 1]) {
      const num = fd((x) => pgSurrogate(x, PG_SAMPLES, shift));
      flat(pgReinforce(th, PG_SAMPLES, shift)).forEach((v, k) => expect(-v, `shift ${shift}, logit ${k}`).toBeCloseTo(num[k], 8));
    }
  });

  it('SFT on the correct samples is the estimate over Ĵ = 0.5, and the grey bars of step 6 are ∇J / J', () => {
    const sft = flat(pgSft(th, PG_SAMPLES));
    flat(pgReinforce(th, PG_SAMPLES)).forEach((v, k) => expect(sft[k]).toBeCloseTo(v / 0.5, 12));
    expect(r3(pgSft(th, PG_SAMPLES).z1)).toEqual([-0.5, 0.2, 0.3]);
    expect(flat(pgSft(th, ['AA', 'AC']))).toEqual(new Array(12).fill(0)); // 一条都不对就不更新，不是 NaN
    expect(r3(pgPanel(5).exact)).toEqual([-0.296, 0.129, 0.167]);
  });
});

describe('the figure', () => {
  it('the bars of each step', () => {
    expect(pgPanel(0).est).toBeNull();
    expect(pgPanel(1).est).toBeNull();
    expect(r3(pgPanel(2).est!)).toEqual([-0.25, 0.1, 0.15]);
    expect(r3(pgPanel(3).exact)).toEqual([-0.232, 0.099, 0.133]);
    expect(r3(pgPanel(3).est!)).toEqual([-0.282, 0.11, 0.172]);
    expect(r3(pgPanel(4).est!)).toEqual([-0.25, 0.05, 0.2]);
    expect(r3(pgPanel(5).est!)).toEqual([-0.5, 0.2, 0.3]);
  });

  it('bars grow up from the zero line when positive and down when negative, and every bar and row stays on the board', () => {
    expect(pgBar(0.25)).toEqual({ y: PG.ZERO_Y - 30, h: 30 });
    expect(pgBar(-0.5)).toEqual({ y: PG.ZERO_Y, h: 60 });
    for (let s = 0; s < 6; s++) {
      const { exact, est } = pgPanel(s);
      for (const v of [...exact, ...(est ?? [])]) {
        const b = pgBar(v);
        expect(b.y).toBeGreaterThan(20);
        expect(b.y + b.h).toBeLessThan(158);
      }
    }
    expect(pgRowY(8) + 4).toBeLessThan(PG.H);
  });

  it('numbers use a true minus sign and round tiny values to 0', () => {
    expect(pgFmt(-0.145)).toBe('−0.145');
    expect(pgFmt(1e-17)).toBe('0');
    expect(pgFmt(-0.0004)).toBe('0');
    expect(pgFmt(0.3, 1)).toBe('0.3');
    expect(pgVec([0.5, -0.3, -0.2], 1)).toBe('(0.5, −0.3, −0.2)');
  });

  it('renders six steps, the readouts of each, and no stray comment nodes', () => {
    expect(PG_STEP_DEFS).toHaveLength(6);
    const want: Record<string, string>[] = [
      { J: '0.490', exact: '(−0.145, 0.063, 0.082)' },
      { mean0: '(0, 0, 0)', exact: '(−0.145, 0.063, 0.082)' },
      { est: '(−0.250, 0.100, 0.150)', exact: '(−0.145, 0.063, 0.082)' },
      { Jb: '0.388', exact: '(−0.232, 0.099, 0.133)', full: '0.755', rtg: '0.732' },
      { L: '1.004', L1: '2.885', est1: '(−0.250, 0.050, 0.200)' },
      { sft: '(−0.500, 0.200, 0.300)', phat: '0.5', glog: '(−0.296, 0.129, 0.167)' },
    ];
    for (let s = 0; s < 6; s++) {
      const html = renderToStaticMarkup(<PolicyGradientFigure step={s} />);
      expect(html, `step ${s}`).not.toContain('<!-- -->');
      expect(html).toContain(`data-step="${s}"`);
      expect(count(html, /class="pgs__row[ "]/g)).toBe(9);
      expect(count(html, /pgs__bar--exact/g)).toBe(3);
      expect(count(html, /pgs__bar--est/g)).toBe(s >= 2 ? 3 : 0);
      // 灰色的柱子画精确值，主色的柱子画这一步的估计，不能对调
      const bar = (kind: 'exact' | 'est', k: number, v: number) =>
        `<rect class="pgs__bar pgs__bar--${kind}" data-k="${k}" x="${kind === 'exact' ? PG.BAR_CX[k] - PG.BAR_W - 1 : PG.BAR_CX[k] + 1}" y="${pgBar(v).y}" width="${PG.BAR_W}" height="${pgBar(v).h}"`;
      const panel = pgPanel(s);
      panel.exact.forEach((v, k) => expect(html, `step ${s} exact ${k}`).toContain(bar('exact', k, v)));
      panel.est?.forEach((v, k) => expect(html, `step ${s} est ${k}`).toContain(bar('est', k, v)));
      for (const [k, v] of Object.entries(want[s])) expect(html, `step ${s} ${k}`).toContain(`data-v="${k}">${v}</b>`);
    }
  });

  it('marks the 4 samples from step 3 on, and gives each step its own linked rows and bars', () => {
    const rows = (s: number, key: string) => count(renderToStaticMarkup(<PolicyGradientFigure step={s} />), new RegExp(`<g class="pgs__row[^"]*" data-y="[A-C]{2}" data-hl="${key}"`, 'g'));
    const html = (s: number) => renderToStaticMarkup(<PolicyGradientFigure step={s} />);
    expect(count(html(1), /pgs__row--sample/g)).toBe(0);
    for (const s of [2, 3, 4, 5]) expect(count(html(s), /pgs__row--sample/g), `step ${s}`).toBe(4);
    expect(rows(1, 'score')).toBe(9);
    expect(rows(2, 'est')).toBe(4);
    expect(rows(3, 'rtg')).toBe(9);
    expect(rows(4, 'loss')).toBe(4);
    expect(rows(5, 'sft')).toBe(2);
    expect(html(5)).toContain('data-y="BA" data-hl="sft"');
    expect(html(5)).toContain('data-y="CC" data-hl="sft"');
    expect(html(3)).toContain('<g class="pgs__est" data-hl="rtg">');
    expect(html(4)).toContain('<g class="pgs__est" data-hl="est">');
    expect(html(5)).toContain('<g class="pgs__est" data-hl="sft">');
    expect(html(0)).not.toContain('data-hl="score"');
    // 第 ④ 步的一列是第 1 个 token 的 KL 惩罚 r₁：A 开头 −0.20、B 开头 0.05、C 开头 0.26
    expect(html(3)).toContain('<text class="pgs__c" x="96" y="26">−0.20</text>');
    expect(html(3)).toContain('<text class="pgs__c" x="96" y="146">0.26</text>');
    // 第 ⑤ 步的一列是样本的 log π，不是样本的那几行空着
    expect(html(4)).toContain('>−2.303</text>');
    expect(count(html(4), /<text class="pgs__c" x="96" y="\d+"><\/text>/g)).toBe(5);
  });

  it('the log probabilities of the samples', () => {
    expect(PG_SAMPLES.map((y) => pgLogProb(th, y).toFixed(3))).toEqual(['-1.204', '-1.897', '-2.120', '-2.303']);
  });
});
