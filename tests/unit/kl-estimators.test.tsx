import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import KlEstimatorExplorer, { KlCurves } from '../../src/components/viz/KlEstimatorExplorer';
import { curvePath, kcX, kcY, KL_FN, KL_KEYS, KL_P, klFmt, klStats, logRatios, refDist } from '../../src/lib/kl-estimators';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const S_GRID = Array.from({ length: 36 }, (_, i) => -1.5 + i / 10);

describe('the three estimators', () => {
  it('k2 and k3 are never negative, k1 is negative whenever π_ref > π_θ, and k3 − k2 ≈ x³/6 near 0', () => {
    for (let i = 0; i <= 45; i++) {
      const x = -2.5 + i / 10;
      expect(KL_FN.k2(x)).toBeGreaterThanOrEqual(0);
      expect(KL_FN.k3(x)).toBeGreaterThanOrEqual(0);
      if (x > 1e-9) expect(KL_FN.k1(x)).toBeLessThan(0);
    }
    for (const x of [-0.1, 0.1]) expect(KL_FN.k3(x) - KL_FN.k2(x)).toBeCloseTo(x ** 3 / 6, 5);
  });
  it('the reference distribution sums to 1 and E_π_θ[π_ref/π_θ] = 1', () => {
    for (const s of S_GRID) {
      expect(refDist(s).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
      expect(logRatios(s).reduce((a, x, i) => a + KL_P[i] * Math.exp(x), 0)).toBeCloseTo(1, 12);
    }
  });
});

describe('klStats', () => {
  it('k1 and k3 are unbiased for KL[π_θ‖π_ref] at every s; k2 is not', () => {
    for (const s of S_GRID) {
      const st = klStats(s);
      expect(st.est.k1.mean).toBeCloseTo(st.kl, 12);
      expect(st.est.k3.mean).toBeCloseTo(st.kl, 12);
    }
    expect(klStats(2).est.k2.bias).toBeCloseTo(0.507417, 5);
    expect(klStats(0.2).est.k2.bias).toBeCloseTo(-0.000271, 6); // 也可能偏小
  });
  it('matches the numbers on the page at s = 1, 2 and −1.5', () => {
    const one = klStats(1);
    expect(one.kl).toBeCloseTo(0.278164, 5);
    expect(one.fkl).toBeCloseTo(0.285194, 5);
    expect(one.est.k1.std).toBeCloseTo(0.708872, 5);
    expect(one.est.k2.mean).toBeCloseTo(0.289938, 5);
    expect(one.est.k2.std).toBeCloseTo(0.17611, 5);
    expect(one.est.k3.std).toBeCloseTo(0.215459, 5);
    const two = klStats(2);
    expect(two.kl).toBeCloseTo(1.069534, 5);
    expect(two.fkl).toBeCloseTo(0.876327, 5);
    expect(two.est.k2.std).toBeCloseTo(1.055522, 5);
    expect(two.est.k3.std).toBeCloseTo(0.674011, 5);
    const neg = klStats(-1.5);
    expect(neg.est.k2.mean).toBeCloseTo(0.648936, 5);
    expect(neg.est.k3.std).toBeCloseTo(0.480476, 5);
  });
  it('the spread of k1 grows linearly with |s|; at s = 0 everything is 0', () => {
    expect(klStats(2).est.k1.std).toBeCloseTo(2 * klStats(1).est.k1.std, 10);
    expect(klStats(-1).est.k1.std).toBeCloseTo(klStats(1).est.k1.std, 10);
    const zero = klStats(0);
    expect(zero.kl).toBeCloseTo(0, 12);
    for (const k of KL_KEYS) expect(zero.est[k].std).toBeCloseTo(0, 12);
  });
  it('klFmt keeps three decimals, uses − and never prints −0.000', () => {
    expect(klFmt(0.2899)).toBe('0.290');
    expect(klFmt(-0.0002)).toBe('0.000');
    expect(klFmt(-1.5, 1)).toBe('−1.5');
    expect(klFmt(0.0117, 3, true)).toBe('+0.012');
    expect(klFmt(0, 3, true)).toBe('0.000');
  });
});

describe('geometry', () => {
  it('maps x ∈ [−2.5, 2] and y ∈ [−2, 4.5] onto the plot, and draws each curve from end to end', () => {
    expect([kcX(-2.5), kcX(0), kcX(2)]).toEqual([34, 185.11, 306]);
    expect([kcY(4.5), kcY(0), kcY(-2)]).toEqual([26, 129.85, 176]);
    expect(() => kcY(4.6)).toThrow('outside');
    expect(curvePath('k1')).toMatch(/^M34,72\.15 L/);
    expect(curvePath('k1').endsWith('L306,176')).toBe(true);
    expect(curvePath('k2')).toMatch(/^M34,57\.73 L/);
    expect(curvePath('k3')).toMatch(/^M34,93\.34 L/);
    expect(curvePath('k3').endsWith('L306,28.56')).toBe(true);
    expect(count(curvePath('k2'), /L/g)).toBe(90);
  });
});

describe('KlCurves', () => {
  it('s = 1: three curves with four token dots each, the true KL line and the readouts', () => {
    const html = renderToStaticMarkup(<KlCurves s={1} />);
    expect(html).toContain('data-s="1.0"');
    expect(count(html, /class="klx__est klx__est--k\d" data-hl="k\d"/g)).toBe(3);
    expect(count(html, /class="klx__dot"/g)).toBe(12);
    expect(count(html, /<path class="klx__curve"/g)).toBe(3);
    expect(html).toContain(`y1="${kcY(klStats(1).kl)}"`);
    expect(count(html, /class="klx__row" data-klx="k\d" data-hl="k\d"/g)).toBe(3);
    expect([read(html, 'kl'), read(html, 'fkl')]).toEqual(['0.278', '0.285']);
    expect([read(html, 'k1-mean'), read(html, 'k1-bias'), read(html, 'k1-std')]).toEqual(['0.278', '0.000', '0.709']);
    expect([read(html, 'k2-mean'), read(html, 'k2-bias'), read(html, 'k2-std')]).toEqual(['0.290', '+0.012', '0.176']);
    expect([read(html, 'k3-mean'), read(html, 'k3-bias'), read(html, 'k3-std')]).toEqual(['0.278', '0.000', '0.215']);
    // 第 4 个 token（x 最大）在 k1 上落到 0 以下
    const x3 = logRatios(1)[3];
    expect(html).toContain(`cx="${kcX(x3)}" cy="${kcY(-x3)}"`);
    expect(kcY(-x3)).toBeGreaterThan(kcY(0));
  });
  it('s = 2: k2 overshoots the true KL, k3 has the smallest spread', () => {
    const html = renderToStaticMarkup(<KlCurves s={2} />);
    expect([read(html, 'kl'), read(html, 'fkl')]).toEqual(['1.070', '0.876']);
    expect([read(html, 'k2-mean'), read(html, 'k2-bias'), read(html, 'k2-std')]).toEqual(['1.577', '+0.507', '1.056']);
    expect([read(html, 'k1-std'), read(html, 'k3-std')]).toEqual(['1.418', '0.674']);
  });
  it('s = 0: the two distributions are equal, every dot sits at the origin', () => {
    const html = renderToStaticMarkup(<KlCurves s={0} />);
    expect(read(html, 'kl')).toBe('0.000');
    expect(count(html, new RegExp(`cx="${kcX(0)}" cy="${kcY(0)}"`, 'g'))).toBe(12);
  });
});

describe('KlEstimatorExplorer', () => {
  it('starts at s = 1.0 with one slider', () => {
    const html = renderToStaticMarkup(<KlEstimatorExplorer />);
    expect(html).toContain('data-s="1.0"');
    expect(count(html, /type="range"/g)).toBe(1);
    expect(html).toContain('aria-valuetext="1.0"');
  });
});
