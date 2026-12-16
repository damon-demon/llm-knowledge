import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RewardHackingExplorer, { HackingCurves } from '../../src/components/viz/RewardHackingExplorer';
import { bonKl, bonN, curvePath, gold, peak, RH, RH_BETA, rhX, rhY, zero } from '../../src/lib/reward-hacking';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('gold', () => {
  it('starts at 0, peaks where the derivative is 0 and falls back to 0 at zero()', () => {
    for (const m of ['bon', 'rl'] as const) {
      for (const beta of RH_BETA[m]) {
        const p = peak(m, beta);
        expect(gold(m, 0, beta), m).toBe(0);
        expect(gold(m, p.d, beta), m).toBeCloseTo(p.gold, 12);
        expect(gold(m, p.d * 0.95, beta), m).toBeLessThan(p.gold);
        expect(gold(m, p.d * 1.05, beta), m).toBeLessThan(p.gold);
        expect(gold(m, zero(m, beta), beta), m).toBeCloseTo(0, 9);
      }
    }
  });
  it('a larger proxy RM (smaller β) peaks later and higher, and RL peaks higher than BoN', () => {
    for (const m of ['bon', 'rl'] as const) {
      const pk = RH_BETA[m].map((b) => peak(m, b));
      for (let i = 1; i < pk.length; i++) {
        expect(pk[i].d).toBeGreaterThan(pk[i - 1].d);
        expect(pk[i].gold).toBeGreaterThan(pk[i - 1].gold);
      }
    }
    RH_BETA.bon.forEach((b, i) => expect(peak('rl', RH_BETA.rl[i]).gold).toBeGreaterThan(peak('bon', b).gold));
  });
});

describe('bonKl and bonN', () => {
  it('KL of best-of-n is log n − (n − 1)/n, and bonN inverts it', () => {
    expect(bonKl(1)).toBe(0);
    expect(bonKl(16)).toBeCloseTo(1.8351, 4);
    expect(bonKl(60000)).toBeCloseTo(10.0021, 4);
    for (const n of [2, 43, 1407]) expect(bonN(bonKl(n))).toBeCloseTo(n, 6);
  });
});

describe('geometry', () => {
  it('maps √KL 0–5 and scores −0.5–4 onto the plot, and cuts a curve where it leaves the plot', () => {
    expect([rhX(0), rhX(RH.DMAX)]).toEqual([RH.X0, RH.X1]);
    expect([rhY(RH.YMIN), rhY(RH.YMAX)]).toEqual([RH.Y0, RH.Y1]);
    // BoN、β = 0.5：在 d = (1 + √2) 处掉到 −0.5，之后不再画
    const path = curvePath((d) => gold('bon', d, 0.5));
    expect(path.startsWith(`M${RH.X0},${rhY(0)}`)).toBe(true);
    const [x, y] = path.split(' L').at(-1)!.split(',').map(Number);
    expect(y).toBe(RH.Y0);
    expect(x).toBeCloseTo(rhX(1 + Math.SQRT2), 0);
    // RL、β = 0.5：整条都在范围里，101 个点
    expect(curvePath((d) => gold('rl', d, 0.5)).split(' L')).toHaveLength(101);
  });
});

describe('HackingCurves', () => {
  it('BoN with the medium RM: the peak, the proxy gap and the n that reaches it', () => {
    const html = renderToStaticMarkup(<HackingCurves method="bon" size={2} />);
    expect(read(html, 'form')).toBe('d(1 − 0.30·d)');
    expect([read(html, 'peak-d'), read(html, 'peak-kl'), read(html, 'peak-gold')]).toEqual(['1.67', '2.78', '0.83']);
    expect([read(html, 'proxy'), read(html, 'gap')]).toEqual(['2.00', '1.17']);
    expect(read(html, 'zero')).toBe('3.33');
    expect(read(html, 'n')).toBe('43');
    // 读数向上取整：较大一档（β = 0.25）的峰值 KL 正好是 4，n = 147 只到 3.997，要 148
    expect([0, 1, 2, 3, 4].map((s) => read(renderToStaticMarkup(<HackingCurves method="bon" size={s} />), 'n'))).toEqual(['7', '12', '43', '148', '1408']);
    expect(html).toContain(`<circle class="rhk__dot" cx="${rhX(5 / 3)}" cy="${rhY(1 / 1.2)}" r="3.5"></circle>`);
    for (const [k, n] of [['gold', 2], ['proxy', 2], ['peak', 2], ['kl', 1]] as const) expect(count(html, new RegExp(`data-hl="${k}"`, 'g')), k).toBe(n);
  });
  it('RL with the largest RM peaks at a higher score, falls back only beyond the axis, and has no n', () => {
    const html = renderToStaticMarkup(<HackingCurves method="rl" size={4} />);
    expect(read(html, 'form')).toBe('d(1 − 0.50·log d)');
    expect([read(html, 'peak-d'), read(html, 'peak-kl'), read(html, 'peak-gold')]).toEqual(['2.72', '7.39', '1.36']);
    expect(read(html, 'zero')).toBe('7.39');
    expect(html).toContain('（在横轴之外）以后');
    expect(read(html, 'n')).toBeUndefined();
    expect(count(html, /data-hl="kl"/g)).toBe(0);
  });
});

describe('RewardHackingExplorer', () => {
  it('starts with BoN and the medium RM, with two sliders', () => {
    const html = renderToStaticMarkup(<RewardHackingExplorer />);
    expect(html).toContain('data-method="bon"');
    expect(count(html, /type="range"/g)).toBe(2);
    for (const v of ['BoN', '中等']) expect(html).toContain(`aria-valuetext="${v}"`);
  });
});
