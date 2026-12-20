import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RlExposureExplorer, { RlExposurePlot } from '../../src/components/viz/RlExposureExplorer';
import { blGradient } from '../../src/lib/baseline-advantage';
import {
  EP_CORRECT,
  EP_HALF,
  EP_K,
  EP_LR_INIT,
  EP_LRS,
  EP_MAX_STEPS,
  EP_REFS,
  EP_STEPS,
  EP_STEPS_INIT,
  EP_X_INIT,
  EP_X_MAX,
  EP_X_MIN,
  EPG,
  epCurve,
  epFmtPct,
  epFmtX,
  epgPath,
  epgX,
  epgY,
  epInitialLogits,
  epReadouts,
  epRewards,
  epSoftmax,
  epStep,
  epStepsTo,
  epSuccess,
} from '../../src/lib/rl-exposure';

const render = (x: number, lr: number, steps: number) => renderToStaticMarkup(<RlExposurePlot x={x} lr={lr} steps={steps} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['init', 'half', 'end'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);
const XS = Array.from({ length: EP_X_MAX - EP_X_MIN + 1 }, (_, i) => EP_X_MIN + i);
const R = epRewards();
/** 初始成功率 e^x / (e^x + K − 1) */
const p0 = (x: number) => Math.exp(x) / (Math.exp(x) + EP_K - 1);
/** 连续时间的近似：dp/dt = η·K/(K − 1)·p²(1 − p)²，从 p₀ 积到 1/2 */
const approx = (x: number, lr: number) => ((EP_K - 1) / (lr * EP_K)) * (1 / p0(x) - 1 / (1 - p0(x)) - 2 * Math.log(p0(x) / (1 - p0(x))));

describe('the toy policy', () => {
  it('K = 8 solutions, one of them correct; the exposure is its initial logit and the other logits are 0', () => {
    expect([EP_K, EP_CORRECT]).toEqual([8, 0]);
    expect(R).toEqual([1, 0, 0, 0, 0, 0, 0, 0]);
    expect(epRewards(3, 2)).toEqual([0, 0, 1]);
    expect(epInitialLogits(-2)).toEqual([-2, 0, 0, 0, 0, 0, 0, 0]);
    expect(epInitialLogits(1.5, 4, 3)).toEqual([0, 0, 0, 1.5]);
    expect(() => epInitialLogits(Number.NaN)).toThrow('exposure NaN');
    // softmax 以后：e^x / (e^x + K − 1)，不是 e^x / K（接触度加在 logit 上，不是乘在 softmax 以后的概率上）
    for (const x of XS) expect(epSuccess(epInitialLogits(x), R)).toBeCloseTo(p0(x), 15);
    expect(epSuccess(epInitialLogits(0), R)).toBe(0.125);
    expect(epSuccess(epInitialLogits(-2), R)).toBeCloseTo(0.018966913, 9);
    expect(epSoftmax([0, 0, 0, 0])).toEqual([0.25, 0.25, 0.25, 0.25]);
    // 先减去最大值：logit 很大也不溢出（1000 + ln 3 在 1000 附近只精确到约 1e−13）
    expect(epSoftmax([1000, 1000 + Math.log(3)])[1]).toBeCloseTo(0.75, 12);
  });

  it('one step is z + η∇J with ∇J = Σ_a π(a)R(a)(one-hot − π) = π ⊙ (R − J), the same gradient as baseline-advantage', () => {
    for (const z of [epInitialLogits(-2), epInitialLogits(1), [0.3, -1, 2, 0, 0.5, -0.2, 1.1, 0]]) {
      const pi = epSoftmax(z);
      const J = epSuccess(z, R);
      const g = epStep(z, R, 1).map((v, b) => v - z[b]);
      // z + g − z 和 g 差一个舍入误差，比 2^−52·|z| 小
      const ref = blGradient(pi, R);
      for (let b = 0; b < EP_K; b++) {
        expect(g[b]).toBeCloseTo(pi[b] * (R[b] - J), 14);
        expect(g[b]).toBeCloseTo(ref[b], 14);
      }
      // 各分量加起来是 0：logits 整体加一个常数，softmax 不变
      expect(g.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 14);
      // 学习率乘在梯度上
      const g2 = epStep(z, R, 2).map((v, b) => v - z[b]);
      for (let b = 0; b < EP_K; b++) expect(g2[b]).toBeCloseTo(2 * g[b], 14);
    }
    expect(() => epStep([0, 0], [1, 0], 0)).toThrow('lr = 0');
  });

  it('a solution with probability 0 gets zero gradient and is never learned', () => {
    const z = [Number.NEGATIVE_INFINITY, 0, 0, 0, 0, 0, 0, 0];
    expect(epSuccess(z, R)).toBe(0);
    let w = z;
    for (let t = 0; t < 50; t++) w = epStep(w, R, 4);
    expect(w).toEqual(z);
    expect(epSuccess(w, R)).toBe(0);
  });

  it('the success rate rises every step, the wrong solutions stay tied, and the curve starts at J₀', () => {
    for (const x of [-8, -2, 1]) {
      const c = epCurve(x, 1, 200);
      expect(c).toHaveLength(201);
      expect(c[0]).toBeCloseTo(p0(x), 15);
      for (let t = 1; t <= 200; t++) expect(c[t]).toBeGreaterThan(c[t - 1]);
    }
    let z = epInitialLogits(-3);
    for (let t = 0; t < 30; t++) z = epStep(z, R, 1);
    for (let b = 2; b < EP_K; b++) expect(z[b]).toBe(z[1]);
    expect(epCurve(-2, 1, 0)).toEqual([epSuccess(epInitialLogits(-2), R)]);
    expect(() => epCurve(0, 1, 2.5)).toThrow('steps = 2.5');
  });

  it('steps to 50%: fewer for a higher exposure, about 1/η, close to the continuous estimate, and ≥ the threshold counts', () => {
    expect(XS.map((x) => epStepsTo(x, 1))).toEqual([18281, 6737, 2489, 924, 348, 134, 54, 23, 10, 4]);
    expect(EP_LRS.map((lr) => epStepsTo(-2, lr))).toEqual([210, 106, 54, 28, 15]);
    expect(EP_LRS.map((lr) => epStepsTo(-8, lr))).toEqual([73108, 36556, 18281, 9143, 4574]);
    // 初始概率很小时步数 ≈ (K − 1)/(K·η·J₀)：J₀ 乘上 1/e，步数约乘上 e
    expect(epStepsTo(-8, 1)! * p0(-8)).toBeCloseTo(7 / 8, 2);
    for (const x of [-8, -6, -4, -2]) expect(Math.abs(epStepsTo(x, 1)! / approx(x, 1) - 1)).toBeLessThan(0.05);
    expect(approx(-2, 1).toFixed(1)).toBe('52.1');
    expect([((EP_K - 1) / (EP_K * p0(-2))).toFixed(1), (p0(-2) / p0(-4)).toFixed(1), (epStepsTo(-4, 1)! / epStepsTo(-2, 1)!).toFixed(1)]).toEqual(['46.1', '7.3', '6.4']);
    // 初始成功率正好等于阈值时是第 0 步（不低于阈值就算到了）
    expect(epStepsTo(0, 1, 0.125)).toBe(0);
    expect(epStepsTo(2, 1)).toBe(0);
    expect(epStepsTo(-2, 1, 0.9)).toBe(epCurve(-2, 1, 200).findIndex((p) => p >= 0.9));
    // 到不了的阈值：maxSteps 步以后返回 null
    expect(epStepsTo(0, 1, 1, 100)).toBeNull();
    // 正好在第 maxSteps 步到达也算到了
    expect(epStepsTo(-2, 1, 0.5, 54)).toBe(54);
    expect(epStepsTo(-2, 1, 0.5, 53)).toBeNull();
    expect(EP_MAX_STEPS).toBe(1_000_000);
    expect(EP_HALF).toBe(0.5);
  });
});

describe('the readouts', () => {
  it('percentages: two significant digits below 1%, one decimal up to 99%, two decimals above', () => {
    expect(epFmtPct(0.000047920884)).toBe('0.0048%');
    expect(epFmtPct(0.0026096)).toBe('0.26%');
    expect(epFmtPct(0.018966913)).toBe('1.9%');
    expect(epFmtPct(0.125)).toBe('12.5%');
    expect(epFmtPct(0.9897)).toBe('99.0%');
    expect(epFmtPct(0.99973)).toBe('99.97%');
    expect(() => epFmtPct(1.5)).toThrow('probability 1.5');
    expect([epFmtX(-8), epFmtX(0), epFmtX(1)]).toEqual(['−8', '0', '1']);
  });

  it('at the start and at the ends of each slider (the same strings as mid_training_for_rl.py)', () => {
    expect(readouts(render(-2, 1, 100))).toEqual(['1.9%', '54', '97.9%']);
    expect(epReadouts(-2, 1, 100)).toEqual({ init: '1.9%', half: '54', end: '97.9%' });
    expect(readouts(render(-8, 1, 100))).toEqual(['0.0048%', '18281', '0.0048%']);
    expect(readouts(render(1, 1, 100))).toEqual(['28.0%', '4', '99.04%']);
    expect(readouts(render(-2, 0.25, 100))).toEqual(['1.9%', '210', '3.9%']);
    expect(readouts(render(-2, 4, 100))).toEqual(['1.9%', '15', '99.74%']);
    expect(readouts(render(-2, 1, 20))).toEqual(['1.9%', '54', '3.2%']);
    expect(readouts(render(-2, 1, 800))).toEqual(['1.9%', '54', '99.88%']);
    expect(readouts(render(-4, 1, 400))).toEqual(['0.26%', '348', '98.2%']);
  });
});

describe('the plot', () => {
  it('both axes are linear: steps from 0 to the slider, success from 0 to 1', () => {
    expect(epgX(0, 100)).toBe(EPG.X0);
    expect(epgX(100, 100)).toBe(EPG.X1);
    expect(epgX(50, 100)).toBe((EPG.X0 + EPG.X1) / 2);
    expect(epgY(0)).toBe(EPG.TOP + EPG.PH);
    expect(epgY(1)).toBe(EPG.TOP);
    expect(epgY(0.5)).toBe(EPG.TOP + EPG.PH / 2);
    expect(() => epgX(101, 100)).toThrow('step 101');
    expect(() => epgY(-0.1)).toThrow('probability -0.1');
  });

  it('one point per step; the chosen curve has a hit path on top, the reference curves sit under it', () => {
    const c = epCurve(-2, 1, 100);
    const d = epgPath(c);
    const pts = d.split(' ').map((p) => p.slice(1).split(',').map(Number));
    expect(pts).toHaveLength(101);
    expect(d.split(' ').map((q) => q[0]).join('')).toBe('M' + 'L'.repeat(100));
    expect(pts[0]).toEqual([EPG.X0, epgY(c[0])]);
    expect(pts[100]).toEqual([EPG.X1, epgY(c[100])]);
    const html = render(-2, 1, 100);
    expect(html).toContain(`<g class="epg__curve" data-hl="grad"><path class="epg__line" d="${d}"></path><path class="epg__hit" d="${d}"></path></g>`);
    expect(EP_REFS).toEqual([-6, -4, -2, 0]);
    for (const r of EP_REFS) expect(html).toContain(`<path class="epg__ref" d="${epgPath(epCurve(r, 1, 100))}"></path>`);
    expect(count(html, /<path class="epg__ref"/g)).toBe(4);
    // 参照曲线跟着 η 和步数变
    for (const r of EP_REFS) expect(render(-2, 4, 50)).toContain(`<path class="epg__ref" d="${epgPath(epCurve(r, 4, 50))}"></path>`);
    expect(html.indexOf('epg__refs')).toBeLessThan(html.indexOf('epg__curve'));
    expect(html).not.toContain('<!--');
  });

  it('the 50% line, the dot and the guide where the curve first reaches it, and the dots at both ends', () => {
    const yh = epgY(0.5);
    for (const [x, lr, s] of [
      [-2, 1, 100],
      [0, 0.25, 50],
      [1, 4, 20],
    ] as const) {
      const html = render(x, lr, s);
      const c = epCurve(x, lr, s);
      const h = epStepsTo(x, lr)!;
      expect(html).toContain(`<line class="epg__dash" x1="${EPG.X0}" y1="${yh}" x2="${EPG.X1}" y2="${yh}"></line>`);
      expect(html).toContain(`<circle class="epg__dot epg__dot--half" cx="${epgX(h, s)}" cy="${epgY(c[h])}" r="3" data-hl="half"></circle>`);
      expect(html).toContain(`<line class="epg__guide" x1="${epgX(h, s)}" y1="${epgY(c[h])}" x2="${epgX(h, s)}" y2="${EPG.TOP + EPG.PH}"></line>`);
      expect(html).toContain(`<circle class="epg__dot epg__dot--init" cx="${EPG.X0}" cy="${epgY(c[0])}" r="3" data-hl="init"></circle>`);
      expect(html).toContain(`<circle class="epg__dot epg__dot--end" cx="${EPG.X1}" cy="${epgY(c[s])}" r="3" data-hl="end"></circle>`);
      expect(c[h]).toBeGreaterThanOrEqual(0.5);
      if (h > 0) expect(c[h - 1]).toBeLessThan(0.5);
      expect(html).toContain('成功率到 50% 要 <b data-v="half">' + h + '</b> 步</p>');
    }
    // 到 50% 的步数超出横轴：不画点和竖线，读数照写并说明
    const far = render(-4, 1, 100);
    expect(far).not.toContain('epg__dot--half');
    expect(far).not.toContain('epg__guide');
    expect(far).toContain('成功率到 50% 要 <b data-v="half">348</b> 步，在横轴以外</p>');
    expect(far).toContain('aria-label="接触度 −4、η = 1，初始成功率 0.26%：成功率到 50% 要 348 步，在横轴以外，第 100 步是');
  });

  it('the legends, the ticks and the label say what is drawn', () => {
    const html = render(-2, 1, 100);
    for (const t of ['滑块选的接触度', '接触度 −6、−4、−2、0', '横轴是梯度上升的步数，纵轴是成功率 J']) expect(html).toContain(t);
    for (const t of ['0%', '50%', '100%']) expect(count(html, new RegExp(`class="epg__tick"[^>]*>${t}</text>`, 'g'))).toBe(1);
    for (const t of ['0', '50', '100']) expect(count(html, new RegExp(`class="epg__tick"[^>]*>${t}</text>`, 'g'))).toBe(1);
    expect(render(-2, 1, 20)).toMatch(/class="epg__tick"[^>]*>10<\/text>/);
    expect(html).toContain('aria-label="接触度 −2、η = 1，初始成功率 1.9%：成功率到 50% 要 54 步，第 100 步是 97.9%"');
    expect(html).toContain('<p class="epg__row" data-hl="init">初始成功率 J₀ = π(正确解法)：<b data-v="init">1.9%</b></p>');
    expect(html).toContain('<p class="epg__row" data-hl="end">第 100 步的成功率：<b data-v="end">97.9%</b></p>');
  });

  it('the marks light with their readouts: init, grad, half and end', () => {
    const html = render(-2, 1, 100);
    expect(count(html, /data-hl="init"/g)).toBe(2);
    expect(count(html, /data-hl="grad"/g)).toBe(2);
    expect(count(html, /data-hl="half"/g)).toBe(3);
    expect(count(html, /data-hl="end"/g)).toBe(2);
    expect(count(html, /data-hl="/g)).toBe(9);
    expect(count(render(-4, 1, 100), /data-hl="half"/g)).toBe(2);
  });

  it('every mark stays inside the plot, and the legends and the axis title fit', () => {
    for (const x of XS)
      for (const lr of EP_LRS)
        for (const s of EP_STEPS) {
          const c = epCurve(x, lr, s);
          for (const p of [c[0], c[s]]) {
            expect(epgY(p)).toBeGreaterThanOrEqual(EPG.TOP);
            expect(epgY(p)).toBeLessThanOrEqual(EPG.TOP + EPG.PH);
          }
        }
    expect(22 + textW('滑块选的接触度')).toBeLessThan(150);
    expect(168 + textW('接触度 −6、−4、−2、0')).toBeLessThan(EPG.W - 4);
    // 横轴最右的刻度（800）以 X1 为中心，右边要放得下它的一半
    expect(EPG.X1 + textW(String(EP_STEPS[EP_STEPS.length - 1])) / 2).toBeLessThan(EPG.W - 4);
    expect(EPG.X1 - textW('横轴是梯度上升的步数，纵轴是成功率 J') * 0.9).toBeGreaterThan(EPG.X0);
    expect(EPG.TOP + EPG.PH + 25).toBeLessThan(EPG.H);
  });

  it('the explorable starts at exposure −2, η = 1 and 100 steps, with three sliders and a note that says 示意', () => {
    expect([EP_X_MIN, EP_X_MAX, EP_X_INIT]).toEqual([-8, 1, -2]);
    expect(EP_LRS).toEqual([0.25, 0.5, 1, 2, 4]);
    expect(EP_LRS[EP_LR_INIT]).toBe(1);
    expect(EP_STEPS).toEqual([20, 50, 100, 200, 400, 800]);
    expect(EP_STEPS[EP_STEPS_INIT]).toBe(100);
    const html = renderToStaticMarkup(<RlExposureExplorer />);
    expect(html).toContain('data-x="-2" data-lr="1" data-steps="100"');
    for (const t of ['mid-training 接触度', '学习率 η', '步数（横轴画到第几步）']) expect(html).toContain(t);
    expect(html).toContain('aria-valuetext="−2"');
    expect(html).toContain('还没升起来的贴着横轴。示意：');
  });
});
