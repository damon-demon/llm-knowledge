import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import DoremiStepper, { DRM_STEPS, DoremiFigure } from '../../src/components/viz/DoremiStepper';
import { DRM_C, DRM_DOMAINS, DRM_ETA, DRM_EXCESS, DRX, drmClip, drmFmt, drmFmtLoss, drmLambda, drmRun, drmSmooth, drmUpdate, drxBar, drxCellX, drxRowY } from '../../src/lib/doremi';

const f3 = (w: readonly number[]) => w.map(drmFmt);
const render = (step: number) => renderToStaticMarkup(<DoremiFigure step={step} />);
const count = (html: string, s: string) => html.split(s).length - 1;

describe('the DoReMi update', () => {
  it('clips each token at 0 before averaging over the domain', () => {
    expect(drmClip([0.8, -0.2, 0.4, 0.2])).toEqual([0.8, 0, 0.4, 0.2]);
    expect(DRM_EXCESS[0].map(drmLambda).map(drmFmt)).toEqual(['0.350', '0.700', '0.075']);
    // 先平均再截断是另一个数：网页 0.300、数学 0（平均是 −0.050）
    const meanThenClip = DRM_EXCESS[0].map((e) => Math.max(e.reduce((a, b) => a + b, 0) / e.length, 0));
    expect(meanThenClip.map(drmFmt)).toEqual(['0.300', '0.600', '0.000']);
    expect(() => drmLambda([])).toThrow('a domain needs at least one token');
    // 页面「手撕」里的例子：(1, −1) 截断成 (1, 0)，λ = 0.5，两个领域的新权重 e^0.5/(e^0.5 + 1) = 0.622
    expect(drmUpdate([0.5, 0.5], [drmLambda([1, -1]), drmLambda([0, 0])], 1)[0].toFixed(3)).toBe('0.622');
  });

  it('multiplies by exp(ηλ), renormalises, and η = 0 leaves the weights alone', () => {
    const w = [0.5, 0.3, 0.2];
    const a = drmUpdate(w, [0.35, 0.7, 0.075], 1);
    expect(a.reduce((p, q) => p + q, 0)).toBeCloseTo(1, 12);
    expect(a[1] / a[0]).toBeCloseTo((0.3 * Math.exp(0.7)) / (0.5 * Math.exp(0.35)), 12);
    expect(a[2] / a[0]).toBeCloseTo((0.2 * Math.exp(0.075)) / (0.5 * Math.exp(0.35)), 12);
    // η 加倍，指数加倍
    const b = drmUpdate(w, [0.35, 0.7, 0.075], 2);
    expect(b[1] / b[0]).toBeCloseTo((0.3 * Math.exp(1.4)) / (0.5 * Math.exp(0.7)), 12);
    expect(drmUpdate(w, [0.35, 0.7, 0.075], 0).map((x) => x.toFixed(12))).toEqual(w.map((x) => x.toFixed(12)));
    expect(() => drmUpdate(w, [0.1, 0.2], 1)).toThrow('2 excess losses for 3 domains');
    expect(() => drmUpdate([0.5, 0.6, -0.1], [0, 0, 0], 1)).toThrow('must be non-negative');
    expect(() => drmUpdate([0.5, 0.3, 0.3], [0, 0, 0], 1)).toThrow('sum to');
  });

  it('mixes with the uniform distribution by c', () => {
    expect(drmSmooth([0.7, 0.2, 0.1], 0)).toEqual([0.7, 0.2, 0.1]);
    expect(f3(drmSmooth([0.7, 0.2, 0.1], 1))).toEqual(['0.333', '0.333', '0.333']);
    expect(f3(drmSmooth([0.7, 0.2, 0.1], 0.1))).toEqual(['0.663', '0.213', '0.123']);
    expect(f3(drmSmooth([0.5, 0.5], 0.5))).toEqual(['0.500', '0.500']);
    expect(() => drmSmooth([0.5, 0.5], 1.5)).toThrow('c = 1.5 must be in [0, 1]');
    expect(() => drmSmooth([0.5, 0.5], -0.1)).toThrow('c = -0.1 must be in [0, 1]');
  });

  it('three rounds from uniform weights, and the output is their average, not the last round', () => {
    expect([DRM_ETA, DRM_C, DRM_DOMAINS.length, DRM_EXCESS.length]).toEqual([1, 0.1, 3, 3]);
    const run = drmRun(DRM_EXCESS, DRM_ETA, DRM_C);
    expect(run.rounds.map((r) => f3(r.lam))).toEqual([
      ['0.350', '0.700', '0.075'],
      ['0.275', '0.300', '0.100'],
      ['0.200', '0.150', '0.050'],
    ]);
    expect(f3(run.rounds[0].upd)).toEqual(['0.315', '0.446', '0.239']);
    // 页面「推导」里代入第一轮的中间数：exp(λ) 和它们的总和
    const ex = run.rounds[0].lam.map(Math.exp);
    expect([f3(ex), ex.reduce((p, q) => p + q, 0).toFixed(3)]).toEqual([['1.419', '2.014', '1.078'], '4.511']);
    expect(run.rounds.map((r) => f3(r.w))).toEqual([
      ['0.316', '0.435', '0.248'],
      ['0.327', '0.447', '0.227'],
      ['0.344', '0.437', '0.219'],
    ]);
    expect(f3(run.mean)).toEqual(['0.329', '0.440', '0.231']);
    expect(run.mean.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    // 论文 v4 的 c = 10⁻³：混合几乎看不出来；c = 0 时同样的数
    expect(f3(drmRun(DRM_EXCESS, DRM_ETA, 1e-3).mean)).toEqual(['0.326', '0.463', '0.211']);
    expect(f3(drmRun(DRM_EXCESS, DRM_ETA, 0).mean)).toEqual(['0.326', '0.463', '0.211']);
    // η 用到了：η = 0.5 时第一轮更新后的权重和三轮的平均（和 data_mixing.py 的 doremi_figure(eta=0.5) 一样）
    const half = drmRun(DRM_EXCESS, 0.5, DRM_C);
    expect(f3(half.rounds[0].upd)).toEqual(['0.327', '0.389', '0.285']);
    expect(f3(half.mean)).toEqual(['0.335', '0.386', '0.279']);
    // 超额 loss 给几轮就跑几轮
    const two = drmRun(DRM_EXCESS.slice(0, 2), DRM_ETA, DRM_C);
    expect(two.rounds.length).toBe(2);
    expect(f3(two.mean)).toEqual(['0.322', '0.441', '0.237']);
    // 第二轮从第一轮的权重开始，不是从均匀的开始
    expect(f3(drmSmooth(drmUpdate(run.rounds[0].w, run.rounds[1].lam, DRM_ETA), DRM_C))).toEqual(f3(run.rounds[1].w));
    expect(() => drmRun([], 1, 0.1)).toThrow('at least one round');
  });

  it('formats and geometry, with a guard on every edge', () => {
    expect([drmFmtLoss(-0.2), drmFmtLoss(0), drmFmtLoss(1.2)]).toEqual(['−0.2', '0.0', '1.2']);
    expect([drxRowY(0), drxRowY(2)]).toEqual([DRX.TOP, DRX.TOP + 2 * DRX.ROW]);
    expect([drxCellX(0), drxCellX(3)]).toEqual([48, 150]);
    expect([drxBar(0), drxBar(0.5), drxBar(1 / 3)]).toEqual([0, 84, 56]);
    expect(() => drxRowY(3)).toThrow('row 3 out of range');
    expect(() => drxCellX(4)).toThrow('cell 4 out of range');
    expect(() => drxBar(0.51)).toThrow('does not fit the bar');
    expect(() => render(5)).toThrow('step 5 out of range');
    // 最后一格和 λ 不重叠，最长的条不出画板
    expect(drxCellX(3) + DRX.CELL_W).toBeLessThan(DRX.LAM_X);
    expect(DRX.BAR_X + DRX.BAR_MAX).toBeLessThanOrEqual(DRX.W - 4);
  });
});

describe('the figure', () => {
  it('step 1 shows the raw differences, the negative ones marked, and no λ or bars', () => {
    const html = render(0);
    expect(html).toContain('data-step="0"');
    expect(count(html, '<rect class="drx__cell')).toBe(12);
    expect(count(html, 'drx__cell--neg')).toBe(4);
    expect(count(html, 'drx__cell--clip')).toBe(0);
    const vals = [...html.matchAll(/<text class="drx__v"[^>]*>([^<]*)<\/text>/g)].map((m) => m[1]);
    expect(vals).toEqual(['0.8', '−0.2', '0.4', '0.2', '1.2', '0.6', '−0.4', '1.0', '0.1', '−0.3', '0.2', '−0.2']);
    expect(count(html, 'class="drx__lam"')).toBe(0);
    expect(count(html, 'class="drx__fill"')).toBe(0);
    expect(count(html, 'data-hl="excess"')).toBe(3);
    expect(count(html, 'data-hl="lam"')).toBe(0);
    expect(html).toContain('每个 token 的 ℓ_θ − ℓ_ref');
    const names = [...html.matchAll(/<text class="drx__name"[^>]*>([^<]*)<\/text>/g)].map((m) => m[1]);
    expect(names).toEqual(['网页', '代码', '数学']);
  });

  it('step 2 clips the four negative cells to 0 and shows λ', () => {
    const html = render(1);
    expect(count(html, 'drx__cell--clip')).toBe(4);
    const vals = [...html.matchAll(/<text class="drx__v"[^>]*>([^<]*)<\/text>/g)].map((m) => m[1]);
    expect(vals).toEqual(['0.8', '0.0', '0.4', '0.2', '1.2', '0.6', '0.0', '1.0', '0.1', '0.0', '0.2', '0.0']);
    const lam = [...html.matchAll(/<text class="drx__lam"[^>]*>([^<]*)<\/text>/g)].map((m) => m[1]);
    expect(lam).toEqual(['0.350', '0.700', '0.075']);
    expect(count(html, 'data-hl="lam"')).toBe(7); // 三组格子、三个 λ、一行读数
    expect(count(html, 'data-hl="excess"')).toBe(0);
    expect(html).toContain('截断到 0 以后');
  });

  it('steps 3–5 draw the updated, the smoothed and the averaged weights as bars', () => {
    const widths = (html: string) => [...html.matchAll(/<rect class="drx__fill"[^>]*width="([^"]+)"/g)].map((m) => Number(m[1]));
    const run = drmRun(DRM_EXCESS, DRM_ETA, DRM_C);
    const h2 = render(2);
    expect(widths(h2)).toEqual(run.rounds[0].upd.map(drxBar));
    expect(count(h2, 'class="drx__prev"')).toBe(3);
    expect(count(h2, 'data-hl="upd"')).toBe(4);
    const h3 = render(3);
    expect(widths(h3)).toEqual(run.rounds[0].w.map(drxBar));
    expect(count(h3, 'class="drx__prev"')).toBe(0);
    expect(count(h3, 'data-hl="smooth"')).toBe(4);
    expect(count(h3, 'data-hl="upd"')).toBe(1);
    const h4 = render(4);
    expect(widths(h4)).toEqual(run.mean.map(drxBar));
    expect(count(h4, 'class="drx__tick"')).toBe(9);
    const ticks = [...h4.matchAll(/<line class="drx__tick" x1="([^"]+)"/g)].map((m) => Number(m[1]));
    expect(ticks).toEqual([0, 1, 2].flatMap((i) => run.rounds.map((r) => DRX.BAR_X + drxBar(r.w[i]))));
    expect(count(h4, 'data-hl="avg"')).toBe(4);
    expect(h4).toContain('三轮的平均');
    for (const s of [0, 1, 2, 3, 4]) expect(render(s)).not.toContain('<!--');
  });

  it('the readouts grow one row per step', () => {
    const rows = (html: string) => [...html.matchAll(/<p class="drx__row"[^>]*>(.*?)<\/p>/g)].map((m) => m[1].replace(/<[^>]+>/g, ''));
    expect(rows(render(0))).toEqual(['起点的权重：网页 0.333、代码 0.333、数学 0.333']);
    expect(rows(render(1))).toEqual(['λ：0.350 / 0.700 / 0.075']);
    expect(rows(render(2))).toEqual(['λ：0.350 / 0.700 / 0.075', '乘上 exp(ηλ) 再归一化：0.315 / 0.446 / 0.239']);
    expect(rows(render(3))[2]).toBe('和均匀分布混合（c = 0.1）：0.316 / 0.435 / 0.248');
    expect(rows(render(4))).toEqual([
      'λ：0.350 / 0.700 / 0.075',
      '乘上 exp(ηλ) 再归一化：0.315 / 0.446 / 0.239',
      '和均匀分布混合（c = 0.1）：0.316 / 0.435 / 0.248',
      '三轮的平均：0.329 / 0.440 / 0.231',
    ]);
  });
});

describe('the stepper', () => {
  it('five steps whose captions carry the computed numbers', () => {
    expect(DRM_STEPS.map((s) => s.title)).toEqual(['每个 token 的超额 loss', '截断到 0，按领域平均', '乘上 exp(ηλ)，归一化', '和均匀分布混合', '各轮权重的平均']);
    expect(DRM_STEPS[1].caption).toContain('网页 0.350、代码 0.700、数学 0.075');
    expect(DRM_STEPS[2].caption).toContain('网页 0.315、代码 0.446、数学 0.239');
    expect(DRM_STEPS[3].caption).toContain('网页 0.316、代码 0.435、数学 0.248');
    expect(DRM_STEPS[3].caption).toContain('c = 0.1');
    expect(DRM_STEPS[3].caption).toContain('论文是 10⁻³');
    expect(DRM_STEPS[3].caption).toContain('这是 v3 起的值，v1、v2 是 10⁻⁴');
    expect(DRM_STEPS[2].caption).toContain('只有 exp(ηλ) 高于加权平均的领域权重变大');
    expect(DRM_STEPS[4].caption).toContain('第 1 轮 0.316 / 0.435 / 0.248，第 2 轮 0.327 / 0.447 / 0.227，第 3 轮 0.344 / 0.437 / 0.219');
    expect(DRM_STEPS[4].caption).toContain('网页 0.329、代码 0.440、数学 0.231');
    expect(DRM_STEPS[4].caption).toContain('示意');
    const html = renderToStaticMarkup(<DoremiStepper />);
    expect(html).toContain('1 / 5');
    expect(html).toContain('每个 token 的超额 loss');
    expect(html).toContain('data-step="0"');
    expect(html).not.toContain('<!--');
  });
});
