import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import MtpStepper, { MTP_STEPS, MtpFigure } from '../../src/components/viz/MtpStepper';
import { MTP_DEPTH, MTP_LAMBDAS, MTP_N, MTP_T, MTX, MTX_BAR, mtpCount, mtpFmt, mtpParallelWeights, mtpPeak, mtpSeq, mtpSeqWeights, mtpTargets, mtpTok, mtxBar, mtxX, mtxY } from '../../src/lib/mtp-objective';

const render = (step: number) => renderToStaticMarkup(<MtpFigure step={step} />);
const count = (html: string, s: string) => html.split(s).length - 1;
/** 第 row 行有目标的格子里写的字（按位置） */
const labels = (html: string, row: number) => {
  const g = html.split(`data-row="${row}"`)[1].split(/data-row=|mtx__sharedbox|<\/svg>/)[0];
  return [...g.matchAll(/class="mtx__v"[^>]*>([^<]*)</g)].map((m) => m[1]);
};

describe('the targets of each head', () => {
  it('head i at position t targets the token i steps ahead, and the cells past the end have none', () => {
    expect(mtpTargets(1)).toEqual([[2, 3, 4, 5, 6, null]]);
    expect(mtpTargets(3)).toEqual([
      [2, 3, 4, 5, 6, null],
      [3, 4, 5, 6, null, null],
      [4, 5, 6, null, null, null],
    ]);
    // 6 个位置：只预测下一个 token 是 5 个目标，3 个头是 18 格里 12 格
    expect(mtpCount(mtpTargets(1))).toBe(5);
    expect(mtpCount(mtpTargets(3))).toBe(12);
    expect(mtpCount(mtpTargets(2, 7))).toBe(6 + 5);
    expect(() => mtpTargets(0)).toThrow('needs 1 ≤ n < 6');
    expect(() => mtpTargets(6)).toThrow('needs 1 ≤ n < 6');
    // n = 5 是 6 个 token 时最大的 n：5 + 4 + 3 + 2 + 1 个目标
    expect(mtpCount(mtpTargets(5))).toBe(15);
  });

  it('the sequential module at depth k joins the embedding of the token k ahead and predicts the one after it', () => {
    expect(mtpSeq(1)).toEqual([[{ embed: 2, target: 3 }, { embed: 3, target: 4 }, { embed: 4, target: 5 }, { embed: 5, target: 6 }, null, null]]);
    const two = mtpSeq(2);
    expect(two[1].slice(0, 4)).toEqual([{ embed: 3, target: 4 }, { embed: 4, target: 5 }, { embed: 5, target: 6 }, null]);
    // 深度 1：主模型 5 个目标、模块 4 个
    expect(mtpSeq(1)[0].filter((c) => c !== null)).toHaveLength(4);
    expect(() => mtpSeq(5)).toThrow('needs 1 ≤ depth < 5');
    // 最大的深度 4：第 4 个模块只有 1 个位置；深度 0 也拒绝
    expect(mtpSeq(4)[3].filter((c) => c !== null)).toHaveLength(1);
    expect(() => mtpSeq(0)).toThrow('depth 0 needs 1 ≤ depth < 5');
  });

  it('the weights: n heads at 1 each, and the main model at 1 with λ/(n − 1) on every depth', () => {
    expect(mtpParallelWeights(3)).toEqual([1, 1, 1]);
    expect(mtpSeqWeights(1, 0.3)).toEqual([1, 0.3]);
    expect(mtpSeqWeights(2, 0.3)).toEqual([1, 0.15, 0.15]);
    expect(MTP_LAMBDAS.map((l) => l.lam)).toEqual([0.3, 0.1]);
    expect(() => mtpSeqWeights(1, -0.1)).toThrow('must be non-negative');
    expect(() => mtpSeqWeights(1, Number.NaN)).toThrow('λ = NaN');
    expect(() => mtpSeqWeights(1, Number.POSITIVE_INFINITY)).toThrow('λ = Infinity must be non-negative and finite');
  });

  it('the peak: n copies of the logits together, one at a time', () => {
    expect(mtpPeak(3, false)).toEqual({ logits: 3, trunk: 1 });
    expect(mtpPeak(3, true)).toEqual({ logits: 1, trunk: 1 });
    expect(mtpPeak(5, false).logits).toBe(5);
    expect(mtpPeak(1, false)).toEqual({ logits: 1, trunk: 1 });
    expect(() => mtpPeak(1.5, false)).toThrow('n = 1.5');
  });

  it('the layout fits the board', () => {
    expect(mtpTok(1)).toBe('x₁');
    expect(mtpTok(6)).toBe('x₆');
    expect(mtxX(1)).toBe(MTX.X0);
    expect(mtxX(MTP_T) + MTX.CELL_W).toBeLessThanOrEqual(MTX.W - 4);
    // 第 2 步的共享 unembedding 画在第 3 行下面 4 的地方，高 20
    expect(mtxY(3) + 4 + 20).toBeLessThanOrEqual(MTX.H - 4);
    expect(MTX.X0 + MTX_BAR + 6 + 110).toBeLessThanOrEqual(MTX.W);
    expect(mtxBar(1)).toBe(240);
    expect(mtxBar(0.3)).toBe(72);
    expect(mtpFmt(0.15)).toBe('0.15');
    expect(mtpFmt(1)).toBe('1');
    expect(() => mtxX(0)).toThrow('out of range');
    expect(() => mtxY(4)).toThrow('out of range');
  });
});

describe('MtpStepper', () => {
  it('has five steps, and every step draws the input row until the weights', () => {
    expect(MTP_STEPS.map((s) => s.title)).toEqual(['下一个 token', `并行的头（Gloeckle 等，n = ${MTP_N}）`, `顺序的模块（DeepSeek-V3，深度 ${MTP_DEPTH}）`, '损失的权重', '一个头一个头地反传']);
    for (const step of [0, 1, 2]) expect(count(render(step), 'class="mtx__in"'), `step ${step}`).toBe(6);
    for (const step of [3, 4]) expect(count(render(step), 'class="mtx__in"'), `step ${step}`).toBe(0);
    expect(() => render(5)).toThrow('step 5 out of range');
    expect(renderToStaticMarkup(<MtpStepper />)).toContain('多 token 预测第 1 步：下一个 token');
  });

  it('step 1 is next-token prediction: five targets and one empty cell', () => {
    const h = render(0);
    expect(count(h, 'class="mtx__cell"')).toBe(5);
    expect(count(h, 'class="mtx__none"')).toBe(1);
    expect(labels(h, 0)).toEqual(['x₂', 'x₃', 'x₄', 'x₅', 'x₆']);
    expect(h).toContain('data-v="targets">5</b>');
  });

  it('step 2 is three parallel heads with one shared unembedding', () => {
    const h = render(1);
    expect(count(h, 'class="mtx__cell"')).toBe(12);
    expect(count(h, 'class="mtx__none"')).toBe(6);
    expect(labels(h, 0)).toEqual(['x₂', 'x₃', 'x₄', 'x₅', 'x₆']);
    expect(labels(h, 1)).toEqual(['x₃', 'x₄', 'x₅', 'x₆']);
    expect(labels(h, 2)).toEqual(['x₄', 'x₅', 'x₆']);
    expect(count(h, 'data-hl="target"')).toBe(3 + 1);
    expect(count(h, 'data-hl="shared"')).toBe(1 + 1);
    expect(h).toContain('共享的 unembedding（3 个头共用一个）');
    expect(h).toContain('data-v="targets">12</b>');
  });

  it('step 3 is the sequential module: the main model, the embeddings x₂ to x₅ and the module\'s targets x₃ to x₆', () => {
    const h = render(2);
    expect(labels(h, 0)).toEqual(['x₂', 'x₃', 'x₄', 'x₅', 'x₆']);
    expect(labels(h, 1)).toEqual(['x₂', 'x₃', 'x₄', 'x₅']);
    expect(labels(h, 2)).toEqual(['x₃', 'x₄', 'x₅', 'x₆']);
    expect(count(h, 'class="mtx__emb"')).toBe(4);
    expect(count(h, 'data-hl="embed"')).toBe(1 + 1);
    expect(h).toContain('data-v="targets">5 + 4 = 9</b>');
    expect(h).toContain('data-v="embed">x₂ 到 x₅</b>');
  });

  it('step 4 draws the weights: three heads at 1, and the main model at 1 with 0.3 and 0.1 on the module', () => {
    const h = render(3);
    const widths = [...h.matchAll(/class="mtx__bar"[^>]*width="([^"]+)"/g)].map((m) => m[1]);
    expect(widths).toEqual(['240', '240', '240', '240', '72', '24']);
    expect(count(h, 'data-hl="weight"')).toBe(6 + 1);
    expect(h).toContain('0.3（前 10T token）');
    expect(h).toContain('0.1（后 4.8T token）');
    expect(h).toContain('data-v="weight">0.3 → 0.1</b>');
  });

  it('step 5 holds three copies of the logits together and one at a time, with the trunk\'s gradient in both', () => {
    const h = render(4);
    expect(count(h, 'class="mtx__logits"')).toBe(3 + 1);
    expect(count(h, 'class="mtx__trunk"')).toBe(2);
    expect([...h.matchAll(/class="mtx__mem" data-logits="(\d)"/g)].map((m) => m[1])).toEqual(['3', '1']);
    expect(h).toContain('data-v="head">3 份 → 1 份</b>');
    expect([...h.matchAll(/class="mtx__v"[^>]*>([^<]*logits)</g)].map((m) => m[1])).toEqual(['头 1 的 logits', '头 2 的 logits', '头 3 的 logits', '这个头的 logits']);
    expect(count(h, 'data-hl="trunk"')).toBe(2 + 1);
  });

  it('the captions are built from the same numbers as the figure', () => {
    const caps = MTP_STEPS.map((s) => s.caption);
    expect(caps[0]).toContain('6 个位置里 5 个有目标');
    expect(caps[1]).toContain('18 格里 12 格有目标');
    expect(caps[2]).toContain('5 + 4 = 9 个目标');
    expect(caps[2]).toContain('深度 1 就是本页的 n = 2');
    expect(caps[3]).toContain('λ 前 10T token 是 0.3、后 4.8T token 是 0.1');
    expect(caps[4]).toContain('峰值从 nV + d 降到 V + d');
  });

  it('the label for screen readers names the step', () => {
    for (let s = 0; s < MTP_STEPS.length; s++) expect(render(s)).toContain(`aria-label="多 token 预测第 ${s + 1} 步：${MTP_STEPS[s].title}"`);
  });
});
