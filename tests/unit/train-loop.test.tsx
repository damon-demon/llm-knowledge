import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { METHODS, modelCount } from '../../src/lib/alignment';
import TrainLoop from '../../src/components/viz/TrainLoop';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('modelCount', () => {
  it('counts 4 / 3 / 2 models and how many of them are trained', () => {
    expect(modelCount(METHODS.ppo)).toEqual({ total: 4, trained: 2 });
    expect(modelCount(METHODS.grpo)).toEqual({ total: 3, trained: 1 });
    expect(modelCount(METHODS.dpo)).toEqual({ total: 2, trained: 1 });
  });
  it('does not count the RLVR verifier as a model', () => {
    expect(modelCount(METHODS['rlvr-ppo'])).toEqual({ total: 3, trained: 2 });
    expect(modelCount(METHODS['rlvr-grpo'])).toEqual({ total: 2, trained: 1 });
  });
});

describe('TrainLoop', () => {
  it('draws PPO with two trained models and two frozen ones', () => {
    const out = renderToStaticMarkup(<TrainLoop method="ppo" />);
    expect(out).toContain('aria-label="PPO：需要 4 个模型，其中 2 个要训练"');
    expect(count(out, /tl__box--train/g)).toBe(2);
    expect(count(out, /tl__box--frozen/g)).toBe(2);
    expect(count(out, /tl__box--none/g)).toBe(0);
    expect(out).toContain('class="viz-block viz-tone-accent tl__box tl__box--train" data-hl="value"');
    expect(out).toContain('<div class="tl__count mono">4 个模型 · 2 个训练</div>');
    expect(count(out, /<li>/g)).toBe(4);
  });
  it('draws GRPO without a value model and labels the reward model as optionally replaced by rules', () => {
    const out = renderToStaticMarkup(<TrainLoop method="grpo" />);
    expect(out).toContain('class="viz-block viz-tone-muted tl__box tl__box--none" data-hl="value"');
    expect(out).toContain('stroke-dasharray="4 3"');
    expect(out).toContain('>或用规则</text>');
    expect(out).toContain('>不需要</text>');
  });
  it('draws DPO with only the policy and the reference', () => {
    const out = renderToStaticMarkup(<TrainLoop method="dpo" />);
    expect(count(out, /tl__box--none/g)).toBe(2);
    expect(out).toContain('>隐式</text>');
    expect(out).toContain('>reference πref</text>');
  });
  it('draws the RLVR verifier as a rule box in the reward row, labelled as a program', () => {
    const out = renderToStaticMarkup(<TrainLoop method="rlvr-grpo" />);
    expect(out).toContain('aria-label="RLVR（GRPO）：需要 2 个模型，其中 1 个要训练"');
    expect(out).toContain('class="viz-block viz-tone-muted tl__box tl__box--rule" data-hl="reward"');
    expect(out).toContain('>验证器</text>');
    expect(out).not.toContain('>reward model</text>');
    expect(out).toContain('class="tl__tag tl__tag--rule"');
    expect(out).toContain('>规则程序</text>');
    expect(out).toContain('<div class="tl__count mono">2 个模型 · 1 个训练</div>');
    expect(count(renderToStaticMarkup(<TrainLoop method="rlvr-ppo" />), /tl__box--train/g)).toBe(2);
  });
});
