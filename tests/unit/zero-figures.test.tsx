import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import FsdpStepper, { FsdpStepFigure, FSDP_STEPS } from '../../src/components/viz/FsdpStepper';
import ZeroShards from '../../src/components/viz/ZeroShards';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('ZeroShards', () => {
  it('draws DDP as full copies of every state on every GPU', () => {
    const out = renderToStaticMarkup(<ZeroShards name="DDP" stage={0} gpus={4} />);
    expect(out).toContain('aria-label="DDP：4 张卡，每卡存完整的参数、梯度和优化器状态"');
    expect(count(out, /zs__full/g)).toBe(12);
    expect(count(out, /zs__own/g)).toBe(0);
    expect(out).toContain('style="width:100%"');
    expect(out).toContain('16Ψ<span class="zs__ratio">（基准）</span>');
  });
  it('shards only the optimizer states in ZeRO-1, each GPU owning one slice', () => {
    const out = renderToStaticMarkup(<ZeroShards name="ZeRO-1" stage={1} gpus={4} />);
    expect(out).toContain('aria-label="ZeRO-1：4 张卡，切分优化器状态"');
    expect(count(out, /zs__full/g)).toBe(8);
    expect(count(out, /class="viz-block viz-tone-accent zs__own" data-hl="optim"/g)).toBe(4);
    expect(out).toContain('7Ψ<span class="zs__ratio">（DDP 的 44%）</span>');
  });
  it('shards everything in ZeRO-3 and lands at 1/N', () => {
    const out = renderToStaticMarkup(<ZeroShards name="ZeRO-3" stage={3} gpus={4} />);
    expect(count(out, /zs__full/g)).toBe(0);
    expect(count(out, /zs__own/g)).toBe(12);
    expect(count(out, /zs__absent/g)).toBe(12);
    expect(out).toContain('style="width:25%"');
    expect(out).toContain('4Ψ<span class="zs__ratio">（DDP 的 25%）</span>');
  });
  it('puts GPU g on slice g', () => {
    const out = renderToStaticMarkup(<ZeroShards name="ZeRO-2" stage={2} gpus={4} />);
    // 第 3 张卡（x = 16 + 3·30 = 106）负责第 3 格（宽 6.5）：106 + 3·6.5 = 125.5
    expect(out).toContain('<rect class="viz-block__rect" x="125.5" y="28" width="6.5" height="8" rx="2"></rect>');
  });
});

describe('FsdpStepFigure', () => {
  it('starts with one shard per GPU and no gradients', () => {
    const out = renderToStaticMarkup(<FsdpStepFigure step={0} />);
    expect(count(out, /fsdp__cell--held/g)).toBe(4);
    expect(count(out, /fsdp__cell--absent/g)).toBe(28);
    expect(out).toContain('每卡持有：W 1/4 · ∇W 0/4');
    expect(out).toContain('class="viz-block viz-tone-muted fsdp__band"');
  });
  it('marks the all-gather band with the ag key and the gathered shards in accent', () => {
    const out = renderToStaticMarkup(<FsdpStepFigure step={1} />);
    expect(count(out, /fsdp__cell--new/g)).toBe(12);
    expect(out).toContain('class="viz-block viz-tone-accent fsdp__band" data-hl="ag"');
    expect(out).toContain('>all-gather 参数</text>');
    expect(out).toContain('每卡持有：W 4/4 · ∇W 0/4');
  });
  it('marks reduce-scatter with the rs key, leaving one gradient shard per GPU', () => {
    const out = renderToStaticMarkup(<FsdpStepFigure step={5} />);
    expect(out).toContain('class="viz-block viz-tone-accent fsdp__band" data-hl="rs"');
    expect(out).toContain('每卡持有：W 1/4 · ∇W 1/4');
    expect(count(out, /fsdp__cell--new/g)).toBe(4);
  });
  it('wraps the figure in a seven-step Stepper', () => {
    expect(FSDP_STEPS).toHaveLength(7);
    const out = renderToStaticMarkup(<FsdpStepper />);
    expect(out).toContain('<span class="viz-stepper__count mono">1 / 7</span>');
    expect(out).toContain('起点：每卡只存 1/4');
  });
});
