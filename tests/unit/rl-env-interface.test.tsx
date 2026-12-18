import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { RE_STEP_DEFS, RlEnvFigure } from '../../src/components/viz/RlEnvStepper';
import {
  REX,
  RE_FULL,
  RE_LOGP,
  RE_QUESTION,
  RE_RETOK,
  RE_SAMPLED,
  RE_SINGLE,
  RE_TRUNC,
  RE_TURNS,
  RE_VOCAB,
  reCounts,
  reDecode,
  reEncode,
  reEval,
  reFmt,
  reLabel,
  reReplay,
  reRowY,
  reRollout,
  reSegs,
  reStep,
  reSum,
  reTokW,
  reTokX,
} from '../../src/lib/rl-env-interface';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const render = (step: number) => renderToStaticMarkup(<RlEnvFigure step={step} />);
// 一行（或一组）的标记：从起点到下一个 rex__seg 或第 ⑧ 步的说明为止
const part = (html: string, start: string) => {
  const i = html.indexOf(start);
  expect(i, start).toBeGreaterThanOrEqual(0);
  const rest = html.slice(i + start.length);
  const ends = [rest.indexOf('class="rex__seg'), rest.indexOf('class="rex__note"')].filter((k) => k >= 0);
  return ends.length ? rest.slice(0, Math.min(...ends)) : rest;
};
const toks = (h: string) => [...h.matchAll(/class="rex__t"[^>]*>([^<]*)</g)].map((m) => m[1]);
const digits = (h: string) => [...h.matchAll(/class="rex__m"[^>]*>([^<]*)</g)].map((m) => m[1]);
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];

describe('the toy tokenizer and calculator', () => {
  it('encodes by longest match, so 126 is one token, and decoding is concatenation', () => {
    expect(reEncode('<answer>126</answer>')).toEqual(['<answer>', '126', '</answer>']);
    expect(reEncode(RE_QUESTION)).toEqual(['(', '17', '+', '25', ')', '×', '3', '=?']);
    expect(reDecode(reEncode('<result>42</result>'))).toBe('<result>42</result>');
    expect(() => reEncode('7')).toThrow();
    expect(RE_VOCAB.every((t) => t in RE_LOGP)).toBe(true);
  });
  it('the calculator knows integers, + and × with the usual precedence and brackets, and nothing else', () => {
    expect(reEval('17+25')).toBe(42);
    expect(reEval('42×3')).toBe(126);
    expect(reEval('(17+25)×3')).toBe(126);
    expect(reEval('2+3×4')).toBe(14);
    expect(reEval('17+')).toBeNull();
    expect(reEval('(17')).toBeNull();
    expect(reEval('')).toBeNull();
    expect(reEval('17+25)')).toBeNull();
    expect(reEval('42×')).toBeNull();
  });
});

describe('reset / step', () => {
  it('an answer terminates (1 if right, 0 if wrong), a calculator call returns an observation, anything else ends with 0', () => {
    expect(reStep('<answer>126</answer>', 1, 3)).toEqual({ obs: '', reward: 1, terminated: true, truncated: false });
    expect(reStep('<answer>125</answer>', 1, 3)).toEqual({ obs: '', reward: 0, terminated: true, truncated: false });
    expect(reStep('<calc>17+25</calc>', 1, 3)).toEqual({ obs: '<result>42</result>', reward: 0, terminated: false, truncated: false });
    expect(reStep('17+25', 1, 3)).toEqual({ obs: '', reward: 0, terminated: true, truncated: false });
  });
  it('at the turn limit a calculator call is truncated (not terminated), and an answer on the last turn is terminated (not truncated)', () => {
    expect(reStep('<calc>42×3</calc>', 2, 2)).toEqual({ obs: '<result>126</result>', reward: 0, terminated: false, truncated: true });
    expect(reStep('<answer>126</answer>', 2, 2)).toEqual({ obs: '', reward: 1, terminated: true, truncated: false });
  });
});

describe('the three rollouts', () => {
  it('three turns: o₀ a₀ o₁ a₁ o₂ a₂, rewards 0, 0, 1, terminated; the prompt and the observations are masked, every turn the policy wrote is not', () => {
    expect(RE_FULL.segs.map((s) => s.key)).toEqual(['o0', 'a0', 'o1', 'a1', 'o2', 'a2']);
    expect(RE_FULL.rewards).toEqual([0, 0, 1]);
    expect([RE_FULL.terminated, RE_FULL.truncated]).toEqual([true, false]);
    for (const s of RE_FULL.segs) expect(s.mask, s.key).toEqual(s.toks.map(() => (s.role === 'act' ? 1 : 0)));
    expect(RE_FULL.segs[5].toks).toEqual(RE_TURNS[2]);
    const c = reCounts(RE_FULL.segs);
    expect([c.mask1, c.mask0]).toEqual([14, 14]);
    expect(c.logp).toBeCloseTo(-3.9, 12);
  });
  it('a limit of two turns: truncated after a₁, the last observation o₂ is kept (the value target needs s₂), no reward 1', () => {
    expect(RE_TRUNC.segs.map((s) => s.key)).toEqual(['o0', 'a0', 'o1', 'a1', 'o2']);
    expect(RE_TRUNC.rewards).toEqual([0, 0]);
    expect([RE_TRUNC.terminated, RE_TRUNC.truncated]).toEqual([false, true]);
    const c = reCounts(RE_TRUNC.segs);
    expect([c.mask1, c.mask0]).toEqual([10, 14]);
    expect(c.logp).toBeCloseTo(-2.2, 12);
  });
  it('single-turn RLVR: the prompt and one answer, terminated with reward 1', () => {
    expect(RE_SINGLE.segs.map((s) => s.key)).toEqual(['o0', 'a0']);
    expect(RE_SINGLE.rewards).toEqual([1]);
    expect([RE_SINGLE.terminated, RE_SINGLE.truncated]).toEqual([true, false]);
    expect(reRollout([['<calc>', '17', '+', '25', '</calc>']], 1).truncated).toBe(true);
  });
  it('replaying the recorded tokens gives back the recorded log π; decoding and re-tokenising does not (12 + 6 becomes 126)', () => {
    for (const s of RE_FULL.segs) expect(reReplay(s.toks, s.mask), s.key).toEqual(s.lp);
    expect(RE_SAMPLED).toEqual(['<answer>', '12', '6', '</answer>']);
    expect(RE_RETOK).toEqual(['<answer>', '126', '</answer>']);
    expect(reDecode(RE_RETOK)).toBe(reDecode(RE_SAMPLED));
    expect(reSum(RE_SAMPLED.map((t) => RE_LOGP[t]))).toBeCloseTo(-1.7, 12);
    expect(reSum(RE_RETOK.map((t) => RE_LOGP[t]))).toBeCloseTo(-3.0, 12);
  });
});

describe('RlEnvFigure', () => {
  it('has eight steps and draws 1, 2, 3, 5, 6, 5, 2 rows in steps ① to ⑦', () => {
    expect(RE_STEP_DEFS).toHaveLength(8);
    expect([0, 1, 2, 3, 4, 5, 6].map((s) => count(render(s), /class="rex__seg rex__seg--(obs|act)"/g))).toEqual([1, 2, 3, 5, 6, 5, 2]);
    for (let s = 0; s < 8; s++) expect(render(s), `step ${s}`).not.toContain('<!-- -->');
  });
  it('observation rows are dashed obs blocks linked to obs, the policy’s rows are act blocks linked to logp, and every mask digit is linked to mask', () => {
    const html = render(4);
    expect(html).toContain('<g class="rex__seg rex__seg--obs" data-seg="o1"><g class="rex__toks" data-hl="obs">');
    expect(html).toContain('<g class="rex__seg rex__seg--act" data-seg="a2"><g class="rex__toks" data-hl="logp">');
    expect(count(html, /class="rex__tok rex__tok--obs"/g)).toBe(14);
    expect(count(html, /class="rex__tok rex__tok--act"/g)).toBe(14);
    expect(count(html, /class="rex__masks" data-hl="mask"/g)).toBe(6);
    expect(count(html, /class="rex__m"[^>]*>1</g)).toBe(14);
    expect(count(html, /class="rex__m"[^>]*>0</g)).toBe(14);
    // 逐行：策略的行是 act 块、下面全是 1；观测的行是 obs 块、下面全是 0
    const a2 = part(html, 'data-seg="a2"');
    expect(count(a2, /class="rex__tok rex__tok--act"/g)).toBe(RE_TURNS[2].length);
    expect(count(a2, /rex__tok--obs/g)).toBe(0);
    expect(digits(a2)).toEqual(RE_TURNS[2].map(() => '1'));
    const o1 = part(html, 'data-seg="o1"');
    expect(count(o1, /class="rex__tok rex__tok--obs"/g)).toBe(toks(o1).length);
    expect(count(o1, /rex__tok--act/g)).toBe(0);
    expect(toks(o1).length).toBeGreaterThan(0);
    expect(digits(o1)).toEqual(toks(o1).map(() => '0'));
  });
  it('readouts of steps ① to ⑦: mask counts, Σ log π and how the episode ends', () => {
    const rows = [0, 1, 2, 3, 4, 5, 6].map((s) => {
      const h = render(s);
      return [v(h, 'mask1'), v(h, 'mask0'), v(h, 'logp')];
    });
    expect(rows).toEqual([
      ['0', '8', '0'],
      ['5', '8', '−1.2'],
      ['5', '11', '−1.2'],
      ['10', '14', '−2.2'],
      ['14', '14', '−3.9'],
      ['10', '14', '−2.2'],
      ['3', '8', '−3.0'],
    ]);
    expect(v(render(4), 'done')).toBe('终止：价值目标 r₂（不加 γV）');
    expect(v(render(5), 'done')).toBe('截断（上限 2 轮）：价值目标 r₁ + γV(s₂)');
    expect(v(render(6), 'done')).toBe('终止：价值目标 r₀');
    expect(v(render(2), 'done')).toBe('r₀ = 0，terminated = False，truncated = False');
  });
  it('the end line: terminated in steps ⑤ and ⑦, truncated (warning style) in step ⑥, none before', () => {
    expect(render(4)).toContain('<text class="rex__end" data-hl="done"');
    expect(render(4)).toContain('>terminated = True，r₂ = 1</text>');
    expect(render(5)).toContain('<text class="rex__end rex__end--trunc" data-hl="done"');
    expect(render(5)).toContain('>truncated = True，terminated = False，r₁ = 0</text>');
    expect(render(6)).toContain('>terminated = True，r₀ = 1</text>');
    expect(count(render(3), /rex__end/g)).toBe(0);
  });
  it('step ⑧: the sampled row (12, 6) is linked to logp, the re-tokenised row (126) to retok, and only the tokens that differ are warnings', () => {
    const html = render(7);
    expect(html).toContain('<g class="rex__seg rex__seg--sampled" data-hl="logp">');
    expect(html).toContain('<g class="rex__seg rex__seg--retok" data-hl="retok">');
    expect(count(html, /class="rex__tok rex__tok--act rex__tok--warn"/g)).toBe(3);
    expect(count(html, /class="rex__tok rex__tok--act"/g)).toBe(4);
    expect([v(html, 'sampled'), v(html, 'retok'), v(html, 'ratio')]).toEqual(['−1.7', '−3.0', '0.27']);
    expect(html).toContain('>−2.6</text>');
    // 逐行：采样行是 12 和 6（log π −0.9、−0.4），重新分词行是 126（−2.6）
    const sampled = part(html, 'class="rex__seg rex__seg--sampled" data-hl="logp">');
    const retok = part(html, 'class="rex__seg rex__seg--retok" data-hl="retok">');
    const inner = (h: string) => toks(h).filter((t) => /^\d+$/.test(t));
    expect(toks(sampled)).toEqual(['&lt;answer&gt;', '12', '6', '&lt;/answer&gt;']);
    expect(toks(retok)).toEqual(['&lt;answer&gt;', '126', '&lt;/answer&gt;']);
    expect(inner(sampled)).toEqual(['12', '6']);
    expect(inner(retok)).toEqual(['126']);
    const lp = (h: string) => digits(h).filter((_, k) => /^\d+$/.test(toks(h)[k]));
    expect(lp(sampled)).toEqual(['−0.9', '−0.4']);
    expect(lp(retok)).toEqual(['−2.6']);
  });
  it('every row fits the viewBox with a 1.5-unit margin, and the labels and the end line stay inside', () => {
    for (let s = 0; s < 7; s++) {
      const segs = reSegs(s);
      for (const [i, seg] of segs.entries()) {
        const xs = reTokX(seg.toks);
        expect(xs[xs.length - 1] + reTokW(seg.toks[seg.toks.length - 1]), seg.key).toBeLessThanOrEqual(REX.W - 1.5);
        expect(reRowY(i) + 24 + 3).toBeLessThanOrEqual(REX.H - 1.5);
      }
      expect(reRowY(segs.length) + REX.END_DY).toBeLessThanOrEqual(REX.H - 1.5);
    }
    // 第 ⑧ 步的块至少 20 宽（块下面是 log π）：12、6 两个块和它们的命中区都是 20，126 本来就有 21
    const xs = reTokX(RE_SAMPLED, REX.X0_TRAP, REX.TRAP_MIN);
    expect(xs).toEqual([50, 99, 122, 145]);
    expect(xs[3] + reTokW(RE_SAMPLED[3], REX.TRAP_MIN)).toBeLessThanOrEqual(REX.W - 1.5);
    expect(count(render(7), /<rect (class="rex__hit" )?x="[0-9.]+" y="[0-9.]+" width="20"/g)).toBe(4);
    expect(reTokW('126', REX.TRAP_MIN)).toBe(21);
    expect([reLabel('o0'), reLabel('a2'), reFmt(-0.04), reFmt(-1.25)]).toEqual(['o₀', 'a₂', '0', '−1.3']);
  });
});
