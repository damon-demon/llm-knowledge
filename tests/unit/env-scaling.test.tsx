import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import EnvScalePanel from '../../src/components/viz/EnvScalePanel';
import {
  ES_GEN,
  ES_KINDS,
  ES_SELF,
  ES_SLIP,
  EsLcg,
  esFmt,
  esKeep,
  esLearnability,
  esMakeTask,
  esPanel,
  esPassCount,
  esPrompt,
  esReference,
  esToySolve,
  esVerify,
  type EsKind,
} from '../../src/lib/env-scaling';

const render = (kind: EsKind) => renderToStaticMarkup(<EnvScalePanel kind={kind} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const items = (html: string) =>
  [...html.matchAll(/<li class="esp__item esp__item--(keep|drop)" data-item="(\d+)" data-hl="(\w+)"><span class="esp__what( mono)?">([^<]*)<\/span><span class="esp__tag">([^<]*)<\/span><\/li>/g)].map(
    (m) => [m[1], m[2], m[3], m[4] ? 'mono' : '', m[5], m[6]].join('|'),
  );

describe('the generator, the verifier and the toy solver', () => {
  it('the pseudo-random stream scrambles the seed first, then x ← (75x + 74) mod 65537', () => {
    const r = new EsLcg(16);
    expect(r.x).toBe(58215);
    expect([0, 1, 2, 3, 4].map(() => r.below(100))).toEqual([57, 47, 23, 70, 44]);
  });

  it('a seed and a difficulty give one task, and a harder one adds steps to the same start', () => {
    expect(esMakeTask(16, 4)).toEqual({ seed: 16, x: 6, ops: [['+', 6], ['-', 1], ['*', 2], ['*', 2]], answer: 44 });
    expect(esMakeTask(16, 4)).toEqual(esMakeTask(16, 4));
    expect(esPrompt(esMakeTask(16, 8))).toBe('6 +6 −1 ×2 ×2 ×2 −2 ×2 +4 = ?');
    expect(esMakeTask(16, 8).ops.slice(0, 4)).toEqual(esMakeTask(16, 4).ops);
    expect(esPrompt(esMakeTask(17, 4))).toBe('7 ×2 ×3 −1 ×2 = ?');
    expect(() => esMakeTask(16, 0)).toThrow(/difficulty/);
    expect(() => esMakeTask(16, 1.5)).toThrow(/difficulty/);
  });

  it('the reference solution has one step per difficulty and its last step is the answer', () => {
    expect(esReference(esMakeTask(16, 8))).toEqual([12, 11, 22, 44, 88, 86, 172, 176]);
    for (let d = 1; d <= 10; d++) {
      const t = esMakeTask(5, d);
      const ref = esReference(t);
      expect(ref.length).toBe(d);
      expect(ref[d - 1]).toBe(t.answer);
      expect(esVerify(t, String(ref[d - 1]))).toBe(1);
    }
  });

  it('the verifier takes the last integer in the response, negative ones too', () => {
    const t = esMakeTask(16, 4);
    expect(esVerify(t, '答案是 44')).toBe(1);
    expect(esVerify(t, '先得 12，最后是 44')).toBe(1);
    expect(esVerify(t, '44，不对，是 45')).toBe(0);
    expect(esVerify(t, '不知道')).toBe(0);
    expect(esVerify({ ...t, answer: -22 }, '答案是 -22')).toBe(1);
    expect(esVerify({ ...t, answer: 22 }, '答案是 -22')).toBe(0);
    // 题面写的减号是「−」（U+2212），不是「-」
    expect([-22, 22].map((a) => esVerify({ ...t, answer: a }, '答案是 \u221222'))).toEqual([1, 0]);
    expect(esVerify(t, '答案是 ４４')).toBe(0); // 只认半角数字，全角的不算
  });

  it('the toy solver slips by +1 with probability 15% per step, so the count falls with difficulty', () => {
    expect(ES_SLIP).toBe(15);
    expect(esToySolve(esMakeTask(16, 4), new EsLcg(10016))).toBe('答案是 44');
    expect([1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((d) => esPassCount(esMakeTask(16, d)))).toEqual([8, 7, 7, 7, 4, 3, 4, 2, 2, 2]);
    expect([3, 5].map((n) => esPassCount(esMakeTask(16, 4), n))).toEqual([2, 3]);
  });
});

describe('the filters and the proposer’s reward', () => {
  it('keeps a task answered right 3 to 7 times out of 10, both ends included, and only if the reference passes', () => {
    const t = esMakeTask(16, 4);
    expect([0, 2, 3, 5, 7, 8, 10].map((k) => esKeep(t, k))).toEqual([false, false, true, true, true, false, false]);
    expect(esKeep({ ...t, answer: t.answer + 1 }, 5)).toBe(false);
    expect([1, 2, 3].map((k) => esKeep(t, k, 2, 2))).toEqual([false, true, false]);
  });

  it('Absolute Zero’s learnability is 0 when the solver never or always succeeds, and 1 − k/n in between', () => {
    expect([0, 1, 3, 7, 8].map((k) => esLearnability(k, 8))).toEqual([0, 0.875, 0.625, 0.125, 0]);
    expect(esFmt(0.625)).toBe('0.625');
    expect(esFmt(2 / 3)).toBe('0.667');
    expect(esFmt(0)).toBe('0');
  });
});

describe('the panels', () => {
  it('each panel has one 任务 line and one 判分 line, in that order, with its own text', () => {
    for (const k of ES_KINDS) expect(render(k)).not.toContain('<!--');
    const lines = ES_KINDS.map((k) => [...render(k).matchAll(/<p class="esp__line" data-hl="(\w+)"><span class="esp__k">([^<]*)<\/span><span class="esp__v">([^<]*)<\/span><\/p>/g)].map((m) => `${m[1]}|${m[2]}|${m[3]}`));
    expect(lines).toEqual([
      ['src|任务|真实的 issue 和修复它的提交，仓库停在修复之前', 'verify|判分|提交里的测试：修复前失败、修复后通过'],
      ['src|任务|测试全过的仓库，改坏一个函数', 'verify|判分|仓库原有的测试'],
      ['src|任务|生成器：种子和难度（步数）', 'verify|判分|取回答里最后一个整数，和答案比'],
      ['src|任务|模型写程序和输入', 'verify|判分|代码执行器算出输出，和解题者的答案比'],
    ]);
  });

  it('the rows below say which tasks stay, in order, kept ones framed solid and dropped ones dashed', () => {
    expect(items(render('repo'))).toEqual([
      'keep|0|keep||有测试修复前失败、修复后通过|留下',
      'drop|1|keep||没有哪条测试由失败变通过|扔掉',
      'drop|2|keep||依赖装不上，测试跑不起来|扔掉',
    ]);
    expect(items(render('bug'))).toEqual(['keep|0|keep||改坏以后有测试失败|留下', 'drop|1|keep||改坏以后测试还是全过|扔掉']);
    expect(items(render('gen'))).toEqual([
      'drop|0|keep|mono|6 +6 = ?|对 8 次，太简单',
      'keep|1|keep|mono|6 +6 −1 ×2 ×2 = ?|对 7 次，留下',
      'drop|2|keep|mono|6 +6 −1 ×2 ×2 ×2 −2 ×2 +4 = ?|对 2 次，太难',
    ]);
    expect(items(render('self'))).toEqual(['drop|0|learn||8 次全对|奖励 0', 'keep|1|learn||对 3 次|奖励 0.625', 'drop|2|learn||全错|奖励 0']);
  });

  it('the generated tasks come from the exported settings and the code, not from literals', () => {
    expect(ES_GEN).toEqual({ seed: 16, difficulties: [1, 4, 8], n: 10, lo: 3, hi: 7 });
    expect(ES_SELF).toEqual({ n: 8, ks: [8, 3, 0] });
    expect(esPanel('gen').items.map((i) => i.what)).toEqual(ES_GEN.difficulties.map((d) => esPrompt(esMakeTask(ES_GEN.seed, d))));
    expect(render('gen')).toContain('<p class="esp__rule">解题者答 10 次，对 3 到 7 次的留下</p>');
    expect(render('self')).toContain('<p class="esp__rule">解题者答 8 次，奖励给出题者</p>');
    expect(render('repo')).not.toContain('esp__rule');
    expect(render('bug')).not.toContain('esp__rule');
  });

  it('counts the keys: one src and one verify per panel, keep on the first three panels’ rows, learn on the last one’s', () => {
    const keys = ES_KINDS.map((k) => ['src', 'verify', 'keep', 'learn'].map((key) => count(render(k), new RegExp(`data-hl="${key}"`, 'g'))));
    expect(keys).toEqual([
      [1, 1, 3, 0],
      [1, 1, 2, 0],
      [1, 1, 3, 0],
      [1, 1, 0, 3],
    ]);
    expect(ES_KINDS.map((k) => new RegExp(`^<div class="esp" data-esp="${k}">`).test(render(k)))).toEqual([true, true, true, true]);
  });
});
