import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import ToolRlPanel from '../../src/components/viz/ToolRlPanel';
import {
  TR_KINDS,
  TR_ROLLOUTS,
  trAnswer,
  trCounts,
  trEm,
  trF1,
  trFmt,
  trIsCall,
  trMask,
  trNormalize,
  trReward,
  trTokens,
  type TrKind,
} from '../../src/lib/tool-use-rl';

const render = (kind: TrKind) => renderToStaticMarkup(<ToolRlPanel kind={kind} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const rows = (html: string) => html.match(/<li class="trp__row[^"]*" data-seg="\d+">.*?<\/li>/g) ?? [];

describe('tokens and the loss mask', () => {
  it('a tag is one token, a run of ASCII letters, digits or underscores is one, every other non-space character is one, spaces are dropped', () => {
    expect(trTokens('<search>呐喊 作者</search>')).toEqual(['<search>', '呐', '喊', '作', '者', '</search>']);
    expect(trTokens('range(1, 101) if n_2')).toEqual(['range', '(', '1', ',', '101', ')', 'if', 'n_2']);
    expect(trTokens('33 + 20 − 6')).toEqual(['33', '+', '20', '−', '6']);
    expect(trTokens('  ')).toEqual([]);
  });

  it('each panel’s rows: who wrote them and how many tokens each has', () => {
    const seen = Object.fromEntries(TR_KINDS.map((k) => [k, TR_ROLLOUTS[k].segs.map((s) => [s.who, trTokens(s.text).length])]));
    expect(seen).toEqual({
      search: [['policy', 12], ['tool', 14], ['policy', 6], ['tool', 9], ['policy', 3]],
      retool: [['policy', 42], ['tool', 3], ['policy', 18]],
      zero: [['policy', 6], ['tool', 13], ['policy', 8], ['tool', 16], ['policy', 4]],
    });
    expect(TR_KINDS.map((k) => TR_ROLLOUTS[k].tool)).toEqual(['检索器', '解释器', '模拟器']);
  });

  it('the mask is 1 on the policy’s tokens and 0 on what the tool returned, in order', () => {
    const mask = trMask(TR_ROLLOUTS.retool.segs);
    expect(mask.length).toBe(63);
    expect(mask.slice(40, 46)).toEqual([1, 1, 0, 0, 0, 1]);
    expect(TR_KINDS.map((k) => trCounts(k))).toEqual([
      { policy: 21, tool: 23 },
      { policy: 60, tool: 3 },
      { policy: 18, tool: 29 },
    ]);
  });

  it('only policy rows with <search> or <code> are tool calls, not the answer rows and not the tool’s own rows', () => {
    expect(TR_KINDS.map((k) => TR_ROLLOUTS[k].segs.map(trIsCall))).toEqual([
      [true, false, true, false, false],
      [true, false, false],
      [true, false, true, false, false],
    ]);
    expect(trIsCall({ who: 'tool', text: '<search>x</search>' })).toBe(false);
  });
});

describe('the rewards', () => {
  it('normalises before matching: lower case, no ASCII punctuation, no a / an / the, one space between words', () => {
    expect(trNormalize('The  Answer, 1881!')).toBe('answer 1881');
    expect(trNormalize('an apple a day')).toBe('apple day');
    expect(trEm('Lu Xun.', 'lu xun')).toBe(1);
    expect(trEm('lu xun', 'Lu Xun.')).toBe(1); // 标准答案也规范化
    expect(trEm('1881 年', '1881')).toBe(0);
  });

  it('F1 counts shared words with multiplicity and is 0 with no shared word', () => {
    expect(trF1('1881 年', '1881')).toBeCloseTo(2 / 3, 12);
    expect(trF1('1881 1881', '1881')).toBeCloseTo(2 / 3, 12);
    expect(trF1('1881', '1881 1881')).toBeCloseTo(2 / 3, 12);
    expect(trF1('1881 1881', '1881 1881')).toBe(1);
    expect(trF1('1882', '1881')).toBe(0);
    expect(trF1('1881', '1881')).toBe(1);
    expect(trF1('The 1881!', '1881')).toBe(1); // F1 也先规范化
  });

  it('Search-R1 gets the exact match 1, ReTool +1 for a right answer, ZeroSearch the F1 2/3 where the exact match would be 0', () => {
    expect(TR_KINDS.map(trAnswer)).toEqual(['1881', '47', '1881 年']);
    expect(TR_KINDS.map((k) => trReward(k).value)).toEqual([1, 1, 2 / 3]);
    expect(TR_KINDS.map((k) => trReward(k).text)).toEqual([
      '精确匹配：1881 和 1881，奖励 1',
      '答案 47，答对，奖励 +1（答错是 −1）',
      'F1：「1881 年」对「1881」，奖励 0.667（精确匹配给 0）',
    ]);
    expect(trFmt(2 / 3)).toBe('0.667');
    expect(trFmt(1)).toBe('1');
  });

  it('ReTool gives −1 for a wrong answer, and a rollout with no answer in its last segment throws', () => {
    const gold = TR_ROLLOUTS.retool.gold;
    const segs = TR_ROLLOUTS.search.segs;
    try {
      TR_ROLLOUTS.retool.gold = '46';
      expect(trReward('retool')).toEqual({ value: -1, text: '答案 47，答错，奖励 −1（答错是 −1）' });
      TR_ROLLOUTS.search.segs = segs.slice(0, 4);
      expect(() => trAnswer('search')).toThrow(/no answer/);
    } finally {
      TR_ROLLOUTS.retool.gold = gold;
      TR_ROLLOUTS.search.segs = segs;
    }
  });
});

describe('the panel', () => {
  it('every row says who wrote it, its text and its mask, and the keys sit on the right rows', () => {
    for (const k of TR_KINDS) expect(render(k)).not.toContain('<!--');
    const html = render('search');
    const r = rows(html);
    expect(r.length).toBe(5);
    expect(r[0]).toBe(
      '<li class="trp__row trp__row--policy" data-seg="0"><span class="trp__who">策略</span><span class="trp__text" data-hl="call">&lt;think&gt;先查作者&lt;/think&gt;&lt;search&gt;呐喊 作者&lt;/search&gt;</span><span class="trp__mask trp__mask--on">12 个，进 loss</span></li>',
    );
    expect(r[1]).toBe(
      '<li class="trp__row trp__row--tool" data-seg="1"><span class="trp__who" data-hl="env">检索器</span><span class="trp__text">&lt;information&gt;《呐喊》是鲁迅的小说集。&lt;/information&gt;</span><span class="trp__mask trp__mask--off" data-hl="mask">14 个，掩掉</span></li>',
    );
    expect(r[4]).toBe(
      '<li class="trp__row trp__row--policy" data-seg="4"><span class="trp__who">策略</span><span class="trp__text">&lt;answer&gt;1881&lt;/answer&gt;</span><span class="trp__mask trp__mask--on">3 个，进 loss</span></li>',
    );
  });

  it('the who labels, masks and token counts of all three panels, row by row', () => {
    const seen = TR_KINDS.map((k) =>
      rows(render(k)).map((li) => {
        const who = /<span class="trp__who"[^>]*>([^<]*)</.exec(li)?.[1];
        const mask = /<span class="trp__mask[^>]*>([^<]*)</.exec(li)?.[1];
        return `${who}|${mask}`;
      }),
    );
    expect(seen).toEqual([
      ['策略|12 个，进 loss', '检索器|14 个，掩掉', '策略|6 个，进 loss', '检索器|9 个，掩掉', '策略|3 个，进 loss'],
      ['策略|42 个，进 loss', '解释器|3 个，掩掉', '策略|18 个，进 loss'],
      ['策略|6 个，进 loss', '模拟器|13 个，掩掉', '策略|8 个，进 loss', '模拟器|16 个，掩掉', '策略|4 个，进 loss'],
    ]);
  });

  it('counts the keys: one call per tool call, one env and one mask per tool row, one reward', () => {
    const keys = TR_KINDS.map((k) => {
      const html = render(k);
      return ['call', 'env', 'mask', 'reward'].map((key) => count(html, new RegExp(`data-hl="${key}"`, 'g')));
    });
    expect(keys).toEqual([
      [2, 2, 2, 1],
      [1, 1, 1, 1],
      [2, 2, 2, 1],
    ]);
  });

  it('shows the question with its gold answer, the reward line and the two counts', () => {
    const html = render('zero');
    expect(html).toContain('<p class="trp__task">《呐喊》的作者生于哪一年？标准答案 1881</p>');
    expect(html).toContain('<p class="trp__reward" data-hl="reward">F1：「1881 年」对「1881」，奖励 0.667（精确匹配给 0）</p>');
    expect(TR_KINDS.map((k) => [v(render(k), 'policy'), v(render(k), 'tool')])).toEqual([
      ['21', '23'],
      ['60', '3'],
      ['18', '29'],
    ]);
    expect(render('retool')).toContain('<p class="trp__task">1 到 100 里能被 3 或 5 整除的数有几个？标准答案 47</p>');
  });
});
