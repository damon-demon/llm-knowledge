import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import DraftHeadsPanel from '../../src/components/viz/DraftHeadsPanel';
import { candidateTree, DH_KINDS, DH_SPEC, DH_TOP, dhInput, dhPasses, treeStats } from '../../src/lib/draft-heads';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const html = (k: (typeof DH_KINDS)[number]) => renderToStaticMarkup(<DraftHeadsPanel kind={k} />);
const v = (h: string, key: string) => h.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];

describe('draft-heads data', () => {
  it('the candidate tree combines every candidate of one level with every candidate of the next, numbered level by level', () => {
    expect(candidateTree([2, 2])).toEqual([-1, -1, 0, 0, 1, 1]);
    expect(candidateTree([1, 1])).toEqual([-1, 0]);
    expect(candidateTree([3])).toEqual([-1, -1, -1]);
    expect(candidateTree([2, 1, 2])).toEqual([-1, -1, 0, 1, 2, 2, 3, 3]);
    expect(candidateTree([])).toEqual([]);
  });
  it('nodes and paths: a path ends at a leaf, so a chain has one path and two heads of two candidates have four', () => {
    expect(treeStats(candidateTree([2, 2]))).toEqual({ nodes: 6, paths: 4 });
    expect(treeStats(candidateTree([1, 1]))).toEqual({ nodes: 2, paths: 1 });
    expect(treeStats(candidateTree([3]))).toEqual({ nodes: 3, paths: 3 });
    expect(treeStats(candidateTree([2, 1, 2]))).toEqual({ nodes: 8, paths: 4 });
    // 每层的候选两两组合：路径数是各层候选数的乘积
    for (const sizes of [[2, 2], [3, 2], [2, 3, 2], [1, 4]]) {
      expect(treeStats(candidateTree(sizes)).paths).toBe(sizes.reduce((a, b) => a * b, 1));
    }
  });
  it('what each way of drafting reads: only the separate draft model ignores the hidden state, only Medusa ignores the token and drafts all positions at once', () => {
    expect(DH_KINDS.filter((k) => !DH_SPEC[k].hidden)).toEqual(['draft']);
    expect(DH_KINDS.filter((k) => !DH_SPEC[k].token)).toEqual(['medusa']);
    expect(DH_KINDS.filter((k) => !DH_SPEC[k].chain)).toEqual(['medusa']);
    expect(DH_KINDS.map(dhPasses)).toEqual([2, 1, 2, 2]);
    expect(DH_KINDS.map(dhInput)).toEqual(['token', '隐状态', '隐状态和 token', '隐状态和 token']);
    expect(DH_KINDS.map((k) => DH_SPEC[k].carry)).toEqual([null, null, '特征', '隐状态']);
  });
});

describe('DraftHeadsPanel', () => {
  it('every panel: the three positions, the target model with its hidden state, the token it wrote and two draft boxes', () => {
    for (const k of DH_KINDS) {
      const h = html(k);
      expect(h).toContain(`data-dhx="${k}"`);
      expect(count(h, /class="dhx__pos"/g)).toBe(3);
      expect(h).toContain('目标模型');
      expect(h).toContain('隐状态');
      expect(count(h, /dhx__tok--target/g)).toBe(1);
      expect(count(h, /class="dhx__box"/g)).toBe(2);
      expect(count(h, /data-hl="draft"/g)).toBe(1);
      expect(count(h, /data-hl="input"/g)).toBe(2);
    }
  });
  it('the separate draft model: no arrow from the hidden state, the token goes in, the first draft feeds the second', () => {
    const h = html('draft');
    expect(count(h, /class="dhx__bus"/g)).toBe(0);
    expect(count(h, /class="dhx__feed"/g)).toBe(2);
    expect(count(h, /data-hl="chain"/g)).toBe(2);
    expect(count(h, /class="dhx__carry"/g)).toBe(0);
    expect(count(h, /dhx__tok--draft/g)).toBe(2);
    expect(count(h, /data-hl="tree"/g)).toBe(1);
    expect([v(h, 'input'), v(h, 'passes'), v(h, 'paths'), v(h, 'nodes')]).toEqual(['token', '2', '1', '2']);
    expect(h).toContain(' 次，一个位置一次');
  });
  it('Medusa: the hidden state goes to both heads, no token goes in, the heads do not read each other, and the top two of each head make a tree', () => {
    const h = html('medusa');
    expect(count(h, /class="dhx__bus"/g)).toBe(2);
    expect(count(h, /class="dhx__feed"/g)).toBe(0);
    expect(count(h, /data-hl="chain"/g)).toBe(1);
    expect(count(h, /dhx__tok--draft/g)).toBe(4);
    for (const t of DH_TOP.flat()) expect(h).toContain(`data-tok="${t}"`);
    expect(count(h, /data-hl="tree"/g)).toBe(2);
    // 「很」连到 t+2 的两个候选，t+2 的每个候选连到 t+3 的两个候选
    expect(count(h, /class="dhx__edge"/g)).toBe(2 + 4);
    expect([v(h, 'input'), v(h, 'passes'), v(h, 'paths'), v(h, 'nodes')]).toEqual(['隐状态', '1', '4', '6']);
    expect(h).toContain(' 次，两个头同时出');
  });
  it('EAGLE and MTP: the hidden state and the token go into the first box, the second box reads the first box and the first draft', () => {
    for (const [k, carry, box] of [
      ['eagle', '特征', '草稿层'],
      ['mtp', '隐状态', '模块 2'],
    ] as const) {
      const h = html(k);
      expect(count(h, /class="dhx__bus"/g)).toBe(1);
      expect(count(h, /class="dhx__feed"/g)).toBe(2);
      expect(count(h, /class="dhx__carry"/g)).toBe(1);
      expect(h).toContain(`>${carry}</text>`);
      expect(h).toContain(`>${box}</text>`);
      expect(count(h, /dhx__tok--draft/g)).toBe(2);
      expect(count(h, /data-hl="tree"/g)).toBe(1);
      expect([v(h, 'input'), v(h, 'passes'), v(h, 'paths'), v(h, 'nodes')]).toEqual(['隐状态和 token', '2', '1', '2']);
    }
  });
  it('the thin links have a transparent hit line under them', () => {
    for (const k of DH_KINDS) {
      const h = html(k);
      const lines = count(h, /class="dhx__line"/g) + count(h, /class="dhx__edge"/g);
      expect(count(h, /class="dhx__hit"/g)).toBe(lines);
    }
  });
});
