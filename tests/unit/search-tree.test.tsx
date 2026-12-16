import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import SearchTree from '../../src/components/viz/SearchTree';
import { beamSearch, bestOfN, BON_SAMPLES, CORRECT, LEAVES, mctsAfter, mctsIterate, prefixScore, sFmt, ST, ST_H, stX, uctScore } from '../../src/lib/search-tree';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('search-tree data', () => {
  it('prefix scores take the min of the step scores; the best full solution is b1x', () => {
    expect(LEAVES.map(prefixScore)).toEqual([0.3, 0.4, 0.5, 0.2, 0.7, 0.5, 0.3, 0.1]);
    expect(bestOfN(LEAVES)).toBe('b1x');
    expect(bestOfN(BON_SAMPLES)).toBe('b1x');
    expect(CORRECT.has('b1x')).toBe(true);
  });
  it('beam width 1 is greedy and ends wrong; width 2 finds the best; a wide enough beam is exhaustive', () => {
    expect(beamSearch(1).kept).toEqual([['a'], ['a1'], ['a1y']]);
    expect(CORRECT.has(beamSearch(1).best)).toBe(false);
    expect(beamSearch(2).kept).toEqual([['a', 'b'], ['a1', 'b1'], ['b1x', 'b1y']]);
    expect(beamSearch(2).expanded[2]).toEqual(['a1x', 'a1y', 'b1x', 'b1y']);
    expect(beamSearch(8).best).toBe(bestOfN(LEAVES));
  });
  it('UCT picks unvisited children first, and a larger c favours the less visited one', () => {
    expect(uctScore(0.9, 0, 5)).toBe(Infinity);
    const s = mctsAfter(5);
    expect(s.n).toEqual({ '': 5, a: 3, b: 2, a1: 1, a2: 1, b1: 1 });
    const qa = s.w.a / s.n.a;
    const qb = s.w.b / s.n.b;
    expect(qa).toBeGreaterThan(qb);
    // c = 0 只看平均价值，选 a；c = 1 时 b 访问得少，探索项更大，选 b
    expect(uctScore(qa, 3, 5, 0)).toBeGreaterThan(uctScore(qb, 2, 5, 0));
    expect(uctScore(qa, 3, 5, 1)).toBeLessThan(uctScore(qb, 2, 5, 1));
    expect(uctScore(qa, 3, 5, 1)).toBeCloseTo(1.4658, 4);
    expect(uctScore(qb, 2, 5, 1)).toBeCloseTo(1.5971, 4);
  });
  it('the sixth MCTS iteration selects b, expands the unvisited b2, values it at .3 and backs it up', () => {
    const s = mctsAfter(5);
    const step = mctsIterate(s);
    expect(step.path).toEqual(['b', 'b2']);
    expect(step.uct[1].b2).toBe(Infinity);
    expect(step.value).toBe(0.3);
    expect([s.n[''], s.n.b, s.n.b2]).toEqual([6, 3, 1]);
    expect(s.w.b / s.n.b).toBeCloseTo(1.7 / 3, 12);
    expect(sFmt(s.w.b / s.n.b)).toBe('.57');
  });
  it('leaves sit 22 apart and every parent sits between its two children', () => {
    expect([stX('a1x'), stX('b2y')]).toEqual([11, 165]);
    expect([stX(''), stX('a'), stX('b')]).toEqual([88, 44, 132]);
    expect(stX('b2') + ST.NODE_W / 2 + 4).toBeLessThan(ST.W); // 回传箭头在画板里
    expect(ST.MARK_Y + 12).toBeLessThan(ST_H);
  });
});

describe('SearchTree', () => {
  it('Best-of-N: four sampled leaves scored by the min, the .7 one picked', () => {
    const out = renderToStaticMarkup(<SearchTree kind="bon" />);
    expect(out).toContain('<div class="bbm" data-bbm="bon">');
    expect(count(out, /class="bbm__mark bbm__mark--score" data-hl="score"/g)).toBe(4);
    expect(count(out, /bbm__node--ghost/g)).toBe(4);
    expect(count(out, /class="viz-block viz-tone-accent bbm__node bbm__node--on"/g)).toBe(1);
    expect(out).toContain('<p class="bbm__row" data-hl="score">4 条完整解答的分（步级分取 min）：.3、.2、.7、.1</p>');
    expect(out).toContain('<p>选中 .7 那条：答对</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('beam search: six kept nodes, four pruned, the children of the pruned ones never expanded', () => {
    const out = renderToStaticMarkup(<SearchTree kind="beam" />);
    expect(count(out, /class="viz-block viz-tone-accent bbm__node bbm__node--on" data-hl="keep"/g)).toBe(6);
    expect(count(out, /bbm__node--pruned/g)).toBe(4);
    expect(count(out, /bbm__node--ghost/g)).toBe(4);
    expect(out).toContain('<p>宽度 1（贪心）：.9 → .8 → .4，答错</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('MCTS: visit counts and values, four UCT scores, the new node and the backup arrow', () => {
    const out = renderToStaticMarkup(<SearchTree kind="mcts" />);
    expect(out).toContain('>N=5</text>');
    expect(out).toContain('>3/.73</text>');
    expect(out).toContain('>2/.7</text>');
    expect(out).toContain('>估 .3</text>');
    expect(count(out, /class="bbm__uct" data-hl="uct"/g)).toBe(4);
    expect(out).toContain('>∞</text>');
    expect(out).toContain('<g class="bbm__back" data-hl="backup">');
    expect(out).toContain('UCT：左 1.47、右 1.60，选右');
    expect(out).toContain('右边的 N 从 2 变成 3，Q 从 .7 变成 .57');
    expect(out).not.toContain('<!-- -->');
  });
});
