import { readFileSync } from 'node:fs';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import CreditExplorer, { CreditPlot } from '../../src/components/viz/CreditExplorer';
import { contrast, parseColor, readTokens } from '../../src/lib/contrast';
import {
  MT_FILL,
  MT_GROUP,
  MT_KINDS,
  MT_MSE_GIGPO,
  MT_MSE_TRAJ,
  MT_SIBLINGS,
  MTX,
  mtBranchAdv,
  mtCells,
  mtCost,
  mtCritic,
  mtCX,
  mtExactMse,
  mtFill,
  mtFmt,
  mtFmt3,
  mtGigpoStep,
  mtMse,
  mtPlay,
  mtRY,
  mtSigns,
  mtStepReturns,
  mtTrajAdv,
  mtTrueAdv,
  mtTrueValue,
  mtTurnGae,
  type MtKind,
} from '../../src/lib/multi-turn-credit';

const OPTS = { lam: 0.5, w: 0.5, m: 1 };
const fmtRows = (cells: number[][]) => cells.map((r) => r.map(mtFmt).join(' '));
const render = (kind: MtKind, o = OPTS) => renderToStaticMarkup(<CreditPlot kind={kind} {...o} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];

describe('the toy search task', () => {
  it('eight action sequences, the state is (turn, documents found) and only two or more documents answer right', () => {
    expect(MT_GROUP).toEqual(['ggg', 'ggb', 'gbg', 'gbb', 'bgg', 'bgb', 'bbg', 'bbb']);
    expect(mtPlay('gbg')).toEqual({ states: [[0, 0], [1, 1], [2, 1]], rewards: [0, 0, 1] });
    expect(MT_GROUP.map((a) => mtPlay(a).rewards[2])).toEqual([1, 1, 1, 0, 1, 0, 0, 0]);
  });

  it('true values and advantages under the uniform policy, and the two states where the query does not matter', () => {
    const S: [number, number][] = [[0, 0], [1, 0], [1, 1], [2, 0], [2, 1], [2, 2]];
    expect(S.map((s) => mtTrueValue(s))).toEqual([0.5, 0.25, 0.75, 0, 0.5, 1]);
    expect(S.map((s) => mtTrueAdv(s, 'g'))).toEqual([0.25, 0.25, 0.25, 0, 0.5, 0]);
    expect(S.map((s) => mtTrueAdv(s, 'b'))).toEqual([-0.25, -0.25, -0.25, 0, -0.5, 0]);
  });
});

describe('the four estimators', () => {
  it('trajectory level: the return minus the group mean, the same number on every turn', () => {
    expect(mtTrajAdv([1, 0, 1, 0])).toEqual([0.5, -0.5, 0.5, -0.5]);
    expect(fmtRows(mtCells('traj', OPTS))).toEqual(['+0.50 +0.50 +0.50', '+0.50 +0.50 +0.50', '+0.50 +0.50 +0.50', '−0.50 −0.50 −0.50', '+0.50 +0.50 +0.50', '−0.50 −0.50 −0.50', '−0.50 −0.50 −0.50', '−0.50 −0.50 −0.50']);
  });

  it('anchor states: two trajectories meeting in one state get opposite step advantages, and states are grouped by value, not by turn', () => {
    // 本页「推导」一节的例子：好差好和差好差在 t = 2 时都处在 (2, 1)，一个选好查询拿到 1，一个选差查询拿到 0
    const step = mtGigpoStep([mtPlay('gbg'), mtPlay('bgb')]);
    expect(step.map((r) => r[2])).toEqual([0.5, -0.5]);
    // 好好好和差差差在 t = 1、2 的状态各只出现一次：组里只有自己，步级优势是 0（按轮次分组会给 ±0.5）
    expect(mtGigpoStep([mtPlay('ggg'), mtPlay('bbb')])).toEqual([[0.5, 0, 0], [-0.5, 0, 0]]);
    expect(mtStepReturns([0, 0, 1], 0.5)).toEqual([0.25, 0.5, 1]);
    expect(fmtRows(mtCells('gigpo', OPTS))).toEqual(['+0.50 +0.25 0', '+0.50 +0.25 0', '+0.50 +0.25 +0.50', '−0.50 −0.75 −0.50', '+0.50 +0.75 +0.50', '−0.50 −0.25 −0.50', '−0.50 −0.25 0', '−0.50 −0.25 0']);
  });

  it('turn-level GAE: λ = 1 is the return minus V, λ = 0 is one TD error, discounting is per turn and nothing is bootstrapped after the last turn', () => {
    expect(mtTurnGae([0, 0, 1], [0.5, 0.5, 0.5], 1, 1)).toEqual([0.5, 0.5, 0.5]);
    expect(mtTurnGae([0, 0, 1], [0.5, 0.5, 0.5], 1, 0)).toEqual([0, 0, 0.5]);
    const a = mtTurnGae([0, 0, 1], [0.5, 0.25, 0.5], 0.9, 0.5);
    // δ = (0.9·0.25 − 0.5, 0.9·0.5 − 0.25, 1 − 0.5) = (−0.275, 0.2, 0.5)；A₂ = 0.5，A₁ = 0.2 + 0.45·0.5，A₀ = −0.275 + 0.45·A₁
    expect(a[2]).toBeCloseTo(0.5, 12);
    expect(a[1]).toBeCloseTo(0.425, 12);
    expect(a[0]).toBeCloseTo(-0.08375, 12);
    expect([0, 0.5, 1].map((w) => mtCritic([2, 2], w))).toEqual([1, 0.75, 0.5]);
    expect(fmtRows(mtCells('gae', OPTS))).toEqual(['+0.25 +0.25 +0.25', '+0.25 +0.25 +0.25', '+0.19 +0.13 +0.50', '−0.06 −0.38 −0.50', '+0.06 +0.38 +0.50', '−0.19 −0.13 −0.50', '−0.25 −0.25 −0.25', '−0.25 −0.25 −0.25']);
    expect(fmtRows(mtCells('gae', { lam: 0, w: 0, m: 1 }))).toEqual(['+0.25 +0.25 0', '+0.25 +0.25 0', '+0.25 −0.25 +0.50', '+0.25 −0.25 −0.50', '−0.25 +0.25 +0.50', '−0.25 +0.25 −0.50', '−0.25 −0.25 0', '−0.25 −0.25 0']);
  });

  it('branching: the own return minus the mean of m siblings from the same state, drawn from one fixed pseudo-random stream', () => {
    expect(mtBranchAdv(1, [0, 1])).toBe(0.5);
    expect(MT_SIBLINGS[0].map((r) => r.slice(0, 2))).toEqual([['ggb', 'bbg'], ['gg', 'bg'], ['b', 'g']]);
    expect(MT_SIBLINGS[4].map((r) => r.slice(0, 2))).toEqual([['bgg', 'bgg'], ['bb', 'gb'], ['g', 'b']]);
    expect(MT_SIBLINGS.every((rows) => rows.every((r, t) => r.length === 4 && r.every((c) => c.length === 3 - t)))).toBe(true);
    expect(fmtRows(mtCells('branch', OPTS))).toEqual(['0 0 0', '0 0 0', '+1.00 0 +1.00', '0 −1.00 −1.00', '0 +1.00 0', '−1.00 0 0', '0 0 0', '0 0 0']);
    expect(fmtRows(mtCells('branch', { ...OPTS, m: 4 }))[4]).toBe('+0.50 +0.75 +0.50');
  });
});

describe('the readouts', () => {
  it('counts the cells with the right sign over the 20 whose true advantage is not 0, and the non-zero ones among the other 4', () => {
    const s = (kind: MtKind, o = OPTS) => {
      const r = mtSigns(mtCells(kind, o));
      return [r.ok, r.n, r.flatNonZero, r.flat];
    };
    expect(s('traj')).toEqual([16, 20, 4, 4]);
    expect(s('gigpo')).toEqual([16, 20, 0, 4]);
    expect([1, 2, 3, 4].map((m) => s('branch', { ...OPTS, m })[0])).toEqual([6, 12, 13, 13]);
    expect(s('gae', { lam: 0, w: 0, m: 1 })).toEqual([20, 20, 0, 4]);
    expect(s('gae', { lam: 0, w: 1, m: 1 })).toEqual([4, 20, 4, 4]);
    expect(s('gae', OPTS)).toEqual([16, 20, 4, 4]);
  });

  it('the exact mean squared errors: 5/32 and 5119/49152 for G = 8, 1/8 and 19/192 for G = 2', () => {
    expect(mtExactMse('traj', OPTS)).toBeCloseTo(5 / 32, 12);
    expect(mtExactMse('gigpo', OPTS)).toBeCloseTo(5119 / 49152, 12);
    expect([MT_MSE_TRAJ, MT_MSE_GIGPO]).toEqual([5 / 32, 5119 / 49152]);
    expect(mtExactMse('traj', OPTS, 2)).toBeCloseTo(1 / 8, 12);
    expect(mtExactMse('gigpo', OPTS, 2)).toBeCloseTo(19 / 192, 12);
    expect(mtMse('traj', OPTS)).toBe(MT_MSE_TRAJ);
    expect(mtMse('gigpo', OPTS)).toBe(MT_MSE_GIGPO);
  });

  it('the error of branching falls with m: 7/24, 19/96, 1/6, 29/192', () => {
    const got = [1, 2, 3, 4].map((m) => mtMse('branch', { ...OPTS, m }));
    [7 / 24, 19 / 96, 1 / 6, 29 / 192].forEach((x, i) => expect(got[i]).toBeCloseTo(x, 12));
  });

  it('GAE over the whole grid of λ and w', () => {
    const want = [
      [0, 25 / 6144, 7 / 384, 99 / 2048, 5 / 48],
      [1 / 192, 805 / 98304, 43 / 2048, 4973 / 98304, 83 / 768],
      [1 / 48, 529 / 24576, 49 / 1536, 1481 / 24576, 23 / 192],
      [3 / 64, 4333 / 98304, 313 / 6144, 2535 / 32768, 107 / 768],
      [1 / 12, 233 / 3072, 5 / 64, 313 / 3072, 1 / 6],
    ];
    [0, 0.25, 0.5, 0.75, 1].forEach((w, i) => [0, 0.25, 0.5, 0.75, 1].forEach((lam, j) => expect(mtMse('gae', { lam, w, m: 1 })).toBeCloseTo(want[i][j], 12)));
  });

  it('formats signed values symmetrically with a real minus sign, and names the cost of each estimator', () => {
    expect([0.125, -0.125, 0, -0.001, 1, -0.0625].map(mtFmt)).toEqual(['+0.13', '−0.13', '0', '0', '+1.00', '−0.06']);
    expect(mtFmt3(5 / 32)).toBe('0.156');
    expect(MT_KINDS.map((k) => mtCost(k, 2))).toEqual(['不加 rollout，不要 critic', '不加 rollout，按状态分组', '要训一个 critic', '每条轨迹多跑 12 轮，要能从中间状态分叉']);
  });
});

describe('the heat map', () => {
  it('every cell sits in its row and column, with its state, query, value and sign class', () => {
    for (const k of MT_KINDS) for (const o of [OPTS, { lam: 0, w: 0, m: 1 }, { lam: 1, w: 1, m: 4 }]) expect(render(k, o)).not.toContain('<!--');
    const html = render('gigpo');
    const cells = [...html.matchAll(/<g class="mtc__cell mtc__cell--(\w+)( mtc__cell--flat)?" data-t="(\d)" data-a="([^"]*)"><rect x="([\d.]+)" y="([\d.]+)"[^>]*data-hl="gigpo"><\/rect><text class="mtc__st"[^>]*>([^<]*)<\/text>/g)].map((m) => [m[1], m[2] ? 'flat' : '', m[3], m[4], m[5], m[6], m[7]]);
    expect(cells.length).toBe(24);
    expect(cells.slice(0, 3)).toEqual([
      ['pos', '', '0', '+0.50', String(mtCX(0)), String(mtRY(0)), 'h=0 · 好'],
      ['pos', '', '1', '+0.25', String(mtCX(1)), String(mtRY(0)), 'h=1 · 好'],
      ['zero', 'flat', '2', '0', String(mtCX(2)), String(mtRY(0)), 'h=2 · 好'],
    ]);
    expect(cells[11]).toEqual(['neg', '', '2', '−0.50', String(mtCX(2)), String(mtRY(3)), 'h=1 · 差']);
    expect(cells[23]).toEqual(['zero', 'flat', '2', '0', String(mtCX(2)), String(mtRY(7)), 'h=0 · 差']);
    expect(cells.filter((c) => c[1] === 'flat').map((c) => c[6])).toEqual(['h=2 · 好', 'h=2 · 差', 'h=0 · 好', 'h=0 · 差']);
    // 虚线框标的是真实优势是 0 的格子，和这种估计给了多少无关
    expect(MT_KINDS.map((k) => count(render(k), /mtc__cell--flat/g))).toEqual([4, 4, 4, 4]);
  });

  it('the rows are labelled by their queries with the return on the right, and the opacity grows with the size of the value', () => {
    const html = render('traj');
    expect([...html.matchAll(/<text class="mtc__lab"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['好好好', '好好差', '好差好', '好差差', '差好好', '差好差', '差差好', '差差差']);
    expect([...html.matchAll(/<text class="mtc__r"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['1', '1', '1', '0', '1', '0', '0', '0']);
    expect([...html.matchAll(/<text class="mtc__head"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['走法', 't = 0', 't = 1', 't = 2', 'R']);
    expect([0, 0.25, 0.5, 1, 2].map(mtFill)).toEqual([0.1, 0.175, 0.25, 0.4, 0.4]);
    expect(count(html, /fill-opacity="0.25"/g)).toBe(24);
    expect(count(render('branch'), /fill-opacity="0.4"/g)).toBe(6);
    expect(count(render('branch'), /fill-opacity=/g)).toBe(6);
    expect(count(render('branch'), /<g class="mtc__cell mtc__cell--zero/g)).toBe(18);
  });

  it('the readouts light with the cells under the current key, and the cost row does not', () => {
    for (const kind of MT_KINDS) {
      const html = render(kind);
      expect(count(html, new RegExp(`data-hl="${kind}"`, 'g')), kind).toBe(27);
      expect(count(html, /data-hl="/g), kind).toBe(27);
    }
    const html = render('traj');
    expect([v(html, 'sign'), v(html, 'flat'), v(html, 'mse'), v(html, 'cost')]).toEqual(['16 / 20', '4 / 4', '0.156', '不加 rollout，不要 critic']);
    const b = render('branch', { ...OPTS, m: 3 });
    expect([v(b, 'sign'), v(b, 'mse'), v(b, 'cost')]).toEqual(['13 / 20', '0.167', '每条轨迹多跑 18 轮，要能从中间状态分叉']);
  });

  it('the value stays readable on the most opaque cell, accent or warning, in both themes', () => {
    const css = readFileSync('src/styles/tokens.css', 'utf8');
    for (const sel of [':root', "html[data-theme='dark']"]) {
      const t = readTokens(css, sel);
      for (const c of ['--accent', '--warn']) {
        const [r, g, b] = parseColor(t[c]);
        expect(contrast(t['--text'], `rgba(${r}, ${g}, ${b}, ${MT_FILL.MAX})`, t['--surface']), `${sel} ${c}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it('the last row and the return column stay inside the board', () => {
    expect(mtRY(7) + MTX.CH).toBeLessThanOrEqual(MTX.H - 4);
    expect(mtCX(2) + MTX.CW).toBeLessThan(MTX.RX - 8);
    expect(MTX.RX + 8).toBeLessThanOrEqual(MTX.W);
  });

  it('the explorable starts at the trajectory level with λ 0.5, w 0.5 and one sibling', () => {
    const html = renderToStaticMarkup(<CreditExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-kind="traj" data-lam="0.5" data-w="0.5" data-m="1"');
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['轨迹级（GRPO）', '0.5', '0.5', '1']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d)" max="(\d)"/g)].map((m) => m.slice(1).join(' '))).toEqual(['做法 0 3', 'λ（GAE） 0 4', 'critic 的误差 w（GAE） 0 4', '兄弟分支数 m（分叉） 1 4']);
    expect(html).toContain('轨迹级：组里 8 条的回报减去组内平均');
  });
});
