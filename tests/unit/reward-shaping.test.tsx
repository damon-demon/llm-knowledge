import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { ShapingPlot } from '../../src/components/viz/ShapingExplorer';
import {
  SH_BONUS,
  SH_GAMMA,
  SH_GOAL,
  SH_K,
  SH_KINDS,
  SH_S,
  SH_START,
  SHX,
  shChanged,
  shCX,
  shCY,
  shDist,
  shFmt,
  shGamma,
  shK,
  shNext,
  shPath,
  shPhi,
  shPow,
  shReadout,
  shResult,
  shReward,
  shSolve,
} from '../../src/lib/reward-shaping';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const range = (n: number) => Array.from({ length: n }, (_, i) => i);
const KS = range(Math.round((SH_K.MAX - SH_K.MIN) / SH_K.STEP) + 1).map(shK);
const GAMMAS = range(Math.round((SH_GAMMA.MAX - SH_GAMMA.MIN) / SH_GAMMA.STEP) + 1).map(shGamma);

describe('the gridworld', () => {
  it('moves one cell, stays put at a wall, and stops at the goal; the start is 4 steps below the goal', () => {
    expect([0, 1, 2, 3].map((a) => shNext(SH_START, a))).toEqual([17, 22, 21, 23]);
    expect([0, 1, 2, 3].map((a) => shNext(0, a))).toEqual([0, 5, 0, 1]);
    expect([0, 1, 2, 3].map((a) => shNext(SH_GOAL, a))).toEqual([2, 2, 2, 2]);
    expect([SH_START, SH_BONUS, SH_GOAL, 20].map(shDist)).toEqual([4, 4, 0, 6]);
    expect(shPhi(SH_START, 0.2)).toBeCloseTo(-0.8, 12);
    expect(KS).toEqual([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]);
    expect(GAMMAS).toEqual([0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]);
  });

  it('without shaping the optimal policy takes a shortest path, so V(s) = γ^(d − 1), and every shortest direction is optimal', () => {
    const { V, best } = shSolve(shReward('none', 0, 0.9), 0.9);
    for (let s = 0; s < SH_S; s++) if (s !== SH_GOAL) expect(V[s], `s=${s}`).toBeCloseTo(0.9 ** (shDist(s) - 1), 10);
    expect(V[SH_GOAL]).toBe(0);
    // 起点只有往上一个最优动作；左下角 (4, 0) 往上和往右一样好
    expect(best[SH_START]).toEqual([true, false, false, false]);
    expect(best[20]).toEqual([true, false, false, true]);
    expect(shPath(best)).toEqual({ path: [22, 17, 12, 7, 2], reached: true });
  });
});

describe('the three kinds of shaping', () => {
  it('a potential Φ = −k·d never changes an optimal action, shifts every V by −Φ(s), and adds −Φ(start) = 4k to the start', () => {
    for (const gamma of GAMMAS) {
      const base = shResult('none', 0, gamma);
      for (const k of KS) {
        const res = shResult('potential', k, gamma);
        expect(res.changed, `k=${k} γ=${gamma}`).toEqual([]);
        expect(res.steps).toBe(4);
        expect(res.original).toBeCloseTo(gamma ** 3, 12);
        for (let s = 0; s < SH_S; s++) expect(res.V[s] - base.V[s], `s=${s}`).toBeCloseTo(-shPhi(s, k), 9);
        for (let s = 0; s < SH_S; s++) for (let a = 0; a < 4; a++) expect(res.Q[s][a] - base.Q[s][a]).toBeCloseTo(-shPhi(s, k), 9);
        expect(res.shaped).toBeCloseTo(gamma ** 3 + 4 * k, 9);
      }
    }
  });

  it('a repeatable bonus makes the start circle round it exactly when k > γ²(1 − γ²), with V′ = γk/(1 − γ²) and an original return of 0', () => {
    let farms = 0;
    for (const gamma of GAMMAS) {
      for (const k of KS) {
        const res = shResult('bonus', k, gamma);
        const farm = k > gamma ** 2 * (1 - gamma ** 2);
        expect(res.reached, `k=${k} γ=${gamma}`).toBe(!farm);
        if (farm) {
          farms++;
          // 第 2 步走到奖励格，之后在它和上面一格之间来回
          expect(res.path).toEqual([22, 17, SH_BONUS, 11, SH_BONUS]);
          expect(res.original).toBe(0);
          expect(res.shaped).toBeCloseTo((gamma * k) / (1 - gamma ** 2), 9);
        } else {
          expect(res.steps).toBe(4);
          expect(res.shaped).toBeCloseTo(gamma ** 3, 9);
        }
      }
    }
    expect(farms).toBe(65);
  });

  it('at γ = 0.9 a bonus of 0.15 already changes two cells next to it, and 0.2 changes 14 cells and the start', () => {
    expect(shResult('bonus', 0.15, 0.9).changed).toEqual([15, 21]);
    expect(shResult('bonus', 0.15, 0.9).path).toEqual([22, 17, 12, 7, 2]);
    expect(shResult('bonus', 0.2, 0.9).changed).toEqual([5, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22]);
    expect(shResult('bonus', 0, 0.9).changed).toEqual([]);
  });

  it('compares whole sets of optimal actions, not just the first one', () => {
    const base = shSolve(shReward('none', 0, 0.9), 0.9).best;
    const b = shSolve(shReward('bonus', 0.15, 0.9), 0.9).best;
    // (4, 1)：不加时往上、往右一样好；有奖励格以后只剩往上（经过奖励格），第一个最优动作没变
    expect(base[21]).toEqual([true, false, false, true]);
    expect(b[21]).toEqual([true, false, false, false]);
    expect(shChanged(b, base)).toContain(21);
  });
});

describe('the readouts', () => {
  it('reads out the three kinds at k = 0.2 and γ = 0.9', () => {
    const none = shReadout(shResult('none', 0.2, 0.9));
    expect(none.map((r) => r.val)).toEqual(['0', '4', '0.729', '0.729']);
    expect(none.map((r) => r.key)).toEqual(['same', 'path', null, null]);
    const pot = shReadout(shResult('potential', 0.2, 0.9));
    expect(pot.map((r) => r.val)).toEqual(['0', '4', '0.729', '1.529']);
    expect(pot[2].pre).toContain('γ³ = ');
    expect(pot[3].key).toBe('phi');
    expect(pot[3].post).toBe(' = 原始回报 − Φ(起点) = 0.729 + 0.8');
    const bonus = shReadout(shResult('bonus', 0.2, 0.9));
    expect(bonus.map((r) => r.val)).toEqual(['14', '2', '0', '0.947']);
    expect(bonus[1].post).toBe(' 步走到奖励格，之后在它和上面一格之间来回');
    expect(bonus[3].key).toBe('bonus');
    expect(bonus[3].post).toBe(' = γk/(1 − γ²)，每两步领一次奖励格');
    const small = shReadout(shResult('bonus', 0.15, 0.9));
    expect(small.map((r) => r.val)).toEqual(['2', '4', '0.729', '0.729']);
    expect(small[3].post).toBe('，和原始回报一样（这条路不经过奖励格）');
    expect([0, 1, 3, 12].map(shPow)).toEqual(['1', 'γ', 'γ³', 'γ¹²']);
    expect(shFmt(-0.0001)).toBe('0');
    expect(shFmt(1.5290000001)).toBe('1.529');
  });
});

describe('the figure', () => {
  it('draws one arrow per optimal action, the values, and the path along the arrows', () => {
    const html = renderToStaticMarkup(<ShapingPlot kind="none" k={0.2} gamma={0.9} />);
    // 第一行 4 个格子各 1 个，下面四行每行 2 + 2 + 1 + 2 + 2
    expect(count(html, /class="shx__arrow"/g)).toBe(40);
    expect(count(html, /class="shx__v"/g)).toBe(24);
    expect(html).toContain(`<polyline class="shx__line" points="${[22, 17, 12, 7, 2].map((s) => `${shCX(s)},${shCY(s) + SHX.AY}`).join(' ')}"`);
    // 轨迹画在箭头和数字下面
    expect(html.indexOf('class="shx__path"')).toBeLessThan(html.indexOf('class="shx__arrow"'));
    expect(read(html, 'shaped')).toBe('0.729');
    expect(html).not.toContain('shx__bonus');
    expect(html).not.toContain('shx__changed');
    const pot = renderToStaticMarkup(<ShapingPlot kind="potential" k={0.2} gamma={0.9} />);
    expect(count(pot, /class="shx__arrow"/g)).toBe(40);
    expect(pot).toContain('>1.529<');
    const bonus = renderToStaticMarkup(<ShapingPlot kind="bonus" k={0.2} gamma={0.9} />);
    expect(count(bonus, /class="shx__ring/g)).toBe(14);
    // 奖励格自己也变了：它的框不填，指针落到下面的奖励格上
    expect(count(bonus, /class="shx__ring shx__ring--bonus"/g)).toBe(1);
    expect(bonus).toContain('>+0.2<');
    expect(read(bonus, 'changed')).toBe('14');
    // 谁是谁：目标格是主色的格子，起点格里写着 V′，起点的箭头往上，奖励格在 (3, 1) 写着 +k，框套在变了的格子上
    const half = SHX.CELL / 2;
    expect(html).toContain(`<rect class="shx__cell shx__cell--goal" x="${shCX(SH_GOAL) - half}" y="${shCY(SH_GOAL) - half}"`);
    expect(count(html, /shx__cell--goal/g)).toBe(1);
    const vText = (s: number, v: string) => `<text class="shx__v" x="${shCX(s)}" y="${shCY(s) + SHX.VY}" text-anchor="middle">${v}</text>`;
    expect(html).toContain(vText(SH_START, '0.729'));
    expect(html).toContain(vText(17, '0.81'));
    expect(pot).toContain(vText(SH_START, '1.529'));
    const [cx, cy] = [shCX(SH_START), shCY(SH_START) + SHX.AY];
    expect(html).toContain(`<g class="shx__arrow"><line x1="${cx}" y1="${cy - SHX.ARROW[0]}" x2="${cx}" y2="${cy - SHX.ARROW[1]}"`);
    expect(html).not.toContain(`<line x1="${cx}" y1="${cy + SHX.ARROW[0]}"`);
    expect(bonus).toContain(`<rect class="shx__bcell" x="${shCX(SH_BONUS) - half + 2}" y="${shCY(SH_BONUS) - half + 2}"`);
    expect(bonus).toContain(`<text class="shx__blab" x="${shCX(SH_BONUS) + half - 5}" y="${shCY(SH_BONUS) - half + 11}" text-anchor="end">+0.2</text>`);
    const ringAt = (h: string, s: number) => h.includes(`x="${shCX(s) - half + 4}" y="${shCY(s) - half + 4}" width="${SHX.CELL - 8}"`);
    expect(ringAt(bonus, SH_START)).toBe(true);
    expect(ringAt(bonus, SH_GOAL)).toBe(false);
    const small = renderToStaticMarkup(<ShapingPlot kind="bonus" k={0.15} gamma={0.9} />);
    expect(ringAt(small, 15) && ringAt(small, 21)).toBe(true);
    expect(ringAt(small, SH_START) || ringAt(small, SH_BONUS)).toBe(false);
    expect(count(small, /class="shx__ring/g)).toBe(2);
    // 横着的箭头也朝对的方向：左下角 (4, 0) 朝右，右下角 (4, 4) 朝左；目标和起点的字写在各自的格子上
    const [lx, rx] = [shCX(20), shCX(24)];
    const ay = (s: number) => shCY(s) + SHX.AY;
    expect(html).toContain(`<line x1="${lx + SHX.ARROW[0]}" y1="${ay(20)}" x2="${lx + SHX.ARROW[1]}" y2="${ay(20)}"`);
    expect(html).toContain(`<line x1="${rx - SHX.ARROW[0]}" y1="${ay(24)}" x2="${rx - SHX.ARROW[1]}" y2="${ay(24)}"`);
    expect(html).not.toContain(`<line x1="${lx - SHX.ARROW[0]}" y1="${ay(20)}"`);
    expect(html).toContain(`<text class="shx__lab shx__lab--goal" x="${shCX(SH_GOAL)}" y="${shCY(SH_GOAL) + 4}" text-anchor="middle">目标</text>`);
    expect(html).toContain(`<text class="shx__lab" x="${shCX(SH_START) - half + 5}" y="${shCY(SH_START) - half + 11}">起点</text>`);
    for (const h of [html, pot, bonus]) expect(h).not.toContain('<!--');
  });

  it('links the cells, the path and the readouts by key, with a transparent hit path on the thin line', () => {
    const keys = (html: string) => Object.fromEntries(['same', 'path', 'phi', 'bonus'].map((k) => [k, count(html, new RegExp(`data-hl="${k}"`, 'g'))]));
    expect(keys(renderToStaticMarkup(<ShapingPlot kind="none" k={0.2} gamma={0.9} />))).toEqual({ same: 1, path: 2, phi: 0, bonus: 0 });
    expect(keys(renderToStaticMarkup(<ShapingPlot kind="potential" k={0.2} gamma={0.9} />))).toEqual({ same: 1, path: 2, phi: 1, bonus: 0 });
    const bonus = renderToStaticMarkup(<ShapingPlot kind="bonus" k={0.2} gamma={0.9} />);
    expect(keys(bonus)).toEqual({ same: 2, path: 2, phi: 0, bonus: 2 });
    expect(count(bonus, /class="shx__hit"/g)).toBe(1);
  });

  it('keeps every arrow inside its cell and every cell inside the board', () => {
    const half = SHX.CELL / 2;
    expect(shCX(0) - half).toBe(SHX.X0);
    expect(shCX(4) + half).toBeLessThanOrEqual(SHX.W - SHX.X0);
    expect(shCY(24) + half).toBeLessThanOrEqual(SHX.H - SHX.Y0);
    // 往上的箭头尖：中心往上 AY，再画 ARROW[1] 和 4 的箭头
    expect(-SHX.AY + SHX.ARROW[1] + 4).toBeLessThan(half - 2);
    expect(SHX.AY + SHX.ARROW[1] + 4).toBeLessThan(SHX.VY - 7);
    expect(SHX.VY).toBeLessThan(half - 2);
    for (const kind of SH_KINDS) expect(shResult(kind, 0.5, 0.95).path.length).toBeLessThanOrEqual(10);
  });
});
