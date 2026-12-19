import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import AsyncExplorer, { AsyncPlot } from '../../src/components/viz/AsyncExplorer';
import { AR, AR_LENGTHS, AR_TAILS, ARX, arFmt, arPct, arRun, arSimulate, arX, arY, type ArTail } from '../../src/lib/async-rollout';

const render = (tail: ArTail, eta: number, partial: boolean) => renderToStaticMarkup(<AsyncPlot tail={tail} eta={eta} partial={partial} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const readouts = (html: string) => ['T', 'util', 'train', 'stale-mean', 'stale-max', 'stale-tok', 'cross', 'eta'].map((k) => v(html, k));
/** 10px 的字：汉字和全角标点约 10px，其他字符按 6px 估 */
const textW = (s: string) => [...s].reduce((w, c) => w + (/[\u3000-\u9fff\uff00-\uffef]/.test(c) ? 10 : 6), 0);

/** 每种设置的 [用时 T, 按回答的版本差之和（÷ 24 是平均）, 最大版本差, 换了权重的回答数, 按 token 的版本差之和（÷ 96 是平均）] */
const TABLE: Record<string, [number, number, number, number, number]> = {
  'none 0 off': [42, 0, 0, 0, 0],
  'none 0 on': [42, 0, 0, 0, 0],
  'none 1 off': [27, 20, 1, 0, 80],
  'none 1 on': [27, 20, 1, 20, 60],
  'none 2 off': [27, 20, 1, 0, 80],
  'none 2 on': [27, 20, 1, 20, 60],
  'none 3 off': [27, 20, 1, 0, 80],
  'none 3 on': [27, 20, 1, 20, 60],
  'some 0 off': [54, 0, 0, 0, 0],
  'some 0 on': [54, 0, 0, 0, 0],
  'some 1 off': [37, 20, 1, 0, 80],
  'some 1 on': [33, 20, 1, 6, 70],
  'some 2 off': [37, 22, 2, 0, 92],
  'some 2 on': [31, 26, 2, 9, 85],
  'some 3 off': [37, 22, 2, 0, 92],
  'some 3 on': [31, 26, 2, 9, 85],
  'heavy 0 off': [72, 0, 0, 0, 0],
  'heavy 0 on': [72, 0, 0, 0, 0],
  'heavy 1 off': [51, 20, 1, 0, 80],
  'heavy 1 on': [41, 20, 1, 3, 66],
  'heavy 2 off': [39, 30, 2, 0, 117],
  'heavy 2 on': [33, 36, 2, 6, 114],
  'heavy 3 off': [41, 26, 3, 0, 114],
  'heavy 3 on': [32, 37, 3, 6, 119],
};
/** 长尾重、η = 2、partial rollout 开：前 4 个用版本 0 写给第 1 次更新，之后的 batch 都尽量早放，落到上限 2 */
const STALE_HEAVY_2_ON = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2];
const all = AR_TAILS.flatMap((tail) => [0, 1, 2, 3].flatMap((eta) => [false, true].map((partial) => ({ tail, eta, partial, key: `${tail} ${eta} ${partial ? 'on' : 'off'}` }))));

describe('the simulator', () => {
  it('gives the time, staleness and crossings of every setting exactly', () => {
    for (const c of all) {
      const r = arRun(c.tail, c.eta, c.partial);
      const [T, staleSum, staleMax, cross, tokSum] = TABLE[c.key];
      expect([r.T, r.staleness.reduce((a, b) => a + b, 0), r.staleMax, r.cross], c.key).toEqual([T, staleSum, staleMax, cross]);
      expect(r.staleMean).toBeCloseTo(staleSum / 24, 12);
      expect(r.tokStaleMean).toBeCloseTo(tokSum / 96, 12);
      // 24 个请求的长度加起来是 96：利用率就是 96 / (4T)，训练端是 6 × 3 / T
      expect(r.busy).toBe(96);
      expect(r.util).toBeCloseTo(24 / T, 12);
      expect(r.trainUtil).toBeCloseTo(18 / T, 12);
      expect(r.updates.map((u) => u.k)).toEqual([1, 2, 3, 4, 5, 6]);
      expect(r.updates.at(-1)!.t1).toBe(T);
    }
    for (const tail of AR_TAILS) expect(AR_LENGTHS[tail].reduce((a, b) => a + b, 0)).toBe(96);
  });

  it('pins the updates and the weight switches of the heavy tail at η = 1, with partial rollout off and on', () => {
    const off = arRun('heavy', 1, false);
    const on = arRun('heavy', 1, true);
    expect(off.updates.map((u) => [u.t0, u.t1])).toEqual([[9, 12], [12, 15], [21, 24], [30, 33], [39, 42], [48, 51]]);
    expect(off.switches).toEqual([{ t: 12, v: 1 }, { t: 21, v: 2 }, { t: 30, v: 3 }, { t: 39, v: 4 }, { t: 48, v: 5 }]);
    expect(on.updates.map((u) => [u.t0, u.t1])).toEqual([[9, 12], [12, 15], [21, 24], [24, 27], [33, 36], [38, 41]]);
    // 开的时候，新版本一到就换：换的时刻就是那次更新结束的时刻
    expect(on.switches).toEqual(on.updates.slice(0, 5).map((u, i) => ({ t: u.t1, v: i + 1 })));
    // 关的时候要等槽空：第 2 版在 15 格就有了，生成端到 21 格才换上
    expect(off.updates[1].t1).toBe(15);
    expect(off.switches[1].t).toBe(21);
    const some = arRun('some', 1, false);
    expect(some.updates.map((u) => [u.t0, u.t1])).toEqual([[6, 9], [10, 13], [16, 19], [22, 25], [28, 31], [34, 37]]);
    expect(some.switches.map((s) => s.t)).toEqual([10, 16, 22, 28, 34]);
  });

  it('η = 0 is synchronous: no stale data, no generation during an update, the switch changes nothing', () => {
    for (const tail of AR_TAILS) {
      const off = arRun(tail, 0, false);
      const on = arRun(tail, 0, true);
      expect(on.segs).toEqual(off.segs);
      expect(off.segs.every((g) => g.stale === 0 && !g.resumed)).toBe(true);
      for (const u of off.updates) expect(off.segs.some((g) => g.t0 < u.t1 && g.t1 > u.t0)).toBe(false);
    }
    expect(arRun('heavy', 0, false).T).toBe(72);
  });

  it('admits request j only when ⌊j/4⌋ ≤ v + η, and the bound is reached', () => {
    for (const c of all) {
      const r = arRun(c.tail, c.eta, c.partial);
      const first = new Map<number, { t0: number; version: number }>();
      for (const g of r.segs) if (!first.has(g.req)) first.set(g.req, g);
      expect(first.size).toBe(24);
      for (const [j, g] of first) expect(Math.floor(j / 4), `${c.key} request ${j}`).toBeLessThanOrEqual(g.version + c.eta);
      // 版本差不超过 η；循环后面的两个设置钉住上界到得了（长尾重、η = 3）和到不了（长尾中、η = 3、partial 开）的情形
      expect(r.staleMax).toBeLessThanOrEqual(c.eta);
      expect(r.segs.every((g) => g.stale >= 0 && g.stale <= c.eta)).toBe(true);
    }
    expect(arRun('heavy', 3, false).staleMax).toBe(3);
    expect(arRun('some', 3, true).staleMax).toBe(2);
    // η = 1、长尾中：第 8 个请求（第 3 个 batch 的第一个）要等生成端换上版本 1，换的时刻是 10 格
    const r = arRun('some', 1, false);
    expect(r.segs.find((g) => g.req === 8)!.t0).toBe(10);
    expect(r.segs.filter((g) => g.req === 7).at(-1)!.t1).toBeLessThanOrEqual(10);
  });

  it('counts staleness in versions, from the oldest segment of each answer', () => {
    const r = arRun('heavy', 2, true);
    for (const g of r.segs) expect(g.stale).toBe(Math.floor(g.req / 4) - g.version);
    for (let j = 0; j < 24; j++) {
      const own = r.segs.filter((g) => g.req === j);
      expect(r.staleness[j]).toBe(Math.max(...own.map((g) => g.stale)));
      expect(r.staleness[j]).toBe(Math.floor(j / 4) - own[0].version);
    }
    expect(r.staleness).toEqual(STALE_HEAVY_2_ON);
    // 这个设置下按 token 平均比按回答小：接着写的部分用的是新版本
    expect(r.tokStaleMean).toBeLessThan(r.staleMean);
  });

  it('partial rollout off never mixes versions in one answer; on resumes answers under the new weights', () => {
    for (const c of all) {
      const r = arRun(c.tail, c.eta, c.partial);
      if (!c.partial) {
        expect(r.cross).toBe(0);
        expect(r.segs.some((g) => g.resumed)).toBe(false);
        // 换权重的那一格，槽里没有写到一半的回答
        for (const s of r.switches) expect(r.segs.some((g) => g.t0 < s.t && g.t1 > s.t)).toBe(false);
        // 新版本到了以后、换上之前，不放新请求
        const starts = [...new Set(r.segs.map((g) => g.req))].map((j) => r.segs.find((g) => g.req === j)!.t0);
        for (const s of r.switches) {
          const ready = r.updates[s.v - 1].t1;
          expect(starts.some((t0) => t0 >= ready && t0 < s.t), `${c.key} version ${s.v}`).toBe(false);
        }
      } else {
        const resumedReqs = new Set(r.segs.filter((g) => g.resumed).map((g) => g.req));
        expect(resumedReqs.size).toBe(r.cross);
        for (const g of r.segs.filter((x) => x.resumed)) {
          const prev = r.segs.filter((x) => x.req === g.req && x.t1 <= g.t0).at(-1)!;
          expect(prev.t1).toBe(g.t0);
          expect(prev.version).toBeLessThan(g.version);
          expect(r.switches.some((s) => s.t === g.t0 && s.v === g.version)).toBe(true);
        }
      }
    }
    // 没有长尾时打开 partial rollout 不省时间，只是让 20 个回答混了两个版本
    expect([arRun('none', 1, true).T, arRun('none', 1, false).T, arRun('none', 1, true).cross]).toEqual([27, 27, 20]);
  });

  it('rejects a bad η or bad lengths', () => {
    expect(() => arSimulate(AR_LENGTHS.some, -1, false)).toThrow();
    expect(() => arSimulate(AR_LENGTHS.some, 1.5, false)).toThrow();
    expect(() => arSimulate(AR_LENGTHS.some.slice(1), 1, false)).toThrow();
    expect(() => arSimulate([0, ...AR_LENGTHS.some.slice(1)], 1, false)).toThrow();
    // 长度不是整数：守卫拒绝它，而不是跑满上限才报错
    expect(() => arSimulate([2.5, ...AR_LENGTHS.some.slice(1)], 1, false)).toThrow('need 24 positive integer lengths');
    expect(() => arSimulate(AR_LENGTHS.some, 0, false)).not.toThrow();
    // 最多跑几格：长尾重、η = 0 正好要 72 格
    expect(() => arSimulate(AR_LENGTHS.heavy, 0, false, 71)).toThrow();
    expect(arSimulate(AR_LENGTHS.heavy, 0, false, 72).T).toBe(72);
  });
});

describe('AsyncPlot', () => {
  it('shows the readouts of the setting', () => {
    expect(readouts(render('some', 1, false))).toEqual(['37 格', '64.9%', '48.6%', '0.83', '1', '0.83', '0 / 24', 'η = 1']);
    expect(readouts(render('heavy', 0, false))).toEqual(['72 格', '33.3%', '25.0%', '0.00', '0', '0.00', '0 / 24', 'η = 0']);
    expect(readouts(render('heavy', 3, true))).toEqual(['32 格', '75.0%', '56.3%', '1.54', '3', '1.24', '6 / 24', 'η = 3']);
    expect(readouts(render('heavy', 2, false))).toEqual(['39 格', '61.5%', '46.2%', '1.25', '2', '1.22', '0 / 24', 'η = 2']);
    expect(readouts(render('none', 1, true))).toEqual(['27 格', '88.9%', '66.7%', '0.83', '1', '0.63', '20 / 24', 'η = 1']);
    expect([arPct(1 / 3), arFmt(0.625), arFmt(0)]).toEqual(['33.3%', '0.63', '0.00']);
  });

  it('draws the rows in order, one bar per segment coloured by its version gap, the six updates and the switches', () => {
    const html = render('heavy', 2, true);
    const r = arRun('heavy', 2, true);
    expect([...html.matchAll(/<text class="arx__row"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['槽 1', '槽 2', '槽 3', '槽 4', '训练端']);
    const rects = [...html.matchAll(/<rect class="arx__seg arx__seg--s(\d)( arx__seg--resumed)?" data-slot="(\d)" data-req="(\d+)" data-version="(\d)" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)"/g)];
    expect(rects.length).toBe(r.segs.length);
    rects.forEach((m, i) => {
      const g = r.segs[i];
      expect([Number(m[1]), Boolean(m[2]), Number(m[3]), Number(m[4]), Number(m[5])]).toEqual([g.stale, g.resumed, g.slot, g.req, g.version]);
      expect(Number(m[6])).toBeCloseTo(arX(g.t0) + 0.3, 2);
      expect(Number(m[7])).toBe(arY(g.slot));
      expect(Number(m[8])).toBeCloseTo(arX(g.t1) - arX(g.t0) - 0.6, 2);
    });
    expect([...html.matchAll(/<g class="arx__train" data-k="(\d)" data-hl="util"><rect x="([\d.]+)"[^>]*><\/rect><text x="([\d.]+)"[^>]*>(\d)</g)].map((m) => [m[1], Number(m[2]), Number(m[3]), m[4]])).toEqual(
      r.updates.map((u) => [String(u.k), Number((arX(u.t0) + 0.3).toFixed(2)), Number(((arX(u.t0) + arX(u.t1)) / 2).toFixed(2)), String(u.k)]),
    );
    expect([...html.matchAll(/<line class="arx__switch" data-v="(\d)" x1="([\d.]+)"/g)].map((m) => [Number(m[1]), Number(m[2])])).toEqual(r.switches.map((s) => [s.v, arX(s.t)]));
    // 训练端在第 5 行，槽 1 在最上面
    expect(arY(AR.S)).toBe(ARX.Y0 + 4 * ARX.RH);
    expect(html).toContain(`<rect x="${Number((arX(r.updates[0].t0) + 0.3).toFixed(2))}" y="${arY(4)}"`);
  });

  it('labels the legend and lights stale, partial, util and admit', () => {
    const html = render('heavy', 2, true);
    const r = arRun('heavy', 2, true);
    expect([...html.matchAll(/<text class="arx__name"[^>]*>([^<]*)</g)].map((m) => m[1])).toEqual(['版本差', '0', '1', '2', '3', '换权重以后接着写的部分', '生成端换上新的权重']);
    expect([...html.matchAll(/<g class="arx__key" data-gap="(\d)"( data-hl="stale")?><rect class="arx__seg arx__seg--s(\d)"/g)].map((m) => [m[1], Boolean(m[2]), m[3]])).toEqual([
      ['0', false, '0'],
      ['1', true, '1'],
      ['2', true, '2'],
      ['3', true, '3'],
    ]);
    const resumed = r.segs.filter((g) => g.resumed).length;
    const staleOnly = r.segs.filter((g) => !g.resumed && g.stale > 0).length;
    // 6 个回答换过权重，有的换了两次：接着写的段有 9 段
    expect([resumed, r.cross]).toEqual([9, 6]);
    expect(count(html, /data-hl="partial"/g)).toBe(resumed + 1 + 1);
    expect(count(html, /data-hl="stale"/g)).toBe(staleOnly + 3 + 1);
    expect(count(html, /data-hl="util"/g)).toBe(6 + 1);
    expect(count(html, /data-hl="admit"/g)).toBe(1);
    expect([...html.matchAll(/<p class="arx__row-read" data-hl="(\w+)">/g)].map((m) => m[1])).toEqual(['util', 'stale', 'partial', 'admit']);
    // 版本差是 0、又不是接着写的段不接指针
    expect(count(html, /<rect class="arx__seg arx__seg--s0" data-slot/g)).toBe(r.segs.filter((g) => g.stale === 0 && !g.resumed).length);
    expect(html).toContain('放行：第 j 个请求（j 从 0 数）要 ⌊j/4⌋ ≤ v + η 才开始，v 是生成端的权重版本；现在 ');
    expect(html).toContain('数据过时的程度（版本差）：按回答最旧的一段，平均 ');
  });

  it('keeps every mark inside the board and the legend items apart', () => {
    expect([arX(0), arX(AR.MAXT)]).toEqual([ARX.X0, ARX.X1]);
    expect(() => arX(-1)).toThrow();
    expect(() => arX(AR.MAXT + 1)).toThrow();
    expect(() => arY(5)).toThrow();
    expect(() => arY(0.5)).toThrow();
    // 最长的设置（长尾重、η = 0）正好画满横轴
    expect(Math.max(...all.map((c) => arRun(c.tail, c.eta, c.partial).T))).toBe(AR.MAXT);
    expect(ARX.X0 + textW('版本差')).toBeLessThan(ARX.X0 + 34);
    expect(ARX.X0 + 48 + 3 * 20 + textW('3')).toBeLessThan(ARX.X0 + 124);
    expect(ARX.X0 + 140 + textW('换权重以后接着写的部分')).toBeLessThanOrEqual(ARX.W);
    expect(ARX.LX - textW('训练端')).toBeGreaterThanOrEqual(0);
    expect(ARX.X0 + 5 + textW('生成端换上新的权重')).toBeLessThan(ARX.X1 - textW('时间（格）'));
    expect(arY(AR.S) + ARX.BH + 4 + 10).toBeLessThan(ARX.H - 10);
  });

  it('the explorable starts at the middle tail, η = 1, partial rollout off', () => {
    const html = renderToStaticMarkup(<AsyncExplorer />);
    expect(html).not.toContain('<!--');
    expect(html).toContain('data-tail="some" data-eta="1" data-partial="off"');
    expect([...html.matchAll(/<output[^>]*>([^<]*)<\/output>/g)].map((m) => m[1])).toEqual(['中', '1', '关']);
    expect([...html.matchAll(/<span>([^<]*)<\/span><input type="range" min="(\d)" max="(\d)"/g)].map((m) => m.slice(1).join(' '))).toEqual([
      '长尾 0 2',
      'η（最多落后几个版本） 0 3',
      'partial rollout 0 1',
    ]);
    expect(html).toContain('权重同步和重算 KV cache 的时间都不算。示意。');
    expect(html).toContain('4 个生成槽和训练端的时间线：切换长尾、拖动 η、打开 partial rollout');
  });
});
