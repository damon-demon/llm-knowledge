import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import RingAttnStepper, { RING_STEPS, RingAttnFigure } from '../../src/components/viz/RingAttnStepper';
import { CR_KINDS, CR_LAYOUTS, CR_N, CR_STEP_COUNT, CRX, crChunks, crCum, crKind, crList, crOwner, crReadouts, crRound, crSrc, crState, crTime, crWork, crxBar, crxCell, crxTri, type CrCount, type CrKind, type CrLayout } from '../../src/lib/cp-ring';

const render = (step: number) => renderToStaticMarkup(<RingAttnFigure step={step} />);
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => new RegExp(`data-v="${key}">([^<]*)<`).exec(html)?.[1];
const range = (n: number) => Array.from({ length: n }, (_, i) => i);
const cnt = (full: number, diag: number, skip: number): CrCount => ({ full, diag, skip });
const TAG = { contig: 'c', headtail: 'h' } as const;
// 图下的说明：要算的格子和条是卡的颜色，条的两段，时间不算传输，图里没画的做法
const NOTE = '示意：4 张卡、序列切成 8 块，每格是一块 query 对一块 key 的分数，行号旁的色块是这一行的 query 在哪张卡上，要算的格子和条的颜色同它。每根条前一段是整块（每块记 1），后面淡一些的一段是对角块（每块记 1/2）。块数都是数出来的；对角块记半块、每轮的时间按最忙的卡算是本页的规则（块里有 c 个 token 时对角块要算 c(c + 1)/2 个分数，c 大时约一半）。时间只数计算、不算传输（第 2 步说了传输藏得住的条件）。图里只有 Ring Attention：Llama 3 先 all-gather K、V，不绕环；Ulysses 和 Striped Attention 都不在图里。';
// torch 2.12.0 和 2.15.0 的私有类 _HeadTailLoadBalancer(16, 4, "cpu")._generate_indices() 的结果（solutions/distributed/test_context_parallel.py 在两个版本上调用它核对，一样）：16 个 token 分给 4 张卡，每卡 4 个；这里只写成常数，不 import torch
const TORCH_HEAD_TAIL_16_4 = [0, 1, 14, 15, 2, 3, 12, 13, 4, 5, 10, 11, 6, 7, 8, 9];
// 每一步的读数，「键=值」用「|」隔开；第 0 步是一共要算的，之后是 ring 的第 0 到 3 轮（c 按顺序切，h 头尾配对，每个值是 GPU 0 到 GPU 3）
const TABLE = [
  'full-c-sum=1 / 5 / 9 / 13|full-h-sum=7 / 7 / 7 / 7|diag-c-sum=2 / 2 / 2 / 2|diag-h-sum=2 / 2 / 2 / 2|work-c=2 / 6 / 10 / 14|work-h=8 / 8 / 8 / 8|time-c=14|time-h=8|skip-c-sum=13 / 9 / 5 / 1|skip-h-sum=7 / 7 / 7 / 7',
  'src=0 / 1 / 2 / 3|full-c=1 / 1 / 1 / 1|full-h=1 / 1 / 1 / 1|diag-c=2 / 2 / 2 / 2|diag-h=2 / 2 / 2 / 2|skip-c=1 / 1 / 1 / 1|skip-h=1 / 1 / 1 / 1|full-c-sum=1 / 1 / 1 / 1|full-h-sum=1 / 1 / 1 / 1|diag-c-sum=2 / 2 / 2 / 2|diag-h-sum=2 / 2 / 2 / 2|work-c=2 / 2 / 2 / 2|work-h=2 / 2 / 2 / 2|time-c=2|time-h=2',
  'src=3 / 0 / 1 / 2|full-c=0 / 4 / 4 / 4|full-h=2 / 2 / 2 / 2|diag-c=0 / 0 / 0 / 0|diag-h=0 / 0 / 0 / 0|skip-c=4 / 0 / 0 / 0|skip-h=2 / 2 / 2 / 2|full-c-sum=1 / 5 / 5 / 5|full-h-sum=3 / 3 / 3 / 3|diag-c-sum=2 / 2 / 2 / 2|diag-h-sum=2 / 2 / 2 / 2|work-c=2 / 6 / 6 / 6|work-h=4 / 4 / 4 / 4|time-c=6|time-h=4',
  'src=2 / 3 / 0 / 1|full-c=0 / 0 / 4 / 4|full-h=2 / 2 / 2 / 2|diag-c=0 / 0 / 0 / 0|diag-h=0 / 0 / 0 / 0|skip-c=4 / 4 / 0 / 0|skip-h=2 / 2 / 2 / 2|full-c-sum=1 / 5 / 9 / 9|full-h-sum=5 / 5 / 5 / 5|diag-c-sum=2 / 2 / 2 / 2|diag-h-sum=2 / 2 / 2 / 2|work-c=2 / 6 / 10 / 10|work-h=6 / 6 / 6 / 6|time-c=10|time-h=6',
  'src=1 / 2 / 3 / 0|full-c=0 / 0 / 0 / 4|full-h=2 / 2 / 2 / 2|diag-c=0 / 0 / 0 / 0|diag-h=0 / 0 / 0 / 0|skip-c=4 / 4 / 4 / 0|skip-h=2 / 2 / 2 / 2|full-c-sum=1 / 5 / 9 / 13|full-h-sum=7 / 7 / 7 / 7|diag-c-sum=2 / 2 / 2 / 2|diag-h-sum=2 / 2 / 2 / 2|work-c=2 / 6 / 10 / 14|work-h=8 / 8 / 8 / 8|time-c=14|time-h=8',
];
// 网格每一格在每一步的状态：a 全画（第 0 步）、n 本轮、d 之前的轮、t 还没轮到；每步 8 行（q = 0 到 7），每行 8 个字（k = 0 到 7）
const STATES: Record<CrLayout, string[]> = {
  contig: [
    'aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa',
    'nntttttt nntttttt ttnntttt ttnntttt ttttnntt ttttnntt ttttttnn ttttttnn',
    'ddttttnn ddttttnn nnddtttt nnddtttt ttnnddtt ttnnddtt ttttnndd ttttnndd',
    'ddttnndd ddttnndd ddddttnn ddddttnn nnddddtt nnddddtt ttnndddd ttnndddd',
    'ddnndddd ddnndddd ddddnndd ddddnndd ddddddnn ddddddnn nndddddd nndddddd',
  ],
  headtail: [
    'aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa aaaaaaaa',
    'nttttttn tnttttnt ttnttntt tttnnttt tttnnttt ttnttntt tnttttnt nttttttn',
    'dttnnttd ndttttdn tndttdnt ttnddntt ttnddntt tndttdnt ndttttdn dttnnttd',
    'dtnddntd ddtnntdd nddttddn tnddddnt tnddddnt nddttddn ddtnntdd dtnddntd',
    'dnddddnd ddnddndd dddnnddd nddddddn nddddddn dddnnddd ddnddndd dnddddnd',
  ],
};
const table = (step: number) => Object.entries(crReadouts(step)).map(([k, x]) => `${k}=${x}`).join('|');

describe('the causal ring (data)', () => {
  it('the two layouts: GPU r holds chunks 2r, 2r + 1 or r, 2N − 1 − r, every chunk on exactly one GPU; head-tail is torch’s _HeadTailLoadBalancer(16, 4) pattern', () => {
    expect([CR_N, CR_STEP_COUNT, CR_LAYOUTS, CR_KINDS]).toEqual([4, 5, ['contig', 'headtail'], ['full', 'diag', 'skip']]);
    expect(range(4).map((r) => crChunks('contig', r))).toEqual([
      [0, 1],
      [2, 3],
      [4, 5],
      [6, 7],
    ]);
    expect(range(4).map((r) => crChunks('headtail', r))).toEqual([
      [0, 7],
      [1, 6],
      [2, 5],
      [3, 4],
    ]);
    expect(range(8).map((c) => crOwner('contig', c))).toEqual([0, 0, 1, 1, 2, 2, 3, 3]);
    expect(range(8).map((c) => crOwner('headtail', c))).toEqual([0, 1, 2, 3, 3, 2, 1, 0]);
    // 16 个 token 切成 8 块、每块 2 个：torch 给 rank r 的 4 个 token 正好是第 r 块和第 7 − r 块
    for (const r of range(4)) expect([...new Set(TORCH_HEAD_TAIL_16_4.slice(4 * r, 4 * r + 4).map((t) => Math.floor(t / 2)))]).toEqual(crChunks('headtail', r));
    for (const n of range(8).map((i) => i + 1))
      for (const l of CR_LAYOUTS) {
        const all = range(n).flatMap((r) => crChunks(l, r, n));
        expect([...all].sort((x, y) => x - y)).toEqual(range(2 * n));
        for (const r of range(n)) for (const c of crChunks(l, r, n)) expect(crOwner(l, c, n)).toBe(r);
      }
  });

  it('the kinds: k < q is a full block, k = q a diagonal block, k > q is skipped; 28, 8 and 28 of the 8 × 8 grid', () => {
    expect([crKind(7, 0), crKind(2, 1), crKind(3, 3), crKind(0, 7), crKind(1, 2)]).toEqual(['full', 'full', 'diag', 'skip', 'skip']);
    const kinds = range(8).flatMap((q) => range(8).map((k) => crKind(q, k)));
    expect(CR_KINDS.map((k) => kinds.filter((x) => x === k).length)).toEqual([28, 8, 28]);
    expect(crKind(1, 0, 1)).toBe('full');
  });

  it('the ring: in round j GPU r holds the K and V of GPU (r − j) mod N, which it got from GPU r − 1; over N rounds every GPU sees every GPU’s once', () => {
    expect(range(4).map((j) => range(4).map((r) => crSrc(r, j)))).toEqual([
      [0, 1, 2, 3],
      [3, 0, 1, 2],
      [2, 3, 0, 1],
      [1, 2, 3, 0],
    ]);
    for (const n of range(8).map((i) => i + 1))
      for (const r of range(n)) {
        expect(new Set(range(n).map((j) => crSrc(r, j, n))).size).toBe(n);
        expect(crSrc(r, 0, n)).toBe(r);
        // 下一轮 GPU r 手里的，就是这一轮 GPU r − 1 手里的（每轮发给 r + 1）
        for (const j of range(n - 1)) expect(crSrc(r, j + 1, n)).toBe(crSrc((r - 1 + n) % n, j, n));
      }
  });

  it('every block on or below the diagonal is computed exactly once, by the GPU holding its query, in the round that GPU holds its key', () => {
    for (const n of range(8).map((i) => i + 1))
      for (const l of CR_LAYOUTS) {
        const seen = new Map<string, number>();
        for (const j of range(n))
          for (const r of range(n)) {
            const ks = crChunks(l, crSrc(r, j, n), n);
            const c = cnt(0, 0, 0);
            for (const q of crChunks(l, r, n))
              for (const k of ks) {
                const kind = crKind(q, k, n);
                c[kind] += 1;
                if (kind === 'skip') continue;
                expect(seen.has(`${q},${k}`)).toBe(false);
                seen.set(`${q},${k}`, j);
                expect(j).toBe((crOwner(l, q, n) - crOwner(l, k, n) + n) % n);
              }
            expect(crRound(l, r, j, n)).toEqual(c);
          }
        expect(seen.size).toBe(n * (2 * n + 1));
      }
  });

  it('per GPU and round: 1 full and 2 diagonal blocks first; then contiguous has 4 full or none, head-tail 2 full every round; totals 4r + 1 against 2N − 1', () => {
    for (const n of range(8).map((i) => i + 1))
      for (const r of range(n)) {
        for (const l of CR_LAYOUTS) expect(crRound(l, r, 0, n)).toEqual(cnt(1, 2, 1));
        for (const j of range(n).slice(1)) {
          expect(crRound('contig', r, j, n)).toEqual(j <= r ? cnt(4, 0, 0) : cnt(0, 0, 4));
          expect(crRound('headtail', r, j, n)).toEqual(cnt(2, 0, 2));
        }
        expect(crCum('contig', r, n - 1, n)).toEqual(cnt(4 * r + 1, 2, 4 * n - 3 - 4 * r));
        expect(crCum('headtail', r, n - 1, n)).toEqual(cnt(2 * n - 1, 2, 2 * n - 1));
        for (const j of range(n)) expect(crCum('contig', r, j, n).full).toBe(1 + 4 * Math.min(j, r));
      }
    expect(range(4).map((r) => crCum('contig', r, 3).full)).toEqual([1, 5, 9, 13]);
    expect(range(4).map((r) => crCum('headtail', r, 3).full)).toEqual([7, 7, 7, 7]);
    // 块数（对角块记 1 块）：3、7、11、15 和 9
    expect(range(4).map((r) => crCum('contig', r, 3).full + crCum('contig', r, 3).diag)).toEqual([3, 7, 11, 15]);
    expect(crCum('headtail', 2, 3).full + crCum('headtail', 2, 3).diag).toBe(9);
  });

  it('work counts a diagonal block as half; every round waits for its busiest GPU: 4N − 2 = 14 contiguous, 2N = 8 head-tail, 1.75 = 2 − 1/N times', () => {
    expect([crWork(cnt(13, 2, 1)), crWork(cnt(0, 0, 4)), crWork(cnt(1, 1, 0))]).toEqual([14, 0, 1.5]);
    expect(range(4).map((j) => crTime('contig', j))).toEqual([2, 6, 10, 14]);
    expect(range(4).map((j) => crTime('headtail', j))).toEqual([2, 4, 6, 8]);
    for (const n of range(8).map((i) => i + 1)) {
      expect(crTime('contig', n - 1, n)).toBe(4 * n - 2);
      expect(crTime('headtail', n - 1, n)).toBe(2 * n);
      // 头尾配对每卡都一样，等于平均：没有空等
      for (const r of range(n)) expect(crWork(crCum('headtail', r, n - 1, n))).toBe(2 * n);
      expect(crTime('contig', n - 1, n) / crTime('headtail', n - 1, n)).toBeCloseTo(2 - 1 / n, 12);
    }
    expect(crTime('contig', 3) / crTime('headtail', 3)).toBe(1.75);
  });

  it('the state of every cell at every step', () => {
    for (const l of CR_LAYOUTS)
      for (const s of range(CR_STEP_COUNT)) {
        const rows = range(8).map((q) => range(8).map((k) => crState(l, q, k, s)[0]).join(''));
        expect(rows.join(' '), `${l} ${s}`).toBe(STATES[l][s]);
        if (s === 0) continue;
        // 本轮的格子：每一行是它的卡这一轮手里的那两块 key
        for (const q of range(8)) expect(range(8).filter((k) => crState(l, q, k, s) === 'now')).toEqual(crChunks(l, crSrc(crOwner(l, q), s - 1)));
      }
  });

  it('the readouts at every step: the totals first, then each round and the running sums', () => {
    for (const s of range(CR_STEP_COUNT)) expect(table(s), `step ${s}`).toBe(TABLE[s]);
    const [first, last] = [crReadouts(0), crReadouts(CR_STEP_COUNT - 1)];
    for (const k of ['full-c-sum', 'full-h-sum', 'diag-c-sum', 'diag-h-sum', 'work-c', 'work-h', 'time-c', 'time-h']) expect(last[k], k).toBe(first[k]);
  });

  it('the guards, on both sides, and crList’s range', () => {
    for (const bad of [0, -1, 1.5, NaN, Infinity, true as unknown as number]) {
      expect(() => crChunks('contig', 0, bad)).toThrow(`the GPU count must be a positive integer, got ${bad}`);
      expect(() => crSrc(0, 0, bad)).toThrow(`the GPU count must be a positive integer, got ${bad}`);
      expect(() => crTime('contig', 0, bad)).toThrow(`the GPU count must be a positive integer, got ${bad}`);
    }
    for (const bad of ['ring', '', 'Contig']) {
      expect(() => crChunks(bad as CrLayout, 0)).toThrow(`the layout is contig or headtail, got ${bad}`);
      expect(() => crOwner(bad as CrLayout, 0)).toThrow(`the layout is contig or headtail, got ${bad}`);
      expect(() => crxCell(bad as CrLayout, 0, 0)).toThrow(`the layout is contig or headtail, got ${bad}`);
    }
    for (const bad of [-1, 4, 0.5, NaN]) {
      expect(() => crChunks('headtail', bad)).toThrow(`the GPU index is an integer in [0, 3], got ${bad}`);
      expect(() => crSrc(bad, 0)).toThrow(`the GPU index is an integer in [0, 3], got ${bad}`);
      expect(() => crSrc(0, bad)).toThrow(`the round is an integer in [0, 3], got ${bad}`);
      expect(() => crCum('contig', 0, bad)).toThrow(`the round is an integer in [0, 3], got ${bad}`);
      expect(() => crTime('headtail', bad)).toThrow(`the round is an integer in [0, 3], got ${bad}`);
      expect(() => crxBar('contig', bad, cnt(1, 2, 1))).toThrow(`the GPU index is an integer in [0, 3], got ${bad}`);
    }
    for (const bad of [-1, 8, 2.5, NaN]) {
      expect(() => crOwner('contig', bad)).toThrow(`the chunk index is an integer in [0, 7], got ${bad}`);
      expect(() => crKind(bad, 0)).toThrow(`the query chunk is an integer in [0, 7], got ${bad}`);
      expect(() => crKind(0, bad)).toThrow(`the key chunk is an integer in [0, 7], got ${bad}`);
      expect(() => crxCell('contig', bad, 0)).toThrow(`the query chunk is an integer in [0, 7], got ${bad}`);
      expect(() => crxCell('contig', 0, bad)).toThrow(`the key chunk is an integer in [0, 7], got ${bad}`);
    }
    // 边上的值都收：最后一张卡、最后一轮、最后一块
    expect([crChunks('contig', 3), crSrc(3, 3), crOwner('headtail', 7), crKind(7, 7)]).toEqual([[6, 7], 0, 0, 'diag']);
    expect(crChunks('headtail', 0, 1)).toEqual([0, 1]);
    for (const bad of [-1, 5, 0.5, NaN]) {
      expect(() => crState('contig', 0, 0, bad)).toThrow(`the step is an integer in [0, 4], got ${bad}`);
      expect(() => crReadouts(bad)).toThrow(`the step is an integer in [0, 4], got ${bad}`);
      expect(() => render(bad)).toThrow(`step ${bad} out of range`);
    }
    // crList 只收非负的安全整数：0 和 2⁵³ − 1 收，−1、2⁵³、1.5 和空的都不收
    expect([crList([0]), crList([2 ** 53 - 1, 3])]).toEqual(['0', '9007199254740991 / 3']);
    for (const bad of [[-1], [2 ** 53], [1.5], [], [NaN], [2, Infinity]]) expect(() => crList(bad)).toThrow(`the counts are non-negative safe integers, got ${bad.join(', ')}`);
    for (const bad of [cnt(-1, 0, 0), cnt(0, 0.5, 0), cnt(0, 0, NaN)]) expect(() => crxBar('contig', 0, bad)).toThrow(`the counts are non-negative safe integers, got ${bad.full}, ${bad.diag}, ${bad.skip}`);
    // crxBar 的同一个守卫，接受的一侧：0 和 2⁵³ − 1 收，2⁵³ 不收
    expect(crxBar('contig', 0, cnt(0, 0, 0))).toEqual({ y: 178, full: { x: 40, y: 178, w: 0, h: 9 }, diag: { x: 40, y: 178, w: 0, h: 9 }, end: 40 });
    expect(crxBar('contig', 0, cnt(0, 0, 2 ** 53 - 1)).end).toBe(40);
    expect(() => crxBar('contig', 0, cnt(0, 0, 2 ** 53))).toThrow(`the counts are non-negative safe integers, got 0, 0, ${2 ** 53}`);
  });
});

/** 一种块在每一步画出来的样子：先是两张网格里的格子和两组条里的那一段，再是一样多、一样大的透明形状 */
function expectedSet(kind: CrKind, step: number): string {
  const j = step === 0 ? CR_N - 1 : step - 1;
  const vis: string[] = [];
  const hit: string[] = [];
  for (const l of CR_LAYOUTS)
    for (const q of range(8))
      for (const k of range(8)) {
        if (crKind(q, k) !== kind) continue;
        const st = crState(l, q, k, step);
        const g = crOwner(l, q);
        const data = `data-l="${TAG[l]}" data-q="${q}" data-k="${k}"`;
        const b = crxCell(l, q, k);
        if (kind === 'diag') {
          vis.push(`<polygon class="crx__cell crx__cell--diag crx__g${g} crx__st--${st}" points="${crxTri(l, q)}" ${data}></polygon>`);
          hit.push(`<polygon class="crx__hit" points="${crxTri(l, q)}"></polygon>`);
        } else {
          vis.push(
            kind === 'full'
              ? `<rect class="crx__cell crx__cell--full crx__g${g} crx__st--${st}" x="${b.x}" y="${b.y}" width="15" height="15" ${data}></rect>`
              : `<rect class="crx__cell crx__cell--skip crx__st--${st}" x="${b.x + 0.5}" y="${b.y + 0.5}" width="14" height="14" ${data}></rect>`,
          );
          hit.push(`<rect class="crx__hit" x="${b.x}" y="${b.y}" width="15" height="15"></rect>`);
        }
      }
  if (kind !== 'skip')
    for (const l of CR_LAYOUTS)
      for (const r of range(4)) {
        const bar = crxBar(l, r, crCum(l, r, j));
        const seg = kind === 'full' ? bar.full : bar.diag;
        vis.push(`<rect class="crx__bar crx__bar--${kind} crx__g${r}" x="${seg.x}" y="${seg.y}" width="${seg.w}" height="9" data-l="${TAG[l]}" data-r="${r}"></rect>`);
        hit.push(`<rect class="crx__hit" x="${seg.x}" y="${seg.y}" width="${seg.w}" height="9"></rect>`);
      }
  return `<g class="crx__set crx__set--${kind}" data-hl="${kind}">${vis.join('')}${hit.join('')}</g>`;
}

describe('RingAttnFigure', () => {
  it('the geometry: CRX, the cells, the triangles and the bars, all on the board', () => {
    expect(CRX).toEqual({ W: 400, H: 262, TITLE_Y: 12, GX: [40, 232], COL_Y: 26, GY: 30, C: 16, INSET: 0.5, CHIP: 6, BAR_TITLE_Y: 172, BAR_Y: 178, BAR_H: 9, BAR_STEP: 12, U: 8, LEGEND_Y: 240, LEGEND_Y2: 254 });
    expect([crxCell('contig', 0, 0), crxCell('contig', 7, 0), crxCell('headtail', 7, 7), crxCell('headtail', 0, 3)]).toEqual([
      { x: 40.5, y: 30.5, w: 15, h: 15 },
      { x: 40.5, y: 142.5, w: 15, h: 15 },
      { x: 344.5, y: 142.5, w: 15, h: 15 },
      { x: 280.5, y: 30.5, w: 15, h: 15 },
    ]);
    // 下三角：左上、左下、右下；块里第 i 个 query 只看前 i 个 key
    expect([crxTri('contig', 0), crxTri('headtail', 5)]).toEqual(['40.5,30.5 40.5,45.5 55.5,45.5', '312.5,110.5 312.5,125.5 327.5,125.5']);
    expect(crxBar('headtail', 3, cnt(7, 2, 7))).toEqual({ y: 214, full: { x: 232, y: 214, w: 56, h: 9 }, diag: { x: 288, y: 214, w: 8, h: 9 }, end: 296 });
    expect(crxBar('contig', 0, cnt(1, 2, 13))).toEqual({ y: 178, full: { x: 40, y: 178, w: 8, h: 9 }, diag: { x: 48, y: 178, w: 8, h: 9 }, end: 56 });
    // 两张网格不重叠，右边那张的行号（右对齐在 x0 − 12，一个 9px 的数字约 5 宽）在左边那张的右边以外；网格下面 14 是条的标题，条在网格的宽里
    const right = CRX.GX[0] + 8 * CRX.C;
    expect(right).toBe(168);
    expect(CRX.GX[1] - 3 - CRX.CHIP - 3 - 5).toBeGreaterThan(right);
    expect(CRX.GX[1] + 8 * CRX.C).toBeLessThanOrEqual(CRX.W - 4);
    expect(CRX.BAR_TITLE_Y - (CRX.GY + 8 * CRX.C)).toBe(14);
    expect(CRX.BAR_Y - CRX.BAR_TITLE_Y).toBeGreaterThanOrEqual(6);
    // 最长的条（按顺序切的 GPU 3，14 个单位）是 112 宽，值写在右边 3，按每个数字 6 宽算到 167，不碰右边的「GPU 0」（右对齐在 228，9px 时约 24 宽）
    const longest = crxBar('contig', 3, crCum('contig', 3, 3));
    expect([longest.end, longest.end + 3 + 2 * 6]).toEqual([152, 167]);
    expect(longest.end + 3 + 2 * 6).toBeLessThan(CRX.GX[1] - 4 - 27);
    expect(crxBar('headtail', 3, crCum('headtail', 3, 3)).end + 3 + 6).toBeLessThanOrEqual(CRX.W - 4);
    expect(CRX.BAR_Y + 3 * CRX.BAR_STEP + CRX.BAR_H).toBe(223);
    expect(CRX.LEGEND_Y - 8 - (CRX.BAR_Y + 3 * CRX.BAR_STEP + CRX.BAR_H)).toBeGreaterThanOrEqual(8);
    expect(CRX.LEGEND_Y2 - CRX.LEGEND_Y).toBe(14);
    expect(CRX.LEGEND_Y2 + 2.7 + 4).toBeLessThanOrEqual(CRX.H);
    // 每根条的每一段都不窄于 8（整块那一段最少是 1 块，对角块那一段总是 2 块），不用另给小格
    for (const s of range(CR_STEP_COUNT))
      for (const l of CR_LAYOUTS)
        for (const r of range(4)) {
          const b = crxBar(l, r, crCum(l, r, s === 0 ? 3 : s - 1));
          expect([b.full.w >= 8, b.diag.w >= 8], `${s} ${l} ${r}`).toEqual([true, true]);
        }
  });

  it('each kind is one group: its cells in both grids and its bar segments, then a transparent hit of exactly each one’s shape; drawn full, diag, skip; no two hits overlap', () => {
    for (const s of range(CR_STEP_COUNT)) {
      const html = render(s);
      expect(html, `step ${s}`).toContain(`对角块记 1/2）</text>${CR_KINDS.map((k) => expectedSet(k, s)).join('')}<g class="crx__key">`);
      expect([...html.matchAll(/data-hl="(\w+)"/g)].map((m) => m[1])).toEqual(['full', 'diag', 'skip', 'ring', 'full', 'diag', 'skip']);
      // 从画出来的形状核对：每个看得见的形状后面都有一个一样大的透明形状（对角块是同一个三角形），接指针的矩形互不重叠，都在画板里
      const rects = [...html.matchAll(/<rect class="crx__hit" x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)">/g)].map((m) => ({ x: +m[1], y: +m[2], w: +m[3], h: +m[4] }));
      const tris = [...html.matchAll(/<polygon class="crx__hit" points="([^"]+)">/g)].map((m) => m[1]);
      expect([rects.length, tris.length]).toEqual([2 * (28 + 28) + 2 * 2 * 4, 2 * 8]);
      expect(tris).toEqual([...html.matchAll(/<polygon class="crx__cell crx__cell--diag [^"]+" points="([^"]+)"/g)].map((m) => m[1]));
      for (const [i, p] of rects.entries()) {
        expect(p.x >= 0 && p.x + p.w <= CRX.W && p.y >= 0 && p.y + p.h <= CRX.H).toBe(true);
        for (const q of rects.slice(i + 1)) expect(p.x + p.w <= q.x || q.x + q.w <= p.x || p.y + p.h <= q.y || q.y + q.h <= p.y, `${s} ${JSON.stringify(p)} ${JSON.stringify(q)}`).toBe(true);
      }
      // 不用算的块画 14 × 14 的方框和 1 宽的描边，外沿正好是它那块 15 × 15 的透明矩形
      expect(count(html, /class="crx__cell crx__cell--skip [^"]+" x="[^"]+" y="[^"]+" width="14" height="14"/g)).toBe(56);
      expect(count(html, /class="crx__cell crx__cell--full [^"]+" x="[^"]+" y="[^"]+" width="15" height="15"/g)).toBe(56);
      expect(html).not.toContain('<!--');
    }
    // 每一步每张网格各状态的格子数（整块、对角块和不用算的都算）
    const states = (s: number) => [...render(s).matchAll(/class="crx__cell crx__cell--\w+ (?:crx__g\d )?crx__st--(\w+)" (?:x="[^"]+" y="[^"]+" width="[^"]+" height="[^"]+"|points="[^"]+") data-l="(\w)"/g)].map((m) => `${m[2]}${m[1]}`);
    const tally = (s: number) => ['call', 'cnow', 'cdone', 'ctodo', 'hall', 'hnow', 'hdone', 'htodo'].map((k) => states(s).filter((x) => x === k).length);
    expect(range(5).map(tally)).toEqual([
      [64, 0, 0, 0, 64, 0, 0, 0],
      [0, 16, 0, 48, 0, 16, 0, 48],
      [0, 16, 16, 32, 0, 16, 16, 32],
      [0, 16, 32, 16, 0, 16, 32, 16],
      [0, 16, 48, 0, 0, 16, 48, 0],
    ]);
  });

  it('the frame: the titles, the key-chunk numbers, the query-chunk numbers with their owner chips, the bars’ labels and values at every step', () => {
    for (const s of range(CR_STEP_COUNT)) {
      const html = render(s);
      const j = s === 0 ? 3 : s - 1;
      for (const [li, l] of CR_LAYOUTS.entries()) {
        const x0 = CRX.GX[li];
        const title = `<text class="crx__title" x="${x0 + 64}" y="12" text-anchor="middle">${l === 'contig' ? '按顺序切' : '头尾配对'}</text>`;
        const cols = range(8).map((k) => `<text class="crx__num" x="${x0 + 16 * k + 8}" y="26" text-anchor="middle">${k}</text>`);
        const rows = range(8).map((q) => `<g><rect class="crx__chip crx__g${crOwner(l, q)}" x="${x0 - 9}" y="${30 + 16 * q + 5}" width="6" height="6"></rect><text class="crx__num" x="${x0 - 12}" y="${30 + 16 * q + 8}" text-anchor="end" dominant-baseline="central">${q}</text></g>`);
        const bars = range(4).map((r) => {
          const c = crCum(l, r, j);
          const bar = crxBar(l, r, c);
          return `<g><text class="crx__gpu" x="${x0 - 4}" y="${bar.y + 4.5}" text-anchor="end" dominant-baseline="central">GPU ${r}</text><text class="crx__val" x="${bar.end + 3}" y="${bar.y + 4.5}" dominant-baseline="central">${crWork(c)}</text></g>`;
        });
        expect(html, `${s} ${l}`).toContain(`<g class="crx__frame">${title}${cols.join('')}${rows.join('')}${bars.join('')}</g>`);
      }
      expect(html).toContain('<text class="crx__title" x="200" y="172" text-anchor="middle">每卡的计算量（整块记 1，对角块记 1/2）</text>');
      expect(count(html, /<text /g)).toBe(2 * (1 + 8 + 8 + 4 + 4) + 1 + 4 + 3 + 4);
    }
    // 条上的值：第 3 步（第 2 轮）按顺序切 2、6、6、6，头尾配对 4
    expect([...render(2).matchAll(/<text class="crx__val" x="([^"]+)" y="[^"]+" dominant-baseline="central">(\d+)</g)].map((m) => `${m[2]}@${m[1]}`)).toEqual(['2@59', '6@91', '6@91', '6@91', '4@267', '4@267', '4@267', '4@267']);
  });

  it('the legend: four GPU colours, three kinds and four states, without keys, at every step', () => {
    for (const s of range(CR_STEP_COUNT)) expect(render(s), `step ${s}`).toContain(
      '<g class="crx__key"><g class="crx__pair crx__pair--g0"><rect class="crx__swatch crx__g0" x="4" y="232" width="8" height="8"></rect><text class="crx__name" x="15" y="240">GPU 0</text></g><g class="crx__pair crx__pair--g1"><rect class="crx__swatch crx__g1" x="50" y="232" width="8" height="8"></rect><text class="crx__name" x="61" y="240">GPU 1</text></g><g class="crx__pair crx__pair--g2"><rect class="crx__swatch crx__g2" x="96" y="232" width="8" height="8"></rect><text class="crx__name" x="107" y="240">GPU 2</text></g><g class="crx__pair crx__pair--g3"><rect class="crx__swatch crx__g3" x="142" y="232" width="8" height="8"></rect><text class="crx__name" x="153" y="240">GPU 3</text></g>' +
        '<g class="crx__pair crx__pair--full"><rect class="crx__swatch crx__swatch--kind" x="192" y="232" width="8" height="8"></rect><text class="crx__name" x="203" y="240">整块</text></g><g class="crx__pair crx__pair--diag"><polygon class="crx__swatch crx__swatch--kind" points="234,232 234,240 242,240"></polygon><text class="crx__name" x="245" y="240">对角块</text></g><g class="crx__pair crx__pair--skip"><rect class="crx__swatch crx__swatch--skip" x="287" y="233" width="6" height="6"></rect><text class="crx__name" x="297" y="240">不用算</text></g>' +
        '<g class="crx__pair crx__pair--now"><rect class="crx__swatch crx__swatch--kind crx__st--now" x="4" y="246" width="8" height="8"></rect><text class="crx__name" x="15" y="254">本轮在算</text></g><g class="crx__pair crx__pair--done"><rect class="crx__swatch crx__swatch--kind crx__st--done" x="70" y="246" width="8" height="8"></rect><text class="crx__name" x="81" y="254">之前的轮</text></g><g class="crx__pair crx__pair--todo"><rect class="crx__swatch crx__swatch--kind crx__st--todo" x="136" y="246" width="8" height="8"></rect><text class="crx__name" x="147" y="254">还没轮到</text></g><g class="crx__pair crx__pair--held"><rect class="crx__swatch crx__swatch--skip crx__st--now" x="203" y="247" width="6" height="6"></rect><text class="crx__name" x="213" y="254">拿到但不用算</text></g></g>',
    );
    // 图例按每个汉字 10 宽、每个数字和字母 6 宽、空格 3 宽算：「GPU 0」那一对到 42，离下一对的 50 还有 8；「GPU 3」到 180，「整块」从 192 起；最右的「不用算」到 327，第二行的「拿到但不用算」到 273，都在画板里
    expect([15 + 3 * 6 + 3 + 6, 153 + 3 * 6 + 3 + 6, 297 + 3 * 10, 213 + 6 * 10]).toEqual([42, 180, 327, 273]);
    expect(297 + 3 * 10).toBeLessThanOrEqual(CRX.W - 4);
  });

  it('the readout rows at every step carry their keys and numbers; the aria-label and data-step follow the step', () => {
    const nb = '\u00a0';
    const rows = (s: number) => {
      const r = crReadouts(s);
      const b = (k: string) => `<b data-v="${k}">${r[k]}</b>`;
      const work = `<p class="crx__row-read">对角块按半块算，每卡${s === 0 ? '一共' : '累计'}：按顺序切 ${b('work-c')}，头尾配对 ${b('work-h')}；每轮等最忙的卡，${s === 0 ? `4${nb}轮要 ` : '共 '}${b('time-c')}${nb}块和 ${b('time-h')}${nb}块的时间</p>`;
      if (s === 0)
        return [
          `<p class="crx__row-read" data-hl="ring">每卡先只有自己那两块的 K、V；之后每轮发给下一张卡（GPU${nb}3 发给 GPU${nb}0），4${nb}轮传 3${nb}次</p>`,
          `<p class="crx__row-read" data-hl="full">整块（k &lt; q）一共：按顺序切 ${b('full-c-sum')}，头尾配对 ${b('full-h-sum')}</p>`,
          `<p class="crx__row-read" data-hl="diag">对角块（k = q，只算下三角）一共：按顺序切 ${b('diag-c-sum')}，头尾配对 ${b('diag-h-sum')}</p>`,
          `<p class="crx__row-read" data-hl="skip">拿到但不用算的块（k &gt; q）一共：按顺序切 ${b('skip-c-sum')}，头尾配对 ${b('skip-h-sum')}</p>`,
          work,
        ].join('');
      return [
        `<p class="crx__row-read" data-hl="ring">第 ${s}${nb}轮，GPU${nb}0 到 GPU${nb}3 手里的 K、V 来自 GPU${nb}${b('src')}</p>`,
        `<p class="crx__row-read" data-hl="full">整块（k &lt; q）本轮：按顺序切 ${b('full-c')}，头尾配对 ${b('full-h')}；累计 ${b('full-c-sum')}、${b('full-h-sum')}</p>`,
        `<p class="crx__row-read" data-hl="diag">对角块（k = q，只算下三角）本轮：按顺序切 ${b('diag-c')}，头尾配对 ${b('diag-h')}；累计 ${b('diag-c-sum')}、${b('diag-h-sum')}</p>`,
        `<p class="crx__row-read" data-hl="skip">拿到但不用算的块（k &gt; q）本轮：按顺序切 ${b('skip-c')}，头尾配对 ${b('skip-h')}</p>`,
        work,
      ].join('');
    };
    for (const s of range(CR_STEP_COUNT)) {
      const html = render(s);
      const r = crReadouts(s);
      expect(html, `step ${s}`).toContain(`<div class="crx__read">${rows(s)}</div>`);
      expect(html).toContain(`<div class="crx" data-step="${s}">`);
      expect(html).toContain(`aria-label="Ring Attention 第 ${s + 1} 步，${RING_STEPS[s].title}；每卡${s === 0 ? '一共' : '累计'}的计算量（对角块记 1/2），按顺序切 ${r['work-c']}，头尾配对 ${r['work-h']}；每轮等最忙的卡，共 ${r['time-c']}${nb}块和 ${r['time-h']}${nb}块的时间"`);
      // 说明在每一步都在
      expect(html, `step ${s}`).toContain(`<p class="crx__note">${NOTE}</p>`);
      // 每一个读数都在：第 0 步 10 个，之后 15 个
      expect(Object.keys(r).map((k) => v(html, k))).toEqual(Object.values(r));
      expect(count(html, /data-v=/g)).toBe(s === 0 ? 10 : 15);
    }
    expect(render(2)).toContain('aria-label="Ring Attention 第 3 步，③ 第 2 轮：按顺序切时 GPU 0 空等；每卡累计的计算量（对角块记 1/2），按顺序切 2 / 6 / 6 / 6，头尾配对 4 / 4 / 4 / 4；每轮等最忙的卡，共 6\u00a0块和 4\u00a0块的时间"');
    expect(render(0)).toContain('aria-label="Ring Attention 第 1 步，① 两种切法：每卡两块 query；每卡一共的计算量（对角块记 1/2），按顺序切 2 / 6 / 10 / 14，头尾配对 8 / 8 / 8 / 8；每轮等最忙的卡，共 14\u00a0块和 8\u00a0块的时间"');
    expect(['src', 'full-c', 'skip-c', 'full-h', 'time-c', 'time-h'].map((k) => v(render(2), k))).toEqual(['3 / 0 / 1 / 2', '0 / 4 / 4 / 4', '4 / 0 / 0 / 0', '2 / 2 / 2 / 2', '6', '4']);
    expect(count(render(4), /<p class="crx__note">/g)).toBe(1);
  });

  it('the five steps’ titles and captions, with the numbers the lib computes', () => {
    expect(RING_STEPS.map((s) => s.title)).toEqual([
      '① 两种切法：每卡两块 query',
      '② 第 1 轮：先算自己的 K、V',
      '③ 第 2 轮：按顺序切时 GPU 0 空等',
      '④ 第 3 轮：按顺序切时空等的卡多了一张',
      '⑤ 第 4 轮：传了 3 次，算完',
    ]);
    expect(RING_STEPS.map((s) => s.caption)).toEqual([
      '序列切成 8 块，4 张卡各拿两块的 Q、K、V。左边按顺序切，GPU r 拿第 2r、2r + 1 块；右边头尾配对，GPU r 拿第 r、7 − r 块（Llama 3 的上下文并行这样切，2407.21783 v3 §3.3.2）。第 q 块 query 只看 k ≤ q 的 key：k < q 是整块，k = q 的对角块按 mask 只算下三角，k > q 不用算。按顺序切时 GPU 3 一共 13 个整块，GPU 0 只有 1 个；头尾配对每卡都是 7 个。',
      '每卡先用自己那两块的 K、V，算 1 个整块和 2 个对角块，剩下一块在上三角，不用算。算的同时把这两块 K、V 发给下一张卡（GPU 3 发给 GPU 0），收上一张卡的。只要算一块的时间不短于传一块 K、V 的时间，传输就藏在计算后面（2310.01889 v4 §3）。',
      'GPU r 手里是 GPU r − 1 的 K、V。按顺序切时，这些 key 都在 GPU 1、GPU 2、GPU 3 的 query 前面，各是 4 个整块；GPU 0 拿到的是 GPU 3 的第 6、7 块，全在上三角，这一轮没有要算的。头尾配对时每卡 2 个整块、2 个不用算。',
      '按顺序切时 GPU 0、GPU 1 拿到的 key 都在自己的 query 后面，空等；GPU 2、GPU 3 各算 4 个整块。每一轮要等最慢的卡算完（2311.09431 v1 §1），所以按顺序切从第 2 轮起每轮都要 4 个整块的时间，头尾配对每轮仍是 2 个。',
      '最后一轮收到的 K、V 不再往下传，4 轮一共传 3 次。按顺序切一共 1、5、9、13 个整块，每轮等最忙的卡，共 14 块的时间；头尾配对每卡 7 个整块，共 8 块的时间，按顺序切是它的 1.75 倍（对角块按半块算）。每卡把各轮的结果按每行的 lse 合并，和不切的因果 attention 一样（只差浮点舍入）。',
    ]);
    // 说明里的数和 lib 算的一样：第 1 轮每卡 1 个整块、2 个对角块；第 2、3 轮按顺序切空等的卡和 4 个整块，头尾配对每卡 2 个
    expect(crRound('contig', 0, 0)).toEqual(cnt(1, 2, 1));
    expect([crRound('contig', 0, 1), crRound('contig', 1, 1), crRound('headtail', 0, 1)]).toEqual([cnt(0, 0, 4), cnt(4, 0, 0), cnt(2, 0, 2)]);
    expect([0, 1, 2, 3].map((r) => crRound('contig', r, 2).full)).toEqual([0, 0, 4, 4]);
    expect(crChunks('contig', crSrc(0, 1))).toEqual([6, 7]);
    // 第 ④ 步：每轮等最忙的卡，按顺序切第 1 轮是 2，从第 2 轮起每轮 4；头尾配对每轮 2
    const perRound = (l: CrLayout) => range(4).map((j) => crTime(l, j) - (j ? crTime(l, j - 1) : 0));
    expect([perRound('contig'), perRound('headtail')]).toEqual([[2, 4, 4, 4], [2, 2, 2, 2]]);
  });

  it('the stepper starts at step 1 with its label, count, title and the figure', () => {
    const html = renderToStaticMarkup(<RingAttnStepper />);
    expect(html).toContain('<figure class="viz-stepper" aria-label="因果 Ring Attention：4 张卡、序列切成 8 块，按顺序切和头尾配对并排，一轮一轮看每卡算哪些块">');
    expect(html).toContain('<div class="viz-stepper__stage" data-step="0"><div class="crx" data-step="0">');
    expect(html).toContain('<span class="viz-stepper__count mono">1 / 5</span><strong class="viz-stepper__title">① 两种切法：每卡两块 query</strong>');
    expect(html).toContain(`<span class="viz-stepper__text">${RING_STEPS[0].caption!.replace('<', '&lt;').replace('>', '&gt;')}</span>`);
  });
});
