import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { RADIX_STEP_DEFS, RadixFigure } from '../../src/components/viz/RadixCacheStepper';
import { PC, PC_CAPACITY, PC_INTERVAL, PC_REQUESTS, pcFrames, pcMeta, pcX, pcY, RadixCache, usablePrefix } from '../../src/lib/prefix-caching';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const row = (f: ReturnType<typeof pcFrames>[number]) => f.nodes.map((n) => [n.label, n.status, n.ref, n.last, n.row, n.depth, n.col]);

describe('prefix-caching data', () => {
  it('the radix tree: a hit in the middle of an edge splits it, the shared part keeps the KV, the rest becomes a new leaf', () => {
    const c = new RadixCache(12);
    expect(c.request(['x', 'y', 'z', 'w'])).toBe(0);
    c.release(['x', 'y', 'z', 'w']);
    expect(c.request(['x', 'y', 'q'])).toBe(2);
    expect(c.nodes().map((n) => [n.tokens.join(''), n.ref])).toEqual([
      ['xy', 1],
      ['zw', 0],
      ['q', 1],
    ]);
    expect(c.size).toBe(5);
    expect(c.match(['x', 'y', 'z', 'w', 'u'])).toMatchObject({ hit: 4 });
    expect(c.match(['x', 'q'])).toMatchObject({ hit: 1 });
  });
  it('splitting an edge that a running request holds keeps its count on both halves, and release brings every count back to 0', () => {
    const c = new RadixCache(12);
    c.request(['x', 'y', 'z', 'w']);
    c.request(['x', 'y', 'q']);
    expect(c.nodes().map((n) => n.ref)).toEqual([2, 1, 1]);
    c.release(['x', 'y', 'z', 'w']);
    c.release(['x', 'y', 'q']);
    expect(c.nodes().map((n) => n.ref)).toEqual([0, 0, 0]);
  });
  it('eviction takes the least recently used unlocked leaf and throws when every leaf is in use', () => {
    const c = new RadixCache(4);
    c.request(['a', 'b']);
    c.request(['c', 'd']);
    c.release(['a', 'b']);
    c.release(['c', 'd']);
    c.request(['c', 'd']);
    c.release(['c', 'd']);
    c.request(['e', 'f']);
    expect(c.evicted.map((n) => n.tokens.join(''))).toEqual(['ab']);
    expect(() => c.request(['g', 'h', 'i'])).toThrow();
    // 按最后一次使用算，不按创建先后：ab 先建但刚又用过，删的是 cd
    const d = new RadixCache(4);
    d.request(['a', 'b']);
    d.request(['c', 'd']);
    d.release(['a', 'b']);
    d.release(['c', 'd']);
    d.request(['a', 'b']);
    d.release(['a', 'b']);
    d.request(['e', 'f']);
    expect(d.evicted.map((n) => n.tokens.join(''))).toEqual(['cd']);
  });
  it('a hybrid model can only use the prefix up to the last stored state', () => {
    expect([0, 3, 4, 6, 7, 8, 9].map((h) => usablePrefix(h, 4))).toEqual([0, 0, 4, 4, 4, 8, 8]);
    expect([usablePrefix(6, 2), usablePrefix(7, 3)]).toEqual([6, 6]);
  });
  it('the five frames: hits, tokens computed, cache size, the split edge and the evicted leaf', () => {
    const f = pcFrames();
    expect(f.map((x) => x.name)).toEqual(['A', 'B', 'C', 'D', 'E']);
    expect(f.map((x) => x.hit)).toEqual([0, 4, 6, 4, 6]);
    expect(f.map((x) => x.usable)).toEqual([null, null, null, null, 4]);
    expect(f.map((x) => x.computed)).toEqual([6, 3, 2, 3, 3]);
    expect(f.map((x) => x.before)).toEqual([0, 6, 9, 11, 12]);
    expect(f.map((x) => x.size)).toEqual([6, 9, 11, 12, 12]);
    expect(f.map((x) => x.locked)).toEqual([[], [], [], ['b1 b2 b3'], []]);
    expect(f.map((x) => x.split)).toEqual([null, 'a1 a2', null, null, null]);
    expect(f.map((x) => x.evicted)).toEqual([[], [], [], ['c1 c2'], []]);
    expect(f.every((x) => x.size <= PC_CAPACITY)).toBe(true);
    expect(PC_REQUESTS.E.length - usablePrefix(f[4].hit, PC_INTERVAL)).toBe(f[4].computed);
  });
  it('nodes of each frame in preorder: status, reference count, last use, row, depth and column', () => {
    const f = pcFrames();
    expect(row(f[0])).toEqual([['S1 S2 S3 S4 a1 a2', 'new', 1, 1, 0, 0, 0]]);
    expect(row(f[1])).toEqual([
      ['S1 S2 S3 S4', 'hit', 1, 2, 0, 0, 0],
      ['a1 a2', 'old', 0, 1, 0, 1, 4],
      ['b1 b2 b3', 'new', 1, 2, 1, 1, 4],
    ]);
    expect(row(f[2])).toEqual([
      ['S1 S2 S3 S4', 'hit', 2, 3, 0, 0, 0],
      ['a1 a2', 'hit', 1, 3, 0, 1, 4],
      ['c1 c2', 'new', 1, 3, 0, 2, 6],
      ['b1 b2 b3', 'old', 1, 2, 1, 1, 4],
    ]);
    expect(row(f[3])).toEqual([
      ['S1 S2 S3 S4', 'hit', 2, 4, 0, 0, 0],
      ['a1 a2', 'old', 0, 3, 0, 1, 4],
      ['c1 c2', 'evicted', 0, 3, 0, 2, 6],
      ['b1 b2 b3', 'old', 1, 2, 1, 1, 4],
      ['d1 d2 d3', 'new', 1, 4, 2, 1, 4],
    ]);
    expect(row(f[4])).toEqual([
      ['S1 S2 S3 S4', 'hit', 2, 4, 0, 0, 0],
      ['a1 a2', 'stale', 0, 3, 0, 1, 4],
      ['b1 b2 b3', 'old', 1, 2, 1, 1, 4],
      ['d1 d2 d3', 'old', 1, 4, 2, 1, 4],
    ]);
    expect(f[3].nodes.map((n) => n.parent)).toEqual([null, 'S1 S2 S3 S4', 'a1 a2', 'S1 S2 S3 S4', 'S1 S2 S3 S4']);
  });
  it('the locked leaf b1 b2 b3 is older than the evicted one: eviction skips leaves in use', () => {
    const d = pcFrames()[3].nodes;
    const b = d.find((n) => n.label === 'b1 b2 b3')!;
    const c = d.find((n) => n.label === 'c1 c2')!;
    expect(b.last).toBeLessThan(c.last);
    expect([b.ref, c.ref]).toEqual([1, 0]);
  });
  it('labels under the nodes: last use, and the reference count when it is not 0', () => {
    expect(pcFrames()[3].nodes.map(pcMeta)).toEqual(['t4 ×2', 't3', 't3', 't2 ×1', 't4 ×1']);
  });
  it('the geometry fits: every node, its label and the root are inside the board', () => {
    for (const f of pcFrames())
      for (const n of f.nodes) {
        expect(pcX(n)).toBeGreaterThan(PC.ROOT_X);
        expect(pcX(n) + n.tokens.length * PC.CW).toBeLessThanOrEqual(PC.W - 4);
        expect(pcY(n.row) - PC.CH / 2).toBeGreaterThanOrEqual(PC.Y0 - PC.CH / 2);
        expect(pcY(n.row) + PC.CH / 2 + PC.META).toBeLessThanOrEqual(PC.H - 2);
      }
    expect(pcY(0) - PC.CH / 2 - 7).toBeGreaterThan(0);
  });
});

describe('RadixFigure', () => {
  const html = [0, 1, 2, 3, 4].map((step) => renderToStaticMarkup(<RadixFigure step={step} />));
  it('five steps with titles', () => {
    expect(RADIX_STEP_DEFS).toHaveLength(5);
    expect(RADIX_STEP_DEFS.map((s) => s.title.slice(0, 1))).toEqual(['①', '②', '③', '④', '⑤']);
  });
  it('step 1: one new node of six tokens, locked by A', () => {
    expect(count(html[0], /class="rdx__node rdx__node--new"/g)).toBe(1);
    expect(count(html[0], /class="rdx__tok"/g)).toBe(6);
    expect([v(html[0], 'hit'), v(html[0], 'computed'), v(html[0], 'size')]).toEqual(['0', '6', '6']);
    expect(count(html[0], /data-hl="lock"/g)).toBe(1);
  });
  it('step 2: the split half is linked to the code, the shared prefix is a hit', () => {
    expect(count(html[1], /data-hl="split"/g)).toBe(2);
    expect(v(html[1], 'split')).toBe('a1 a2');
    expect(html[1]).toContain('class="rdx__node rdx__node--hit" data-hl="match"');
    expect([v(html[1], 'hit'), v(html[1], 'computed'), v(html[1], 'size')]).toEqual(['4', '3', '9']);
    expect(v(html[1], 'hit-toks')).toBe('S1 S2 S3 S4');
  });
  it('step 3: two hit nodes and the match row, four locked nodes', () => {
    expect(count(html[2], /rdx__node--hit" data-hl="match"/g)).toBe(2);
    expect(count(html[2], /data-hl="match"/g)).toBe(3);
    expect(count(html[2], /data-hl="lock"/g)).toBe(4);
    expect(v(html[2], 'hit-toks')).toBe('S1 S2 S3 S4 a1 a2');
  });
  it('step 4: the evicted leaf and its row under evict, the locked older leaf under lock', () => {
    expect(count(html[3], /data-hl="evict"/g)).toBe(2);
    expect(html[3]).toContain('class="rdx__node rdx__node--evicted" data-hl="evict"');
    expect(v(html[3], 'evicted')).toBe('c1 c2');
    expect(v(html[3], 'size')).toBe('12');
    expect(html[3]).toContain('11 + 3 &gt; 12：删掉 ');
    expect(html[3]).toContain('，更旧的 b1 b2 b3 锁着');
    expect(count(html[3], /data-hl="lock"/g)).toBe(3);
    expect(html[3]).toContain('>t2 ×1<');
  });
  it('step 5: the stale node, the checkpoint marker and the row under ckpt', () => {
    expect(count(html[4], /data-hl="ckpt"/g)).toBe(3);
    expect(html[4]).toContain('class="rdx__node rdx__node--stale" data-hl="ckpt"');
    expect([v(html[4], 'hit'), v(html[4], 'usable'), v(html[4], 'computed')]).toEqual(['6', '4', '3']);
    expect(count(html[4], /class="rdx__ckpt"/g)).toBe(1);
  });
  it('edges: one from the root, one per child; the board has the right size', () => {
    expect(html.map((h) => count(h, /class="rdx__edge( rdx__edge--gone)?"/g))).toEqual([1, 3, 4, 5, 4]);
    for (const h of html) expect(h).toContain(`viewBox="0 0 ${PC.W} ${PC.H}"`);
  });
  it('every step has its own data-hl keys and no step links a key it does not draw', () => {
    const keys = html.map((h) => [...new Set([...h.matchAll(/data-hl="([^"]+)"/g)].map((m) => m[1]))].sort());
    expect(keys).toEqual([['lock'], ['lock', 'match', 'split'], ['lock', 'match'], ['evict', 'lock', 'match'], ['ckpt', 'lock', 'match']]);
  });
});
