import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { MoeRoutingPlot } from '../../src/components/viz/MoeRoutingExplorer';
import { capacity, capY, cellY, chipW, chipX, colW, colX, expertChoice, MR, MR_E, MR_K, MR_T, routerProbs, tokenChoice, topkExperts } from '../../src/lib/moe-routing';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const CFS = [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2];

describe('moe-routing data', () => {
  it('capacity is ⌈cf · k · T / E⌉, rounded up', () => {
    expect(capacity(16, 8, 2, 1)).toBe(4);
    expect(capacity(16, 8, 2, 1.25)).toBe(5);
    expect(capacity(16, 16, 1, 0.5)).toBe(1);
    expect(capacity(16, 8, 1, 1.25)).toBe(3);
    expect(capacity(16, 4, 4, 2)).toBe(32);
  });
  it('each token takes its k highest-scoring experts, best first', () => {
    expect(topkExperts(0, 8, 2)).toEqual([7, 6]);
    expect(topkExperts(15, 8, 2)).toEqual([0, 1]);
    expect(topkExperts(3, 4, 4)).toEqual([0, 1, 2, 3]);
    expect(topkExperts(0, 16, 1)).toEqual([10]);
  });
  it('token choice queues every first choice before any second choice, first come first served within a round', () => {
    const r = tokenChoice(8, 2, 1);
    expect(r.cap).toBe(4);
    expect(r.columns[0].map((s) => s.token)).toEqual([5, 11, 13, 14, 15, 3, 4]);
    expect(r.columns[0].map((s) => s.kept)).toEqual([true, true, true, true, false, false, false]);
    expect(r.columns[1].map((s) => s.token)).toEqual([1, 4, 12, 9, 11, 15]);
    expect(r.columns[1].map((s) => s.kept)).toEqual([true, true, true, true, false, false]);
    expect(r.dropped).toBe(5);
    expect(r.idle).toBe(1);
    expect(r.perToken).toEqual([2, 2, 2, 1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 0]);
  });
  it('no expert keeps more than its capacity, and kept plus dropped is k · T for every setting', () => {
    for (const e of MR_E)
      for (const k of MR_K)
        for (const cf of CFS) {
          const r = tokenChoice(e, k, cf);
          for (const col of r.columns) expect(col.filter((s) => s.kept).length).toBe(Math.min(col.length, r.cap));
          expect(r.perToken.reduce((a, b) => a + b, 0) + r.dropped).toBe(k * MR_T);
        }
    expect(tokenChoice(8, 2, 1.25).dropped).toBe(3);
    expect(tokenChoice(8, 2, 2).dropped).toBe(0);
    expect(tokenChoice(16, 2, 1)).toMatchObject({ cap: 2, dropped: 9, idle: 3 });
  });
  it('expert choice fills every expert exactly, drops nothing, and leaves some tokens without an expert', () => {
    const r = expertChoice(8, 2, 1);
    expect(r.columns.map((c) => c.length)).toEqual([4, 4, 4, 4, 4, 4, 4, 4]);
    expect(r.columns[0].map((s) => s.token)).toEqual([4, 5, 13, 14]);
    expect(r.columns[7].map((s) => s.token)).toEqual([0, 1, 2, 15]);
    expect(r.dropped).toBe(0);
    expect(r.perToken).toEqual([3, 3, 3, 1, 2, 2, 2, 2, 2, 3, 2, 0, 2, 2, 2, 1]);
    expect(r.idle).toBe(1);
    // 容量超过 token 数时每个 expert 取全部 token
    expect(expertChoice(4, 4, 2).columns.map((c) => c.length)).toEqual([16, 16, 16, 16]);
  });
  it('router probabilities are a softmax over the first E experts', () => {
    const p = routerProbs(5, 8);
    expect(p).toHaveLength(8);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    expect(p.indexOf(Math.max(...p))).toBe(topkExperts(5, 8, 1)[0]);
  });
  it('every column, chip and label fits in the board', () => {
    expect(colX(16, 15) + colW(16)).toBeLessThanOrEqual(MR.X1 + 0.01);
    expect(chipX(15) + chipW).toBeLessThanOrEqual(MR.X1 + 0.01);
    expect(cellY(MR.ROWS - 1)).toBe(MR.TOP);
    expect(capY(32)).toBe(MR.TOP);
    expect(MR.CHIP_Y + MR.CHIP_H).toBeLessThan(MR.INDEX_Y - 6);
    expect(MR.INDEX_Y).toBeLessThanOrEqual(MR.H - 4);
  });
});

describe('MoeRoutingPlot', () => {
  it('token choice: kept and dropped cells, the capacity line with a transparent hit line, and the readouts', () => {
    const out = renderToStaticMarkup(<MoeRoutingPlot mode={0} experts={8} k={2} cf={1} />);
    expect(count(out, /<g class="mrx__cell">/g)).toBe(27);
    expect(count(out, /<g class="mrx__drop">/g)).toBe(5);
    expect(out).toContain('<g class="mrx__drops" data-hl="drop">');
    expect(out).toContain('<g class="mrx__cap" data-hl="cap">');
    expect(out).toContain('<g class="mrx__tokens" data-hl="topk">');
    expect(out).toContain(`<line class="mrx__hit" x1="${MR.X0}" y1="${capY(4)}"`);
    expect(out).toContain('>C=4</text>');
    expect(count(out, /class="mrx__chip mrx__chip--idle"/g)).toBe(1);
    expect(count(out, /class="mrx__expert"/g)).toBe(8);
    expect(out).toContain('<p class="mrx__row" data-hl="topk">每个 token 选 <b data-v="k">2</b> 个 expert，激活 <b data-v="ratio">2/8</b> 的 expert 参数</p>');
    expect(out).toContain('<p class="mrx__row" data-hl="cap">容量 C = ⌈1.00 × 2 × 16 / 8⌉ = <b data-v="cap">4</b></p>');
    expect(out).toContain('<p class="mrx__row" data-hl="drop">丢掉 <b data-v="drop">5</b> 次分配，<b data-v="idle">1</b> 个 token 一个 expert 都没分到</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('expert choice: no dropped cells, every column full, and the readouts say how many experts each token got', () => {
    const out = renderToStaticMarkup(<MoeRoutingPlot mode={1} experts={8} k={2} cf={1} />);
    expect(count(out, /<g class="mrx__cell">/g)).toBe(32);
    expect(count(out, /<g class="mrx__drop">/g)).toBe(0);
    expect(out).toContain('<p class="mrx__row" data-hl="topk">每个 expert 选 <b data-v="pick">4</b> 个 token，平均每个 token <b data-v="avg">2</b> 个 expert</p>');
    expect(out).toContain('<p class="mrx__row" data-hl="drop">不丢分配；<b data-v="idle">1</b> 个 token 没有 expert，最多的一个 token 有 <b data-v="most">3</b> 个</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('a capacity above 16 sits at the top of the plot and a larger capacity factor stops the drops', () => {
    const big = renderToStaticMarkup(<MoeRoutingPlot mode={0} experts={4} k={4} cf={2} />);
    expect(big).toContain(`<line class="mrx__capline" x1="${MR.X0}" y1="${MR.TOP}"`);
    expect(big).toContain('>C=32</text>');
    expect(count(big, /<g class="mrx__drop">/g)).toBe(0);
    const roomy = renderToStaticMarkup(<MoeRoutingPlot mode={0} experts={8} k={2} cf={1.25} />);
    expect(roomy).toContain('= <b data-v="cap">5</b>');
    expect(roomy).toContain('丢掉 <b data-v="drop">3</b> 次分配，<b data-v="idle">0</b> 个 token');
    expect(count(roomy, /class="mrx__chip mrx__chip--idle"/g)).toBe(0);
  });
});
