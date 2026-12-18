import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import OnOffPanel from '../../src/components/viz/OnOffPanel';
import { OO_MU, OO_BUFFER, OO_EPOCHS, OO_KINDS, OO_T, OOX, ooName, ooStats, ooUses, ooX, ooY } from '../../src/lib/on-off-policy';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
/** 一个 <g class="…"> 里的 circle 个数 */
const dots = (html: string, cls: string) => {
  const m = html.match(new RegExp(`<g class="${cls}"[^>]*>(.*?)</g>`));
  return m ? count(m[1], /<circle /g) : 0;
};
const text = (html: string) => html.replace(/<[^>]+>/g, '');

describe('which policy collected the data of each update', () => {
  it('on-policy uses the batch the current policy just collected, once', () => {
    const u = ooUses('on');
    expect(u.map((x) => [x.t, x.v])).toEqual([1, 2, 3, 4, 5, 6, 7, 8].map((t) => [t, t - 1]));
    expect(u.every((x) => x.lag === 0)).toBe(true);
  });

  it('PPO reuses each batch for four updates, so the data falls up to three updates behind', () => {
    expect(OO_EPOCHS).toBe(4);
    const u = ooUses('ppo');
    expect(u.map((x) => x.v)).toEqual([0, 0, 0, 0, 4, 4, 4, 4]);
    expect(u.map((x) => x.lag)).toEqual([0, 1, 2, 3, 0, 1, 2, 3]);
  });

  it('a replay buffer of the last six batches mixes data from up to six policies', () => {
    expect(OO_BUFFER).toBe(6);
    const u = ooUses('replay');
    expect(u).toHaveLength(1 + 2 + 3 + 4 + 5 + 6 + 6 + 6);
    expect(u.filter((x) => x.t === 1).map((x) => x.v)).toEqual([0]);
    expect(u.filter((x) => x.t === 8).map((x) => x.v)).toEqual([2, 3, 4, 5, 6, 7]);
    expect(u.filter((x) => x.t === 8).map((x) => x.lag)).toEqual([5, 4, 3, 2, 1, 0]);
    // 每次更新都有当前策略刚采的那一批
    for (let t = 1; t <= OO_T; t++) expect(u.some((x) => x.t === t && x.lag === 0)).toBe(true);
  });

  it('offline uses the same dataset of the behaviour policy for every update and never samples', () => {
    const u = ooUses('offline');
    expect(u.map((x) => x.v)).toEqual(Array(OO_T).fill(OO_MU));
    expect(u.every((x) => x.lag === null)).toBe(true);
  });

  it('the stats: batches sampled, the most uses of one batch and the largest lag', () => {
    expect(ooStats('on')).toEqual({ sampled: 8, maxReuse: 1, maxLag: 0 });
    expect(ooStats('ppo')).toEqual({ sampled: 2, maxReuse: 4, maxLag: 3 });
    expect(ooStats('replay')).toEqual({ sampled: 8, maxReuse: 6, maxLag: 5 });
    expect(ooStats('offline')).toEqual({ sampled: 0, maxReuse: 8, maxLag: null });
  });

  it('the rows and columns fit the board', () => {
    expect(ooName(OO_MU)).toBe('μ');
    expect(ooName(0)).toBe('θ₀');
    expect(ooName(7)).toBe('θ₇');
    expect(ooX(1) - OOX.R).toBeGreaterThan(OOX.LABEL_X + 4);
    expect(ooX(OO_T) + OOX.R).toBeLessThanOrEqual(OOX.W - 4);
    expect(ooY(OO_MU)).toBeLessThan(ooY(0));
    expect(ooY(7) + OOX.R).toBeLessThan(OOX.AXIS_Y);
    expect(OOX.AXIS_Y + 12).toBeLessThanOrEqual(OOX.H);
  });
});

describe('OnOffPanel', () => {
  it('draws the same grid in all four panels: 9 rows, 8 updates and the dashed line of the current policy', () => {
    for (const kind of OO_KINDS) {
      const html = renderToStaticMarkup(<OnOffPanel kind={kind} />);
      expect(html, kind).toContain(`data-oop="${kind}"`);
      expect(count(html, /class="oop__name"/g), kind).toBe(9);
      expect(count(html, /class="oop__grid"/g), kind).toBe(9);
      expect(count(html, /class="oop__tick"/g), kind).toBe(8);
      expect(count(html, /class="oop__now"/g), kind).toBe(1);
      expect(html, kind).toContain(`<line class="oop__now" x1="${ooX(1)}" y1="${ooY(0)}" x2="${ooX(OO_T)}" y2="${ooY(OO_T - 1)}"`);
      expect(html, kind).not.toContain('<!-- -->');
    }
  });

  it('grey dots are data the current policy just collected, accent dots are older data or the dataset of μ', () => {
    const want = { on: [8, 0], ppo: [2, 6], replay: [8, 25], offline: [0, 8] } as const;
    for (const kind of OO_KINDS) {
      const html = renderToStaticMarkup(<OnOffPanel kind={kind} />);
      expect([dots(html, 'oop__fresh'), dots(html, 'oop__off')], kind).toEqual(want[kind]);
    }
    const ppo = renderToStaticMarkup(<OnOffPanel kind="ppo" />);
    // 第 4 次更新用的是 θ₀ 采的数据：主色点在第 4 列、θ₀ 那一行
    expect(ppo).toContain(`<circle cx="${ooX(4)}" cy="${ooY(0)}" r="${OOX.R}"`);
    const off = renderToStaticMarkup(<OnOffPanel kind="offline" />);
    expect(off).toContain(`<circle cx="${ooX(8)}" cy="${ooY(OO_MU)}" r="${OOX.R}"`);
    // 哪组点是哪个：灰点（oop__fresh）和主色点（oop__off）各画在自己的列和行上，按 [第几次更新, 哪一版策略采的] 写出来
    const at = (pts: [number, number][]) => pts.map(([t, v]) => `<circle cx="${ooX(t)}" cy="${ooY(v)}" r="${OOX.R}"></circle>`).join('');
    const groups = (fresh: [number, number][], old: [number, number][]) => `<g class="oop__fresh">${at(fresh)}</g><g class="oop__off" data-hl="lag">${at(old)}</g>`;
    const steps = [1, 2, 3, 4, 5, 6, 7, 8];
    expect(renderToStaticMarkup(<OnOffPanel kind="on" />)).toContain(groups(steps.map((t) => [t, t - 1]), []));
    expect(ppo).toContain(groups([[1, 0], [5, 4]], [[2, 0], [3, 0], [4, 0], [6, 4], [7, 4], [8, 4]]));
    expect(off).toContain(groups([], steps.map((t) => [t, OO_MU])));
  });

  it('the older data carries the key lag together with the readout of the largest lag', () => {
    for (const kind of OO_KINDS) {
      const html = renderToStaticMarkup(<OnOffPanel kind={kind} />);
      expect(html, kind).toContain('<g class="oop__off" data-hl="lag"');
      expect(count(html, /<p class="oop__row" data-hl="lag">/g), kind).toBe(1);
      expect(count(html, /data-hl=/g), kind).toBe(2);
    }
  });

  it('the readouts', () => {
    const read = (kind: (typeof OO_KINDS)[number]) => text(renderToStaticMarkup(<OnOffPanel kind={kind} />).split('oop__read')[1]);
    expect(read('on')).toContain('新采 8 批（每次更新前采一批）');
    expect(read('on')).toContain('一批数据最多用 1 次');
    expect(read('on')).toContain('数据最多落后 0 步');
    expect(read('ppo')).toContain('新采 2 批（θ₀、θ₄ 各一批）');
    expect(read('ppo')).toContain('一批数据最多用 4 次');
    expect(read('ppo')).toContain('数据最多落后 3 步');
    expect(read('replay')).toContain('新采 8 批（缓冲区只留最近 6 批）');
    expect(read('replay')).toContain('一批数据最多用 6 次');
    expect(read('replay')).toContain('数据最多落后 5 步');
    expect(read('offline')).toContain('新采 0 批（数据集是事先采好的）');
    expect(read('offline')).toContain('一批数据最多用 8 次');
    expect(read('offline')).toContain('数据来自行为策略 μ，不是哪一版 θ');
    const html = renderToStaticMarkup(<OnOffPanel kind="replay" />);
    expect(html).toContain('<b data-v="sampled">8</b>');
    expect(html).toContain('<b data-v="reuse">6</b>');
    expect(html).toContain('<b data-v="lag">5</b>');
  });

  it('the label for screen readers is built from the same numbers', () => {
    const label = (kind: (typeof OO_KINDS)[number]) => renderToStaticMarkup(<OnOffPanel kind={kind} />).match(/aria-label="([^"]*)"/)![1];
    expect(label('on')).toBe('8 次更新各用当前策略刚采的一批数据：新采 8 批，一批数据最多用 1 次，数据最多落后 0 步');
    expect(label('ppo')).toBe('θ₀ 采的一批数据用于第 1 到 4 次更新，θ₄ 采的用于第 5 到 8 次：新采 2 批，一批数据最多用 4 次，数据最多落后 3 步');
    expect(label('replay')).toBe('每次更新前采一批放进缓冲区，缓冲区只留最近 6 批，每次更新从里面的全部数据抽样：新采 8 批，一批数据最多用 6 次，数据最多落后 5 步');
    expect(label('offline')).toBe('8 次更新都只用行为策略 μ 事先采好的数据集，不再采样：一批数据最多用 8 次');
  });
});
