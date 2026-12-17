import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { DLM_STEP_DEFS, RemaskFigure } from '../../src/components/viz/RemaskStepper';
import { commitCount, DL, DL_GRID, DLM_ANSWER, DLM_CONF, DLM_L, DLM_STEP_COUNT, DLM_WRONG, dlX, dlY, frameAt, predOf, runSampler } from '../../src/lib/remask';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const texts = (html: string, cls: string) => [...html.matchAll(new RegExp(`<g class="${cls}" data-p="(\\d)"><rect[^>]*></rect><text[^>]*>([^<]*)</text>`, 'g'))].map((m) => `${m[1]}${m[2]}`);

describe('remask data', () => {
  it('each round commits ⌊L·k/N⌋ − ⌊L·(k−1)/N⌋ tokens, which add up to L', () => {
    expect([1, 2, 3, 4].map((k) => commitCount(k, 4, 8))).toEqual([2, 2, 2, 2]);
    // 8 个位置分 3 轮：不能整除时前面少、后面多
    expect([1, 2, 3].map((k) => commitCount(k, 3, 8))).toEqual([2, 3, 3]);
    expect([1, 2].map((k) => commitCount(k, 2, 4))).toEqual([2, 2]);
  });
  it('full mode: every round predicts all masked positions and keeps the 2 most confident, not left to right', () => {
    const rounds = runSampler('full');
    expect(rounds.map((r) => r.keep)).toEqual([
      [0, 7],
      [1, 6],
      [3, 5],
      [2, 4],
    ]);
    expect(rounds.map((r) => r.pred.length)).toEqual([8, 6, 4, 2]);
    expect(rounds.map((r) => r.visible)).toEqual([8, 8, 8, 8]);
    expect(rounds[3].after).toEqual(DLM_ANSWER);
  });
  it('a committed token never changes and is never predicted again', () => {
    for (const mode of ['full', 'block'] as const) {
      const rounds = runSampler(mode);
      const seen = new Set<number>();
      for (const r of rounds) {
        for (const q of r.pred) expect(seen.has(q.p)).toBe(false);
        for (const p of r.keep) seen.add(p);
        for (const p of seen) expect(r.after[p]).toBe(DLM_ANSWER[p]);
      }
      expect(seen.size).toBe(DLM_L);
    }
  });
  it('the wrong first guess has low confidence, is remasked and later predicted correctly', () => {
    expect(predOf(DLM_WRONG.r, DLM_WRONG.p)).toBe('今');
    expect(predOf(1, DLM_WRONG.p)).toBe('明');
    const first = runSampler('full')[0];
    expect(first.pred.find((q) => q.p === DLM_WRONG.p)).toEqual({ p: 2, token: '今', conf: 0.35 });
    expect(first.keep).not.toContain(DLM_WRONG.p);
    expect(first.after[DLM_WRONG.p]).toBeNull();
    // 每一轮要比较的置信度互不相同：选谁不靠排序的先后
    for (const r of [...runSampler('full'), ...runSampler('block')]) expect(new Set(r.pred.map((q) => q.conf)).size).toBe(r.pred.length);
  });
  it('block mode: block 1 is finished before block 2 starts, and the model sees only up to the current block', () => {
    const rounds = runSampler('block');
    expect(rounds.map((r) => r.keep)).toEqual([
      [0, 1],
      [2, 3],
      [5, 7],
      [4, 6],
    ]);
    expect(rounds.map((r) => r.visible)).toEqual([4, 4, 8, 8]);
    expect(rounds[0].after.slice(4)).toEqual([undefined, undefined, undefined, undefined]);
    expect(rounds[1].after.slice(0, 4)).toEqual(DLM_ANSWER.slice(0, 4));
    for (const r of rounds.slice(2)) expect(r.pred.every((q) => q.p >= 4)).toBe(true);
  });
  it('the five frames: rows, revealed count, forward passes and positions per pass', () => {
    const frames = [0, 1, 2, 3, 4].map(frameAt);
    expect(frames.map((f) => f.rows.map((r) => r.label))).toEqual([
      ['开始'],
      ['开始', '第 1 轮预测'],
      ['开始', '第 1 轮预测', '第 1 轮后'],
      ['第 1 轮后', '第 2 轮后', '第 3 轮后', '第 4 轮后'],
      ['第 1 轮后', '第 2 轮后', '第 3 轮后', '第 4 轮后'],
    ]);
    expect(frames.map((f) => f.done)).toEqual([0, 0, 2, 8, 8]);
    expect(frames.map((f) => f.calls)).toEqual([0, 1, 1, 4, 4]);
    expect(frames.map((f) => f.width)).toEqual([8, 8, 8, 8, 4]);
    expect(frames.map((f) => f.block)).toEqual([false, false, false, false, true]);
    expect(frames[1].rows[1].cells.map((c) => c.kind)).toEqual(['top', 'pred', 'wrong', 'pred', 'pred', 'pred', 'pred', 'top']);
    expect(frames[4].rows[0].cells.map((c) => c.kind)).toEqual(['new', 'new', 'mask', 'mask', 'none', 'none', 'none', 'none']);
    expect(() => frameAt(DLM_STEP_COUNT)).toThrow();
  });
  it('the geometry fits: 8 cells inside the board, 4 rows above the bottom', () => {
    expect(DL_GRID).toBe(8 * DL.CW + 7 * DL.G);
    expect(dlX(DLM_L - 1) + DL.CW).toBeLessThanOrEqual(DL.W - 4);
    // 第 1 轮预测那一行下面还有置信度的小字
    expect(dlY(3) + DL.CH).toBeLessThanOrEqual(DL.H - 2);
    expect(dlY(1) + DL.CH + 9).toBeLessThan(dlY(2));
  });
});

describe('RemaskFigure', () => {
  it('step 1: eight [M] cells under the prompt and the position numbers', () => {
    const html = renderToStaticMarkup(<RemaskFigure step={0} />);
    expect(count(html, /class="dlx__cell dlx__cell--mask"/g)).toBe(DLM_L);
    expect(html).toContain('提示：周末做什么？');
    expect([...html.matchAll(/<g class="dlx__idx">(.*?)<\/g>/g)][0][1].match(/>(\d)</g)).toHaveLength(DLM_L);
    expect(html).toContain('<b data-v="done">0 / 8</b>');
    expect(html).toContain('<b data-v="calls">0</b>');
    expect(html).not.toContain('data-hl="pred"');
    expect(html).not.toContain('data-hl="block"');
    expect(html).not.toContain('<!-- -->');
  });
  it('step 2: one prediction row with a confidence under every cell, the wrong guess marked', () => {
    const html = renderToStaticMarkup(<RemaskFigure step={1} />);
    expect(count(html, /<g class="dlx__state dlx__state--pred" data-hl="pred">/g)).toBe(1);
    expect([...html.matchAll(/<text class="dlx__conf"[^>]*>([^<]+)<\/text>/g)].map((m) => m[1])).toEqual(DLM_CONF[0].map((c) => c.toFixed(2)));
    expect(texts(html, 'dlx__cell dlx__cell--pred dlx__cell--wrong')).toEqual(['2今']);
    expect(texts(html, 'dlx__cell dlx__cell--pred dlx__cell--top')).toEqual(['0我', '7。']);
    expect(html).toMatch(/<p class="dlx__row" data-hl="pred">前向 <b data-v="calls">1<\/b> 次，每次算 <b data-v="width">8<\/b> 个回答位置<\/p>/);
    expect(html).not.toContain('<!-- -->');
  });
  it('steps 3–4: the kept tokens are grouped under keep, the rest go back to [M]', () => {
    const s3 = renderToStaticMarkup(<RemaskFigure step={2} />);
    expect(count(s3, /<g class="dlx__new" data-hl="keep">/g)).toBe(1);
    expect(texts(s3, 'dlx__cell dlx__cell--new')).toEqual(['0我', '7。']);
    expect(count(s3, /class="dlx__cell dlx__cell--mask"/g)).toBe(DLM_L + 6);
    expect(s3).toContain('<b data-v="done">2 / 8</b>');
    expect(count(s3, /<g class="dlx__state dlx__state--pred" data-hl="pred">/g)).toBe(1);
    expect(s3).toContain('<p class="dlx__row" data-hl="pred">前向 <b data-v="calls">1</b> 次');
    const s4 = renderToStaticMarkup(<RemaskFigure step={3} />);
    expect(count(s4, /<g class="dlx__new" data-hl="keep">/g)).toBe(4);
    expect(texts(s4, 'dlx__cell dlx__cell--new')).toEqual(['0我', '7。', '1们', '6园', '3天', '5公', '2明', '4去']);
    expect(count(s4, /class="dlx__conf"/g)).toBe(0);
    expect(s4).toContain('<b data-v="done">8 / 8</b>');
    expect(s4).toContain('<b data-v="calls">4</b>');
    for (const h of [s3, s4]) expect(h).not.toContain('<!-- -->');
  });
  it('step 5: two block brackets, empty cells for the block not yet generated and 4 positions per pass', () => {
    const html = renderToStaticMarkup(<RemaskFigure step={4} />);
    expect(count(html, /data-hl="block"/g)).toBe(2);
    expect([...html.matchAll(/<g class="dlx__blk"><path[^>]*><\/path><text[^>]*>([^<]+)<\/text>/g)].map((m) => m[1])).toEqual(['块 1（KV 缓存）', '块 2']);
    expect(html).not.toContain('class="dlx__idx"');
    // 第 1、2 轮块 2 还没生成：各 4 个空格子
    expect(count(html, /class="dlx__cell dlx__cell--none"/g)).toBe(8);
    expect(texts(html, 'dlx__cell dlx__cell--new')).toEqual(['0我', '1们', '2明', '3天', '5公', '7。', '4去', '6园']);
    expect(html).toContain('<b data-v="width">4</b>');
    expect(html).not.toContain('<!-- -->');
  });
  it('five steps; captions cite only papers from before June 2026, and the figure says it is a sketch', () => {
    expect(DLM_STEP_DEFS).toHaveLength(DLM_STEP_COUNT);
    const text = DLM_STEP_DEFS.map((s) => `${s.title} ${s.caption ?? ''}`).join(' ');
    for (const id of ['2406.07524', '2502.09992', '2503.09573']) expect(text).toContain(id);
    expect(text).not.toMatch(/\b26(0[6-9]|1[0-2])\.\d{5}\b/);
    expect(renderToStaticMarkup(<RemaskFigure step={0} />)).toMatch(/<p class="dlx__note">示意：/);
  });
});
