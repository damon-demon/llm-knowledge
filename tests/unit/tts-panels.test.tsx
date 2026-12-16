import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import TtsPanel from '../../src/components/viz/TtsPanel';
import { BUDGET, criticalPath, DEPTH, finishY, keptCol, SEARCH_SCORES, TT, TT_SPAN, ttH, ttNodes, ttX, ttY, verifierCalls } from '../../src/lib/tts-panels';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;

describe('tts-panels data', () => {
  it('all three spend the same 12 steps', () => {
    for (const k of ['seq', 'par', 'search'] as const) expect(ttNodes(k)).toHaveLength(BUDGET);
    expect(DEPTH).toBe(4);
    expect(new Set(ttNodes('seq').map((n) => n.row)).size).toBe(12);
    expect(new Set(ttNodes('par').map((n) => n.row)).size).toBe(4);
  });
  it('the critical path is 12 steps for one long trajectory and 4 for parallel chains or a 4-level search', () => {
    expect([criticalPath('seq'), criticalPath('par'), criticalPath('search')]).toEqual([12, 4, 4]);
    expect([verifierCalls('seq'), verifierCalls('par'), verifierCalls('search')]).toEqual([0, 3, 12]);
  });
  it('the search keeps the best-scored candidate at every level and prunes the other two', () => {
    expect([0, 1, 2, 3].map(keptCol)).toEqual([1, 2, 1, 0]);
    const nodes = ttNodes('search');
    expect(nodes.filter((n) => !n.pruned).map((n) => n.score)).toEqual([0.8, 0.9, 0.85, 0.9]);
    expect(nodes.filter((n) => n.pruned)).toHaveLength(8);
    for (const row of SEARCH_SCORES) expect(row).toHaveLength(3);
  });
  it('rows, the answer box and the finish line fit in the board', () => {
    expect(ttX(2) + TT.NODE_W).toBe(TT.X0 + TT_SPAN);
    expect(TT.X0 + TT_SPAN).toBeLessThan(TT.W);
    expect(ttY(0)).toBeGreaterThan(TT.Q_H);
    expect(finishY('par')).toBe(finishY('search'));
    expect(finishY('seq')).toBeGreaterThan(ttY(12));
    for (const k of ['seq', 'par', 'search'] as const) expect(finishY(k) + 10).toBeLessThanOrEqual(ttH(k));
    expect(ttH('seq')).toBeGreaterThan(ttH('par'));
  });
});

describe('TtsPanel', () => {
  it('sequential: one column of 12 steps with a revision marker and no verifier', () => {
    const out = renderToStaticMarkup(<TtsPanel kind="seq" />);
    expect(out).toContain('<div class="tts" data-tts="seq">');
    expect(count(out, /class="viz-block viz-tone-muted tts__step"/g)).toBe(12);
    expect(out).toContain('>回头修改</text>');
    expect(out).toContain('<g class="tts__finish" data-hl="path">');
    expect(out).toContain('>第 12 步出答案</text>');
    expect(out.split('</svg>')[0]).not.toContain('data-hl="verify"'); // 图里没有验证器，只有读数的一行
    expect(out).toContain('<p class="tts__row" data-hl="path">关键路径：<b data-v="path">12</b> 步</p>');
    expect(out).toContain('<p class="tts__row" data-hl="verify">验证器打分：<b data-v="verify">0</b> 次</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('parallel: three chains of four steps and one box that votes or picks', () => {
    const out = renderToStaticMarkup(<TtsPanel kind="par" />);
    expect(count(out, /class="viz-block viz-tone-muted tts__step"/g)).toBe(12);
    expect(out).toContain('class="viz-block viz-tone-accent tts__agg" data-hl="verify"');
    expect(out).toContain('>投票或挑一条</text>');
    expect(out).toContain('>第 4 步出答案</text>');
    expect(out).toContain('<b data-v="verify">3</b> 次（Best-of-N；投票时 0 次）</p>');
    expect(out).not.toContain('<!-- -->');
  });
  it('search: four levels of three scored candidates, one kept per level', () => {
    const out = renderToStaticMarkup(<TtsPanel kind="search" />);
    expect(count(out, /class="viz-block viz-tone-accent tts__step tts__step--kept"/g)).toBe(4);
    expect(count(out, /class="viz-block viz-tone-muted tts__step tts__step--pruned"/g)).toBe(8);
    expect(count(out, /stroke-dasharray="4 3"/g)).toBe(8);
    expect(count(out, /class="tts__score" data-hl="verify"/g)).toBe(12);
    expect(out).toContain('>.85</text>');
    expect(out).toContain('<b data-v="path">4</b> 步，每层等一次打分</p>');
    expect(out).toContain('<b data-v="verify">12</b> 次</p>');
    expect(out).not.toContain('<!-- -->');
  });
});
