import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import AnnealTimelinePanel from '../../src/components/viz/AnnealTimelinePanel';
import {
  AN_BRANCH_AT,
  AN_BRANCH_LEN,
  AN_BRANCH_N,
  AN_DECAY,
  AN_FLOOR,
  AN_KINDS,
  AN_NAMES,
  AN_WARMUP,
  ANP,
  anBand,
  anBranchLr,
  anCandidates,
  anCosineLr,
  anEvalCost,
  anPanel,
  anPath,
  anPct,
  anpCandY,
  anpX,
  anpY,
  anSwitches,
  anWsdLr,
  type AnnealKind,
} from '../../src/lib/anneal-recipes';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const text = (html: string) => html.replace(/<[^>]+>/g, '');
const render = (kind: AnnealKind) => renderToStaticMarkup(<AnnealTimelinePanel kind={kind} />);
/** 一个 <g class="…"> 里的 rect 个数 */
const rects = (html: string, cls: string) => {
  const m = html.match(new RegExp(`<g class="${cls}"[^>]*>(.*?)</g>`));
  return m ? count(m[1], /<rect /g) : 0;
};
/** svg 里一类字（class）的文字，按出现顺序 */
const texts = (html: string, cls: string) => [...html.matchAll(new RegExp(`<text class="${cls}"[^>]*>([^<]*)</text>`, 'g'))].map((m) => m[1]);

describe('the three schedules', () => {
  it('the toy run warms up over 2%, cosine ends at 10% of the peak, WSD decays over the last 20%, and 3 branches of 10% leave at 50%', () => {
    expect(AN_KINDS).toEqual(['cosine', 'wsd', 'branch']);
    expect(AN_NAMES).toEqual({ cosine: '单阶段余弦', wsd: 'WSD 退火换数据', branch: '分叉短退火' });
    expect([AN_WARMUP, AN_FLOOR, AN_DECAY, AN_BRANCH_AT, AN_BRANCH_LEN, AN_BRANCH_N]).toEqual([0.02, 0.1, 0.2, 0.5, 0.1, 3]);
  });

  it('cosine rises linearly to the peak, then falls from 1 to the floor along a half cosine, 0.55 halfway and 0.19 at 80% (the twins of cosine_lr)', () => {
    expect(anCosineLr(0)).toBe(0);
    expect(anCosineLr(0.01)).toBeCloseTo(0.5, 12);
    expect(anCosineLr(0.02)).toBe(1);
    expect(anCosineLr(0.51)).toBeCloseTo(0.55, 12);
    expect(anCosineLr(0.5)).toBeCloseTo(0.5644232099072449, 12);
    expect(anCosineLr(0.8)).toBeCloseTo(0.18936387015941958, 12);
    expect(anCosineLr(0.8).toFixed(2)).toBe('0.19');
    expect(anCosineLr(1)).toBeCloseTo(0.1, 12);
    // 预热以后一路往下
    for (let i = 2; i < 100; i++) expect(anCosineLr((i + 1) / 100)).toBeLessThan(anCosineLr(i / 100));
    expect(() => anCosineLr(-0.01)).toThrow();
    expect(() => anCosineLr(1.01)).toThrow();
  });

  it('WSD holds 1 up to 80% and falls linearly to 0 at the end; the switch point is pinned on both sides', () => {
    expect(anWsdLr(0)).toBe(0);
    expect(anWsdLr(0.01)).toBeCloseTo(0.5, 12);
    expect(anWsdLr(0.02)).toBe(1);
    expect(anWsdLr(0.5)).toBe(1);
    expect(anWsdLr(0.8 - 1e-9)).toBe(1);
    expect(anWsdLr(0.8)).toBeCloseTo(1, 12);
    expect(anWsdLr(0.8 + 1e-6)).toBeLessThan(1);
    expect(anWsdLr(0.9)).toBeCloseTo(0.5, 12);
    expect(anWsdLr(1)).toBe(0);
    expect(() => anWsdLr(1.01)).toThrow();
  });

  it('a branch starts at 1 on the 50% checkpoint and reaches 0 after 10%, and nowhere else', () => {
    expect(anBranchLr(0.5)).toBe(1);
    expect(anBranchLr(0.55)).toBeCloseTo(0.5, 12);
    expect(anBranchLr(0.6)).toBeCloseTo(0, 12);
    expect(() => anBranchLr(0.49)).toThrow();
    expect(() => anBranchLr(0.61)).toThrow();
  });

  it('the data, the switch points and the cost of evaluating one dataset differ by recipe', () => {
    expect(anBand('cosine')).toEqual([{ from: 0, to: 1, mix: 'main' }]);
    for (const k of ['wsd', 'branch'] as const)
      expect(anBand(k)).toEqual([
        { from: 0, to: 0.8, mix: 'main' },
        { from: 0.8, to: 1, mix: 'anneal' },
      ]);
    expect(anCandidates('cosine')).toEqual([]);
    expect(anCandidates('wsd')).toEqual([]);
    expect(anCandidates('branch')).toEqual(Array(3).fill({ from: 0.5, to: 0.6, mix: 'cand' }));
    expect(anSwitches('cosine')).toEqual([]);
    expect(anSwitches('wsd')).toEqual([0.8]);
    expect(anSwitches('branch')).toEqual([0.5, 0.8]);
    expect(AN_KINDS.map(anEvalCost)).toEqual([1, 0.2, 0.1]);
    expect([0, 0.1, 0.2, 0.8, 1].map(anPct)).toEqual(['0%', '10%', '20%', '80%', '100%']);
  });
});

describe('geometry', () => {
  it('maps progress to 22–350 and the learning rate to 60–8, with the bands and ticks below the axis', () => {
    expect([anpX(0), anpX(0.02), anpX(0.5), anpX(0.6), anpX(0.8), anpX(1)]).toEqual([22, 28.56, 186, 218.8, 284.4, 350]);
    expect([anpY(0), anpY(0.1), anpY(0.5), anpY(1)]).toEqual([60, 54.8, 34, 8]);
    expect([0, 1, 2].map(anpCandY)).toEqual([78, 83.5, 89]);
    expect(ANP.BASE).toBeLessThan(ANP.BAND_Y);
    expect(ANP.BAND_Y + ANP.BAND_H).toBeLessThan(ANP.CAND_Y);
    expect(anpCandY(2) + ANP.CAND_H + 8).toBeLessThan(ANP.TICK_Y);
    expect(ANP.TICK_Y).toBeLessThan(ANP.H);
    expect(ANP.X1).toBeLessThan(ANP.W);
    expect(() => anpX(1.5)).toThrow();
    expect(() => anpY(-0.1)).toThrow();
    expect(() => anpCandY(3)).toThrow();
    expect(() => anpCandY(0.5)).toThrow();
  });

  it('anPath samples n segments between the ends', () => {
    expect(anPath((x) => x, 0, 1, 2)).toBe('M22,60 L186,34 L350,8');
    expect(() => anPath((x) => x, 0, 1, 0)).toThrow();
  });

  it('each panel draws its own learning rate: cosine as one path, WSD and the branch split into the plain part and the decay', () => {
    const c = anPanel('cosine');
    expect(c.plain).toBe('');
    expect(c.lit.startsWith('M22,60 L28.56,8 ')).toBe(true);
    expect(c.lit.endsWith(' L350,54.8')).toBe(true);
    expect(count(c.lit, /L/g)).toBe(99); // 预热一段，加上余弦段的 98 段
    expect(c.ramp).toBe('');
    const w = anPanel('wsd');
    expect(w.plain).toBe('M22,60 L28.56,8 L284.4,8');
    expect(w.lit).toBe('M284.4,8 L350,60');
    expect(w.ramp).toBe('');
    const b = anPanel('branch');
    expect([b.plain, b.lit]).toEqual([w.plain, w.lit]);
    expect(b.ramp).toBe('M186,8 L218.8,60');
    expect(AN_KINDS.map((k) => anPanel(k).ticks)).toEqual([[0, 1], [0, 0.8, 1], [0, 0.5, 0.8, 1]]);
    expect(AN_KINDS.map((k) => [anPanel(k).switchText, anPanel(k).evalText])).toEqual([
      ['不换', '100%'],
      ['80% 处', '20%'],
      ['50%（分叉）和 80% 处', '10%'],
    ]);
  });
});

describe('<AnnealTimelinePanel />', () => {
  it('cosine: one keyed path, one band of the main mixture, no candidates', () => {
    const h = render('cosine');
    expect(h).toContain('data-anp="cosine"');
    expect(count(h, /data-hl="cosine"/g)).toBe(1);
    expect(count(h, /data-hl="decay"/g)).toBe(0);
    expect(count(h, /data-hl="mix"/g)).toBe(0);
    expect(rects(h, 'anp__band')).toBe(1);
    expect(count(h, /class="anp__main"/g)).toBe(1);
    expect(count(h, /class="anp__anneal"/g)).toBe(0);
    expect(count(h, /class="anp__cand"/g)).toBe(0);
    expect(count(h, /class="anp__hit"/g)).toBe(1);
    expect(count(h, /anp__plain/g)).toBe(0);
    expect(count(h, /anp__guide/g)).toBe(0);
    expect(texts(h, 'anp__tick')).toEqual(['1', '0', '0', '100%']);
    expect(texts(h, 'anp__note')).toEqual([]);
  });

  it('WSD: the decay is keyed, the anneal band is keyed, one guide at 80%', () => {
    const h = render('wsd');
    expect(count(h, /data-hl="cosine"/g)).toBe(0);
    expect(count(h, /data-hl="decay"/g)).toBe(1);
    expect(count(h, /data-hl="mix"/g)).toBe(1);
    expect(h).toMatch(/<rect class="anp__main" x="22" y="66" width="262.4" height="7"><\/rect>/);
    expect(h).toMatch(/<rect class="anp__anneal" x="284.4" y="66" width="65.6" height="7" data-hl="mix"><\/rect>/);
    expect(count(h, /class="anp__hit"/g)).toBe(1);
    expect(count(h, /anp__ramp/g)).toBe(0);
    expect(count(h, /class="anp__guide"/g)).toBe(1);
    expect(h).toContain('<line class="anp__guide" x1="284.4" y1="8" x2="284.4" y2="73"></line>');
    expect(texts(h, 'anp__tick')).toEqual(['1', '0', '0', '80%', '100%']);
  });

  it('branch: the decay and the dashed ramp share the decay key, three candidate bars and the anneal band share mix', () => {
    const h = render('branch');
    expect(count(h, /data-hl="decay"/g)).toBe(1);
    expect(count(h, /data-hl="mix"/g)).toBe(2);
    expect(rects(h, 'anp__cands')).toBe(3);
    expect(count(h, /<rect class="anp__cand" x="186" y="(78|83.5|89)" width="32.8" height="4"><\/rect>/g)).toBe(3);
    expect(count(h, /class="anp__hit"/g)).toBe(2);
    expect(h).toContain('<path class="anp__lr anp__ramp" d="M186,8 L218.8,60"></path>');
    expect(count(h, /class="anp__guide"/g)).toBe(2);
    expect(texts(h, 'anp__tick')).toEqual(['1', '0', '0', '50%', '80%', '100%']);
    expect(texts(h, 'anp__note')).toEqual(['3 份候选数据，各退火一次', '× 3']);
  });

  it('the readouts and the label say where the data change and what one evaluation costs', () => {
    const want: Record<AnnealKind, [string, string, string]> = {
      cosine: ['不换', '100%', '（从头训一遍）'],
      wsd: ['80% 处', '20%', '（重做一次衰减）'],
      branch: ['50%（分叉）和 80% 处', '10%', '（一次短退火）'],
    };
    for (const k of AN_KINDS) {
      const h = render(k);
      const [sw, ev, why] = want[k];
      expect(h, k).toContain(`<b data-v="switch">${sw}</b>`);
      expect(h, k).toContain(`<b data-v="eval">${ev}</b>`);
      expect(text(h.slice(h.indexOf('anp__read'))), k).toContain(`换数据：${sw}评估一份数据要多训：${ev}${why}`);
      expect(count(h, /<p class="anp__row" data-hl="(switch|eval)">/g), k).toBe(2);
    }
    expect(render('cosine')).toContain('aria-label="单阶段余弦：学习率预热以后余弦降到峰值的 10%，数据全程一种配比；换数据：不换；评估一份数据要多训 100%"');
    expect(render('wsd')).toContain('aria-label="WSD 退火换数据：学习率预热、恒定，最后 20% 线性降到 0，80% 处换成退火的配比；换数据：80% 处；评估一份数据要多训 20%"');
    expect(render('branch')).toContain('aria-label="分叉短退火：同一条 WSD 主线，50% 的 checkpoint 上分出 3 次 10% 长的短退火，各混一份候选数据；换数据：50%（分叉）和 80% 处；评估一份数据要多训 10%"');
  });

  it('draws the guides and the bands under the learning rate, and the × 3 label above it', () => {
    const h = render('branch');
    const at = (s: string) => h.indexOf(s);
    expect(at('anp__guide')).toBeLessThan(at('anp__band'));
    expect(at('anp__band')).toBeLessThan(at('anp__cands'));
    expect(at('anp__cands')).toBeLessThan(at('anp__plain'));
    expect(at('anp__plain')).toBeLessThan(at('anp__seg'));
    expect(at('anp__seg')).toBeLessThan(at('>× 3<'));
  });
});
