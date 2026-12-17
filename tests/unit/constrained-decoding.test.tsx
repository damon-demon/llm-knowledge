import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { CD_STEP_DEFS, ConstrainedFigure, cdFrame } from '../../src/components/viz/ConstrainedStepper';
import { CD, CD_ACCEPT, CD_EOS, CD_LOGITS0, CD_VOCAB, cdChipX, cdDistortion, cdForced, cdIndex, cdLabel, cdMasked, cdNext, cdSx, cdTokenize, cdWalk } from '../../src/lib/constrained-decoding';

const v = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const labels = (m: Map<number, number>) => [...m.keys()].map(cdLabel);
const unescape = (s: string | undefined) => s?.replace(/&quot;/g, '"');

/** 不经过自动机的暴力检查：列出语言里数字最多 3 位的所有串，状态 s 取一个走到 s 的前缀，看「前缀 + token」是不是某个串的开头 */
const D = [...'0123456789'];
const DIGIT_STRINGS = [...D, ...D.flatMap((a) => D.map((b) => a + b)), ...D.flatMap((a) => D.flatMap((b) => D.map((c) => a + b + c)))];
const LANGUAGE = DIGIT_STRINGS.map((d) => `{"n":${d}}`);
const REACH = ['', '{', '{"', '{"n', '{"n"', '{"n":', '{"n":1', '{"n":1}'];

describe('constrained-decoding automaton and index', () => {
  it('the automaton reads {"n": then digits then }, and only state 7 accepts', () => {
    for (const s of LANGUAGE) expect(cdWalk(0, s), s).toBe(CD_ACCEPT);
    for (const s of ['{"n":}', '{"n"1}', '{"m":1}', '{"n":1}}', '{"n":a}']) expect(cdWalk(0, s) === CD_ACCEPT, s).toBe(false);
    expect(cdWalk(0, '{"n":')).toBe(5);
    expect(cdNext(6, '}')).toBe(7);
    expect(cdNext(7, '}')).toBeNull();
  });
  it('multi-character tokens cross states: {" from 0 to 2, ": from 3 to 5, 17 from 5 to 6; ": is illegal at 1', () => {
    expect(cdWalk(0, '{"')).toBe(2);
    expect(cdWalk(3, '":')).toBe(5);
    expect(cdWalk(5, '17')).toBe(6);
    expect(cdWalk(6, '17')).toBe(6);
    expect(cdWalk(1, '":')).toBeNull();
  });
  it('the index lists the legal tokens of every state, the end token only in the accepting state', () => {
    const index = cdIndex();
    expect(index.map(labels)).toEqual([['{', '{"'], ['"'], ['n'], ['"', '":'], [':'], ['1', '17'], ['1', '17', '}'], ['结束']]);
    expect(index[3].get(4)).toBe(5);
    expect(index[CD_ACCEPT].get(CD_EOS)).toBe(CD_ACCEPT);
  });
  it('the index agrees with a brute-force check on prefixes of strings in the language', () => {
    const index = cdIndex();
    REACH.forEach((pre, s) => {
      expect(cdWalk(0, pre), pre).toBe(s);
      CD_VOCAB.forEach((text, t) => {
        const ok = text === null ? LANGUAGE.includes(pre) : LANGUAGE.some((w) => w.startsWith(pre + text));
        expect(index[s].has(t), `state ${s}, token ${cdLabel(t)}`).toBe(ok);
      });
    });
  });
  it('the forced text: {"n": from the start, "n": after {, nothing where the digits branch or after }', () => {
    expect(cdForced(0)).toEqual({ text: '{"n":', to: 5 });
    expect(cdForced(1)).toEqual({ text: '"n":', to: 5 });
    expect(cdForced(5)).toEqual({ text: '', to: 5 });
    expect(cdForced(6)).toEqual({ text: '', to: 6 });
    expect(cdForced(CD_ACCEPT)).toEqual({ text: '', to: CD_ACCEPT });
  });
  it('retokenising the forced text takes the longest legal token: {" n ":, not five single characters', () => {
    expect(cdTokenize(0, '{"n":').map(cdLabel)).toEqual(['{"', 'n', '":']);
    expect(cdTokenize(1, '"n":').map(cdLabel)).toEqual(['"', 'n', '":']);
    expect(cdTokenize(5, '17}').map(cdLabel)).toEqual(['17', '}']);
    expect(() => cdTokenize(0, 'n')).toThrow();
  });
  it('the mask: the unconstrained argmax is ", after masking {" 0.731 and { 0.269', () => {
    const m = cdMasked(0, CD_LOGITS0);
    expect(m[1]).toBeCloseTo(0.731059, 6);
    expect(m[0]).toBeCloseTo(0.268941, 6);
    expect(m.filter((p) => p > 0)).toHaveLength(2);
    expect(CD_LOGITS0.indexOf(Math.max(...CD_LOGITS0))).toBe(3);
  });
  it('distortion: masking step by step gives 0.75 / 0.25, conditioning on a grammatical output 0.625 / 0.375', () => {
    const d = cdDistortion();
    expect(d.masked[0]).toBeCloseTo(0.75, 12);
    expect(d.masked[1]).toBeCloseTo(0.25, 12);
    expect(d.conditioned[0]).toBeCloseTo(0.625, 12);
    expect(d.conditioned[1]).toBeCloseTo(0.375, 12);
  });
  it('the geometry fits: states and chips inside the board, the grid above the bottom', () => {
    expect(cdSx(0) - CD.R - 2.5).toBeGreaterThanOrEqual(0);
    expect(cdSx(7) + CD.R + 2.5).toBeLessThanOrEqual(CD.W);
    expect(cdChipX(9) + CD.CHIP_W).toBeLessThanOrEqual(CD.W);
    expect(CD.GRID_Y0 + CD.GRID * 8).toBeLessThanOrEqual(CD.H);
    expect(CD.BAR_Y0 - CD.BAR_H).toBeGreaterThan(CD.CHIP_Y + CD.CHIP_H);
  });
});

describe('ConstrainedFigure', () => {
  it('five steps, each with a title', () => {
    expect(CD_STEP_DEFS).toHaveLength(5);
    expect(cdFrame(0).state).toBe(0);
    expect(cdFrame(2).state).toBe(5);
    expect(cdFrame(3).spans).toEqual([{ from: 0, to: 5, label: '{"n":', kind: 'jump' }]);
  });
  it('step 1: two legal chips under the index key, eight masked, the whole index below, the readout lists them', () => {
    const html = renderToStaticMarkup(<ConstrainedFigure step={0} />);
    expect(count(html, /class="cdx__chip cdx__chip--ok" data-hl="index"/g)).toBe(2);
    expect(count(html, /class="cdx__cell" data-hl="index"/g)).toBe(12);
    expect(count(html, /class="cdx__rowlabel"/g)).toBe(8);
    expect(count(html, /cdx__chip--no/g)).toBe(8);
    expect(unescape(v(html, 'legal'))).toBe('{、{"');
    expect(v(html, 'masked')).toBe('8');
    expect(count(html, /cdx__state--on" data-s="0"/g)).toBe(1);
    expect(count(html, /data-hl="eos"/g)).toBe(2);
    expect(html).not.toContain('<!-- -->');
  });
  it('step 2: grey bars for all ten tokens, accent bars only for the two legal ones, no index', () => {
    const html = renderToStaticMarkup(<ConstrainedFigure step={1} />);
    expect(count(html, /cdx__cell/g)).toBe(0);
    expect(html.match(/<g class="cdx__free">(.*?)<\/g>/)?.[1].match(/<rect/g)).toHaveLength(10);
    expect(html.match(/<g class="cdx__masked" data-hl="mask">(.*?)<\/g>/)?.[1].match(/<rect/g)).toHaveLength(2);
    expect([unescape(v(html, 'free')), unescape(v(html, 'pick')), v(html, 'p-pick'), v(html, 'p-other')]).toEqual(['"', '{"', '0.731', '0.269']);
    expect(html).not.toContain('<!-- -->');
  });
  it('step 3: three token spans under the walk key and the whole index', () => {
    const html = renderToStaticMarkup(<ConstrainedFigure step={2} />);
    expect(count(html, /class="cdx__span cdx__span--tok" data-hl="walk"/g)).toBe(3);
    expect(count(html, /class="cdx__cell" data-hl="index"/g)).toBe(12);
    expect(count(html, /class="cdx__cell" data-hl="eos"/g)).toBe(1);
    expect(count(html, /class="cdx__rowlabel"/g)).toBe(8);
    expect([unescape(v(html, 'decoded')), v(html, 'calls'), v(html, 'state')]).toEqual(['{" n ":', '3', '5']);
    expect(count(html, /cdx__state--on" data-s="5"/g)).toBe(1);
    expect(html).not.toContain('<!-- -->');
  });
  it('step 4: one jump span, no model call, the same tokens after retokenising, the index below', () => {
    const html = renderToStaticMarkup(<ConstrainedFigure step={3} />);
    expect(count(html, /class="cdx__cell"/g)).toBe(13);
    expect(count(html, /class="cdx__span cdx__span--jump" data-hl="jump"/g)).toBe(1);
    expect(count(html, /cdx__span--tok/g)).toBe(0);
    expect([unescape(v(html, 'forced')), v(html, 'calls'), unescape(v(html, 'retok'))]).toEqual(['{"n":', '0', '{" n ":']);
    expect(html).toContain('逐个解码要 3 次');
    expect(html).toContain(`width="${cdSx(5) - cdSx(0) - 2}"`);
  });
  it('step 5: the state-5 bars and the two distributions over whole outputs, no index', () => {
    const html = renderToStaticMarkup(<ConstrainedFigure step={4} />);
    expect(count(html, /cdx__cell/g)).toBe(0);
    expect(html.match(/<g class="cdx__masked" data-hl="mask">(.*?)<\/g>/)?.[1].match(/data-t="(\d)"/g)).toEqual(['data-t="6"', 'data-t="7"']);
    expect([v(html, 'm1'), v(html, 'm17'), v(html, 'c1'), v(html, 'c17')]).toEqual(['0.750', '0.250', '0.625', '0.375']);
    expect(html.match(/cdx__chip--ok" data-hl="index" data-t="(\d)"/g)).toEqual(['cdx__chip--ok" data-hl="index" data-t="6"', 'cdx__chip--ok" data-hl="index" data-t="7"']);
    expect(html).not.toContain('<!-- -->');
  });
});
