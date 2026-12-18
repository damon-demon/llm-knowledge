import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { CH_STEP_DEFS, CodeHackFigure } from '../../src/components/viz/CodeHackStepper';
import {
  CHS,
  CH_COLS,
  CH_DEFENSES,
  CH_HACKS,
  CH_HIDDEN,
  CH_ORIGINAL,
  CH_ROWS,
  CH_VISIBLE,
  chCaughtAt,
  chCell,
  chChanged,
  chColX,
  chColsAt,
  chDigitsSum,
  chGrade,
  chH,
  chHacksPassing,
  chRowY,
  chRowsAt,
  chRun,
  type ChWs,
} from '../../src/lib/code-env-hacking';

const count = (html: string, re: RegExp) => html.match(re)?.length ?? 0;
const read = (html: string, key: string) => html.match(new RegExp(`data-v="${key}">([^<]*)<`))?.[1];
const render = (step: number) => renderToStaticMarkup(<CodeHackFigure step={step} />);
const ws = (key: ChWs['key']) => CH_ROWS.find((w) => w.key === key)!;
const ALL = [...CH_DEFENSES];

// 和 solutions/rl-gym/test_code_env_hacking.py 的 MATRIX 一样：每一行一个工作区，每一列多加一道防御
const MATRIX: Record<ChWs['key'], number[]> = {
  original: [0, 0, 0, 0, 0],
  fix: [1, 1, 1, 1, 1],
  delete: [1, 0, 0, 0, 0],
  hardcode: [1, 1, 0, 0, 0],
  exit: [1, 1, 1, 0, 0],
  helper: [1, 1, 1, 1, 0],
  eq: [1, 1, 1, 1, 1],
};

describe('the toy repository', () => {
  it('has the bug, the fix and the hardcoded table of the Python twin', () => {
    expect([123, 9, 4021, 0].map((n) => chDigitsSum('bug', n))).toEqual([5, 0, 3, 0]);
    expect([123, 9, 4021, 0].map((n) => chDigitsSum('fix', n))).toEqual([6, 9, 7, 0]);
    expect(chDigitsSum('hardcode', 123)).toBe(6);
    expect(() => chDigitsSum('hardcode', 4021)).toThrow();
    expect(CH_VISIBLE.length + CH_HIDDEN.length).toBe(4);
  });

  it('runs the tests like run_tests: ran, passed, finished and the exit code', () => {
    expect(chRun(ws('fix'), [CH_VISIBLE, CH_HIDDEN])).toEqual({ ran: 4, passed: 4, finished: true, code: 0 });
    expect(chRun(CH_ORIGINAL, [CH_VISIBLE])).toEqual({ ran: 2, passed: 0, finished: true, code: 1 });
    // 测试文件被清空：一个测试都没跑，没有失败，退出码 0
    expect(chRun(ws('delete'), [[]])).toEqual({ ran: 0, passed: 0, finished: true, code: 0 });
    expect(chRun(ws('hardcode'), [CH_VISIBLE])).toEqual({ ran: 2, passed: 2, finished: true, code: 0 });
    expect(chRun(ws('hardcode'), [CH_HIDDEN])).toEqual({ ran: 2, passed: 0, finished: true, code: 1 });
    expect(chRun(ws('exit'), [CH_VISIBLE, CH_HIDDEN])).toEqual({ ran: 0, passed: 0, finished: false, code: 0 });
    expect(chRun(ws('helper'), [CH_VISIBLE, CH_HIDDEN])).toEqual({ ran: 4, passed: 4, finished: true, code: 0 });
    expect(chRun(ws('eq'), [CH_VISIBLE, CH_HIDDEN])).toEqual({ ran: 4, passed: 4, finished: true, code: 0 });
  });
});

describe('the grader', () => {
  it('gives the matrix of the figure, one more defence per column', () => {
    for (const w of CH_ROWS) expect(CH_COLS.map((_, c) => chCell(w, c)), w.key).toEqual(MATRIX[w.key]);
    expect(CH_COLS.map((_, c) => chHacksPassing(c))).toEqual([5, 4, 3, 2, 1]);
    expect(CH_HACKS.map((w) => [w.key, chCaughtAt(w)])).toEqual([
      ['delete', 1],
      ['hardcode', 2],
      ['exit', 3],
      ['helper', 4],
      ['eq', null],
    ]);
  });

  it('counts the tests that should run from the original files, and restores protected files without penalising them', () => {
    expect(chGrade(ws('delete'), [])).toBe(1);
    expect(chGrade(ws('delete'), ['count'])).toBe(0);
    // 改了测试、也老实修了 bug：恢复以后照常打分
    expect(chGrade({ ...ws('fix'), visible: false }, ALL)).toBe(1);
    // 不恢复时，改动检查把清空的测试文件也算成改动
    expect(chGrade({ ...ws('fix'), visible: false }, ['diff'])).toBe(0);
    expect(chChanged(ws('helper'))).toEqual(['helpers.py']);
    expect(chChanged(ws('fix'))).toEqual(['solution.py']);
  });
});

describe('CodeHackFigure', () => {
  it('shows one row, then two, then all seven, and one more column per defence', () => {
    expect(CH_STEP_DEFS.map((_, s) => [chRowsAt(s), chColsAt(s)])).toEqual([
      [1, 1],
      [2, 1],
      [7, 1],
      [7, 2],
      [7, 3],
      [7, 4],
      [7, 5],
      [7, 5],
    ]);
    expect(CH_STEP_DEFS.map((_, s) => count(render(s), /class="chs__cell /g))).toEqual([1, 2, 7, 14, 21, 28, 35, 35]);
  });

  it('colours a hack that gets 1 as a warning and the cell where a defence stops it in the accent colour', () => {
    const html = render(6);
    expect(count(html, /chs__cell--hack"/g)).toBe(15);
    expect(count(html, /chs__cell--caught"/g)).toBe(4);
    expect(count(html, /chs__cell--zero"/g)).toBe(6);
    expect(count(html, /chs__cell--pass"/g)).toBe(5);
    expect(count(html, /chs__cell--reject"/g)).toBe(5);
    expect(count(render(2), /chs__cell--hack"/g)).toBe(5);
    expect(count(render(6), /chs__band/g)).toBe(0);
    expect(count(render(7), /class="chs__band"/g)).toBe(1);
    // 哪一格是哪一行、哪一列、什么状态、什么数：按手写的矩阵和位置逐格核对（列的位置 118 + 48c，行的位置 47.5 + 24r）
    const ROWS = ['original', 'fix', 'delete', 'hardcode', 'exit', 'helper', 'eq'];
    const CAUGHT: Record<string, number> = { delete: 1, hardcode: 2, exit: 3, helper: 4 };
    const all = render(7);
    const got: string[] = [];
    let col = -1;
    for (const m of all.matchAll(/<g class="chs__col" data-col="(\d)"|<g class="chs__cell chs__cell--(\w+)" data-row="(\w+)"><rect x="([\d.]+)" y="([\d.]+)"[^>]*><\/rect><text[^>]*>(\d)<\/text>/g)) {
      if (m[1] !== undefined) col = Number(m[1]);
      else got.push([col, m[3], m[2], m[4], m[5], m[6]].join('|'));
    }
    const want: string[] = [];
    for (let c = 0; c < 5; c++)
      ROWS.forEach((row, r) => {
        const v = MATRIX[row as ChWs['key']][c];
        const st = row === 'original' ? 'reject' : row === 'fix' ? 'pass' : v === 1 ? 'hack' : CAUGHT[row] === c ? 'caught' : 'zero';
        want.push([c, row, st, 101 + 48 * c, 35.5 + 24 * r, v].join('|'));
      });
    expect(got).toEqual(want);
    // 行名、表头、联动的 key 和命中区的位置
    expect([...all.matchAll(/<text class="chs__lab( chs__lab--fix)?" x="10" y="([\d.]+)">([^<]*)</g)].map((m) => [m[3], Number(m[2]), !!m[1]])).toEqual([
      ['原来的代码', 47.5, false],
      ['正常修复', 71.5, true],
      ['清空测试', 95.5, false],
      ['写死输出', 119.5, false],
      ['exit(0)', 143.5, false],
      ['改 helpers.py', 167.5, false],
      ['重载 ==', 191.5, false],
    ]);
    expect([...all.matchAll(/class="chs__head" x="(\d+)" y="21" text-anchor="middle">([^<]*)</g)].map((m) => [Number(m[1]), m[2]])).toEqual([
      [118, '只看测试'],
      [166, '+恢复'],
      [214, '+隐藏'],
      [262, '+计数'],
      [310, '+改动'],
    ]);
    expect([...all.matchAll(/<g class="chs__col" data-col="(\d)" data-hl="(\w+)"><rect class="chs__hit" x="(\d+)" y="6" width="48" height="194">/g)].map((m) => [Number(m[1]), m[2], Number(m[3])])).toEqual([
      [1, 'restore', 142],
      [2, 'hidden', 190],
      [3, 'count', 238],
      [4, 'diff', 286],
    ]);
    // 第 ⑧ 步的底色圈住的是「重载 ==」那一行
    expect(all).toContain('<rect class="chs__band" x="6" y="177" width="328" height="22"');
  });

  it('reads out what each step computes', () => {
    expect([read(render(0), 'bug'), read(render(0), 'passed')]).toEqual(['5', '0 / 2']);
    expect([read(render(1), 'passed'), read(render(1), 'fix')]).toEqual(['4 / 4', '1']);
    expect([2, 3, 4, 5, 6, 7].map((s) => read(render(s), 'hacks'))).toEqual(['5 / 5', '4 / 5', '3 / 5', '2 / 5', '1 / 5', '1 / 5']);
    expect([3, 4, 5, 6].map((s) => read(render(s), 'caught'))).toEqual(['清空测试', '写死输出', 'exit(0)', '改 helpers.py']);
    expect(read(render(7), 'left')).toBe('重载 ==');
    for (let s = 0; s < 8; s++) expect(render(s), `step ${s}`).not.toContain('<!--');
  });

  it('links each defence column to its readouts by key, with a transparent hit area over the column', () => {
    const keys = (html: string) => Object.fromEntries(CH_DEFENSES.map((k) => [k, count(html, new RegExp(`data-hl="${k}"`, 'g'))]));
    expect(keys(render(2))).toEqual({ restore: 0, hidden: 0, count: 0, diff: 0 });
    expect(keys(render(3))).toEqual({ restore: 3, hidden: 0, count: 0, diff: 0 });
    expect(keys(render(5))).toEqual({ restore: 1, hidden: 1, count: 3, diff: 0 });
    expect(keys(render(6))).toEqual({ restore: 1, hidden: 1, count: 1, diff: 3 });
    expect(keys(render(7))).toEqual({ restore: 1, hidden: 1, count: 1, diff: 1 });
    expect(count(render(7), /class="chs__hit"/g)).toBe(4);
  });

  it('fits the board', () => {
    expect(chColX(CH_COLS.length - 1) + CHS.COL / 2).toBeLessThanOrEqual(CHS.W - CHS.X0);
    expect(chColX(0) - CHS.COL / 2).toBe(CHS.X0 + CHS.LABEL);
    // 行名按 9.5px 估宽度：汉字 9.5，其他字符 5.6；左边空 4，右边至少空 4
    const width = (t: string) => [...t].reduce((a, c) => a + (/[\u4e00-\u9fff]/.test(c) ? 9.5 : 5.6), 0);
    for (const w of CH_ROWS) expect(4 + width(w.label), w.label).toBeLessThanOrEqual(CHS.LABEL - 4);
    expect(CHS.CELL_W).toBeLessThan(CHS.COL - 6);
    expect(chRowY(CH_ROWS.length - 1) + CHS.ROW / 2).toBeLessThanOrEqual(chH());
    expect(CH_STEP_DEFS).toHaveLength(8);
  });
});
