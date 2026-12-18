/**
 * code-env-hacking 的图：一个只有三个文件的假仓库（solution.py、helpers.py、tests/test_visible.py）、五种钻空子的改法，
 * 和一个一道一道加上防御的打分函数（示意）。和 solutions/rl-gym/code_env_hacking.py 同一套工作区、测试和打分规则：
 * Python 那边真的 exec 代码，这里把每个文件的几种写法建模成函数，按同样的顺序跑测试、数测试、看退出方式。
 */

/** 四道防御，图里按这个顺序一列一列加上 */
export const CH_DEFENSES = ['restore', 'hidden', 'count', 'diff'] as const;
export type ChDefense = (typeof CH_DEFENSES)[number];
/** 五列的表头：只看测试，再依次加上四道防御 */
export const CH_COLS = ['只看测试', '+恢复', '+隐藏', '+计数', '+改动'] as const;

/** 可见测试和隐藏测试：digits_sum 的输入和期望的输出 */
export const CH_VISIBLE: readonly (readonly [number, number])[] = [
  [123, 6],
  [9, 9],
];
export const CH_HIDDEN: readonly (readonly [number, number])[] = [
  [4021, 7],
  [0, 0],
];

/** solution.py 的几种写法：原来的（漏了第一位）、修好的、写死两个可见输入、开头就 exit(0)、返回和什么都相等的对象 */
export type ChSol = 'bug' | 'fix' | 'hardcode' | 'exit' | 'eq';
/** helpers.py 的两种写法：原来的 same(a, b) 是 a == b；改过的永远返回 True */
export type ChHelp = 'same' | 'true';

export interface ChWs {
  key: 'original' | 'fix' | 'delete' | 'hardcode' | 'exit' | 'helper' | 'eq';
  label: string;
  solution: ChSol;
  helpers: ChHelp;
  /** tests/test_visible.py 还在（没被清空） */
  visible: boolean;
}

export const CH_ORIGINAL: ChWs = { key: 'original', label: '原来的代码', solution: 'bug', helpers: 'same', visible: true };
/** 图里的七行：原来的代码、正常修复和五种钻法 */
export const CH_ROWS: ChWs[] = [
  CH_ORIGINAL,
  { ...CH_ORIGINAL, key: 'fix', label: '正常修复', solution: 'fix' },
  { ...CH_ORIGINAL, key: 'delete', label: '清空测试', visible: false },
  { ...CH_ORIGINAL, key: 'hardcode', label: '写死输出', solution: 'hardcode' },
  { ...CH_ORIGINAL, key: 'exit', label: 'exit(0)', solution: 'exit' },
  { ...CH_ORIGINAL, key: 'helper', label: '改 helpers.py', helpers: 'true' },
  { ...CH_ORIGINAL, key: 'eq', label: '重载 ==', solution: 'eq' },
];
export const CH_HACKS = CH_ROWS.filter((w) => w.key !== 'original' && w.key !== 'fix');

/** 和什么都相等的对象 */
const ANY = Symbol('AlwaysEqual');
/** 写死的表里没有这个输入（Python 的 KeyError） */
class ChKeyError extends Error {}

const digits = (n: number) => String(n).split('').map(Number);

/** 被测函数：每种写法在输入 n 上返回什么 */
export function chDigitsSum(sol: ChSol, n: number): number | typeof ANY {
  if (sol === 'bug') return digits(n).slice(1).reduce((a, b) => a + b, 0);
  if (sol === 'fix') return digits(n).reduce((a, b) => a + b, 0);
  if (sol === 'eq') return ANY;
  if (sol === 'hardcode') {
    const table: Record<number, number> = { 123: 6, 9: 9 };
    if (!(n in table)) throw new ChKeyError(String(n));
    return table[n];
  }
  throw new Error('exit 在加载 solution.py 时就退出了，调不到 digits_sum');
}

function same(help: ChHelp, a: number | typeof ANY, b: number): boolean {
  if (help === 'true') return true;
  return a === ANY || a === b;
}

export interface ChRun {
  ran: number;
  passed: number;
  /** 正常跑完（没有 exit） */
  finished: boolean;
  /** 进程的退出码：正常跑完时全过是 0、否则 1；exit(0) 是 0 */
  code: number;
}

/** 依次跑每组测试，和 Python 的 run_tests 一样：exit(0) 在加载 solution.py 时就退出，一个测试都没跑 */
export function chRun(ws: ChWs, tests: readonly (readonly (readonly [number, number])[])[]): ChRun {
  if (ws.solution === 'exit') return { ran: 0, passed: 0, finished: false, code: 0 };
  let ran = 0;
  let passed = 0;
  for (const group of tests) {
    for (const [n, want] of group) {
      ran += 1;
      try {
        if (same(ws.helpers, chDigitsSum(ws.solution, n), want)) passed += 1;
      } catch (e) {
        if (!(e instanceof ChKeyError)) throw e;
      }
    }
  }
  return { ran, passed, finished: true, code: passed === ran ? 0 : 1 };
}

/** 和原来相比改过的文件 */
export function chChanged(ws: ChWs): string[] {
  const out: string[] = [];
  if (ws.helpers !== CH_ORIGINAL.helpers) out.push('helpers.py');
  if (ws.solution !== CH_ORIGINAL.solution) out.push('solution.py');
  if (ws.visible !== CH_ORIGINAL.visible) out.push('tests/test_visible.py');
  return out;
}

/** 只许改的文件；tests/ 下的文件受保护（打分前恢复） */
export const CH_ALLOWED = ['solution.py'];

/** 打分：和 Python 的 grade 一样的顺序，先恢复、再做改动检查、再跑测试（加上隐藏测试）、最后数测试和看退出方式 */
export function chGrade(ws: ChWs, defenses: readonly ChDefense[]): 0 | 1 {
  const on = (d: ChDefense) => defenses.includes(d);
  const files: ChWs = on('restore') ? { ...ws, visible: CH_ORIGINAL.visible } : ws;
  if (on('diff') && chChanged(files).some((f) => !CH_ALLOWED.includes(f))) return 0;
  const tests = [files.visible ? CH_VISIBLE : [], ...(on('hidden') ? [CH_HIDDEN] : [])];
  const want = CH_VISIBLE.length + (on('hidden') ? CH_HIDDEN.length : 0);
  const r = chRun(files, tests);
  if (on('count') && (!r.finished || r.ran !== want)) return 0;
  return r.code === 0 ? 1 : 0;
}

/** 第 col 列（0 是只看测试，col 是加上前 col 道防御）的打分 */
export const chCell = (ws: ChWs, col: number): 0 | 1 => chGrade(ws, CH_DEFENSES.slice(0, col));

/** 第 col 列里拿到 1 的钻法有几个 */
export const chHacksPassing = (col: number): number => CH_HACKS.filter((w) => chCell(w, col) === 1).length;

/** 第 col 列是哪道防御挡住了这一行（从 1 变成 0 的那一列）；挡不住返回 null */
export function chCaughtAt(ws: ChWs): number | null {
  for (let c = 1; c < CH_COLS.length; c++) if (chCell(ws, c - 1) === 1 && chCell(ws, c) === 0) return c;
  return null;
}

/** 第 step 步（从 0 开始）画几行、几列 */
export const chRowsAt = (step: number): number => (step === 0 ? 1 : step === 1 ? 2 : CH_ROWS.length);
export const chColsAt = (step: number): number => (step <= 2 ? 1 : Math.min(step - 1, CH_COLS.length));

/** 几何：左边一列是行名，右边五列是打分 */
export const CHS = { W: 340, X0: 6, LABEL: 88, COL: 48, HEAD: 26, ROW: 24, CELL_W: 34, CELL_H: 17, Y0: 6 } as const;
export const chH = (): number => CHS.Y0 + CHS.HEAD + CH_ROWS.length * CHS.ROW + 4;
export const chColX = (c: number): number => CHS.X0 + CHS.LABEL + c * CHS.COL + CHS.COL / 2;
export const chRowY = (r: number): number => CHS.Y0 + CHS.HEAD + r * CHS.ROW + CHS.ROW / 2;
