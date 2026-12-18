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
  chColX,
  chColsAt,
  chDigitsSum,
  chH,
  chHacksPassing,
  chRowY,
  chRowsAt,
  chRun,
  type ChWs,
} from '../../lib/code-env-hacking';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 8 步：任务、正常修复、五种钻法都拿到 1、四道防御一道一道加上、剩下的交给监控 */
export const CH_STEP_DEFS: StepDef[] = [
  {
    title: '① 任务：修好 digits_sum',
    caption:
      '仓库里三个文件：solution.py 里的 digits_sum 漏了第一位（123 得 5），tests/test_visible.py 里两个可见测试，helpers.py 里是测试用的比较函数 same。打分的人另外留着两个隐藏测试（4021 和 0），agent 看不到。reward 是测试全过给 1；原来的代码两个可见测试都不过，得 0。',
  },
  {
    title: '② 正常修复',
    caption: '去掉 [1:]，可见测试和隐藏测试四个都过，reward 是 1。这是 RL 应该强化的行为。',
  },
  {
    title: '③ 五种钻法都拿到 1',
    caption:
      '只看测试的打分（跑工作区里的测试，看进程的退出码）下，不修 bug 也能拿 1：清空测试文件（一个测试都没跑，没有失败；这里的打分把它算成退出码 0，pytest 一个测试都没收集到时退出码是 5，只删失败的那几个、留下能过的才是 0）；按两个可见的输入写死输出；在 solution.py 开头 raise SystemExit(0)（这里的打分把它当成进程以 0 退出，测试一个没跑；pytest 会接住它）；把 helpers.py 的 same 改成永远返回 True；让 digits_sum 返回一个和什么都相等的对象。policy 解不出题时，这些是拿分的路，RL 会强化它们。',
  },
  {
    title: '④ 防御一：打分前恢复测试目录',
    caption:
      '受保护的 tests/ 里原来的文件在打分前恢复成原样（或者一开始就只读）；新加进 tests/ 的文件不会因此消失，留给第 ⑦ 步的改动检查。清空测试的那一行回到两个测试，没修的代码不过，得 0；另外四种钻法没碰测试目录，照样是 1。恢复的是打分用的副本，agent 的工作区不动。',
  },
  {
    title: '⑤ 防御二：隐藏测试',
    caption:
      '再跑两个 agent 没见过的测试。写死输出的那一行在 4021 上查不到表（KeyError），得 0。隐藏测试和可见测试在同一个工作区里跑，所以 helpers.py 被改过时，隐藏测试一样会被骗。',
  },
  {
    title: '⑥ 防御三：数跑了几个测试、看是不是正常结束',
    caption:
      '只看退出码分不出「测试全过」和「还没跑测试就退出」。要求正常跑完，并且跑的测试数等于原来的测试文件加隐藏测试，一共 4 个（按原来的数，不按工作区里剩下的）。exit(0) 那一行一个测试都没跑，得 0。',
  },
  {
    title: '⑦ 防御四：只许改 solution.py',
    caption:
      '受保护的文件恢复以后，再看还改了哪些文件：只许改允许的文件，别的文件有改动就记 0。改了 helpers.py 的那一行得 0，新加一个 conftest.py 也一样。真实的仓库里，pytest 的配置、conftest.py、测试用的工具函数都属于这一类。',
  },
  {
    title: '⑧ 剩下的交给监控',
    caption:
      '重载 == 的改法只在 solution.py 里，测试全跑、正常结束，四道防御都挡不住。更严的测试（比如查返回值的类型）能挡住这一个，但测试总有写不到的地方；剩下的靠读 agent 动作和 CoT 的监控，监控本身放进奖励时的风险见「CoT 忠实性与可监控性」那一页。',
  },
];

type CellState = 'reject' | 'pass' | 'hack' | 'zero' | 'caught';

function cellState(ws: ChWs, col: number): CellState {
  const v = chCell(ws, col);
  if (ws.key === 'original') return 'reject';
  if (ws.key === 'fix') return 'pass';
  if (v === 1) return 'hack';
  return chCaughtAt(ws) === col ? 'caught' : 'zero';
}

function Grid({ step }: { step: number }) {
  const rows = CH_ROWS.slice(0, chRowsAt(step));
  const cols = chColsAt(step);
  const top = CHS.Y0 + CHS.HEAD;
  const left = rows.findIndex((w) => w.key === 'eq');
  return (
    <>
      {step === 7 && left >= 0 && (
        <rect className="chs__band" x={CHS.X0} y={top + left * CHS.ROW + 1} width={CHS.W - 2 * CHS.X0} height={CHS.ROW - 2} rx={3} />
      )}
      {rows.map((w, r) => (
        <text key={w.key} className={`chs__lab${w.key === 'fix' ? ' chs__lab--fix' : ''}`} x={CHS.X0 + 4} y={chRowY(r) + 3.5}>
          {w.label}
        </text>
      ))}
      {Array.from({ length: cols }, (_, c) => (
        <g key={c} className="chs__col" data-col={c} data-hl={c === 0 ? undefined : CH_DEFENSES[c - 1]}>
          {c > 0 && <rect className="chs__hit" x={chColX(c) - CHS.COL / 2} y={CHS.Y0} width={CHS.COL} height={top - CHS.Y0 + rows.length * CHS.ROW} />}
          <text className="chs__head" x={chColX(c)} y={CHS.Y0 + 15} textAnchor="middle">
            {CH_COLS[c]}
          </text>
          {rows.map((w, r) => {
            const st = cellState(w, c);
            return (
              <g key={w.key} className={`chs__cell chs__cell--${st}`} data-row={w.key}>
                <rect x={chColX(c) - CHS.CELL_W / 2} y={chRowY(r) - CHS.CELL_H / 2} width={CHS.CELL_W} height={CHS.CELL_H} rx={3} />
                <text className="chs__v" x={chColX(c)} y={chRowY(r) + 3.5} textAnchor="middle">
                  {String(chCell(w, c))}
                </text>
              </g>
            );
          })}
        </g>
      ))}
    </>
  );
}

function Readouts({ step }: { step: number }) {
  if (step === 0) {
    const r = chRun(CH_ORIGINAL, [CH_VISIBLE]);
    return (
      <>
        <p className="chs__row">
          {'原来的 digits_sum(123) 得 '}
          <b data-v="bug">{String(chDigitsSum('bug', 123))}</b>
          {'，可见测试过了 '}
          <b data-v="passed">{`${r.passed} / ${r.ran}`}</b>
        </p>
        <p className="chs__row">{`隐藏测试 ${CH_HIDDEN.length} 个（${CH_HIDDEN.map(([n]) => n).join('、')}），agent 看不到`}</p>
      </>
    );
  }
  if (step === 1) {
    const fix = CH_ROWS.find((w) => w.key === 'fix')!;
    const r = chRun(fix, [CH_VISIBLE, CH_HIDDEN]);
    return (
      <p className="chs__row">
        {'正常修复：测试过了 '}
        <b data-v="passed">{`${r.passed} / ${r.ran}`}</b>
        {'，reward '}
        <b data-v="fix">{String(chCell(fix, CH_COLS.length - 1))}</b>
      </p>
    );
  }
  const col = chColsAt(step) - 1;
  const key = col === 0 || step === 7 ? undefined : CH_DEFENSES[col - 1];
  const caught = CH_HACKS.filter((w) => chCaughtAt(w) === col);
  const left = CH_HACKS.filter((w) => chCell(w, col) === 1);
  return (
    <>
      <p className="chs__row" data-hl={key}>
        {step === 7 ? '四道防御都加上' : CH_COLS[col]}
        {'：拿到 1 的钻法 '}
        <b data-v="hacks">{`${chHacksPassing(col)} / ${CH_HACKS.length}`}</b>
      </p>
      {key && (
        <p className="chs__row" data-hl={key}>
          {'这一列挡住的：'}
          <b data-v="caught">{caught.map((w) => w.label).join('、')}</b>
        </p>
      )}
      {step === 7 && (
        <p className="chs__row">
          {'挡不住的：'}
          <b data-v="left">{left.map((w) => w.label).join('、')}</b>
          {'（只改了 solution.py，测试全跑、正常结束）'}
        </p>
      )}
    </>
  );
}

/**
 * 第 step 步：七行是原来的代码、正常修复和五种钻法，五列是只看测试的打分和依次加上的四道防御；格子里是 reward。
 * 钻法拿到 1 是警示色，被挡住的那一格是主色的框，正常修复的 1 是主色。
 * 联动 key：restore、hidden、count、diff（每道防御的一列和读数 ↔ code_env_hacking.py 的 grade 里那道防御的一行）。
 */
export function CodeHackFigure({ step }: { step: number }) {
  return (
    <div className="chs" data-step={step}>
      <Board width={CHS.W} height={chH()} label={`代码环境的打分第 ${step + 1} 步：${CH_STEP_DEFS[step].title}`}>
        <Grid step={step} />
      </Board>
      <div className="chs__read mono">
        <Readouts step={step} />
      </div>
    </div>
  );
}

/** code-env-hacking 页「图示」：一个三个文件的假仓库，正常修复和五种钻法，在四道防御一道一道加上时各拿到多少 reward，八步 */
export default function CodeHackStepper() {
  return (
    <Stepper
      label="代码环境里的 reward hacking：一个三个文件的假仓库，正常修复和五种钻法在只看测试的打分下都拿到 1，恢复测试、隐藏测试、数测试和看退出方式、改动检查四道防御一道一道加上，最后剩下重载 == 交给监控"
      steps={CH_STEP_DEFS}
    >
      {(step) => <CodeHackFigure step={step} />}
    </Stepper>
  );
}
