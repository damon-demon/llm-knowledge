import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';
import {
  MG_DELTAS,
  MG_K,
  MG_P,
  MG_SEED,
  MGX,
  mgFigure,
  mgFmt,
  mgNorm,
  mgSignText,
  mgxX,
  mgxY,
} from '../../lib/model-merging';

const F = mgFigure();
const N = MG_DELTAS[0].length;
const kept = Math.floor(MG_K * N + 0.5);
const dims = (cols: number[]) => cols.map((j) => `第 ${j + 1}`).join('、');
const colList = (cols: number[]) => `${cols.map((j) => j + 1).join('、')}`;
const maxCut = Math.max(...MG_DELTAS.flatMap((d, t) => d.filter((x, j) => F.trimmed[t][j] === 0).map(Math.abs)));
const keptDare = F.masks.map((m) => m.filter(Boolean).length);
/** 图注里引用的格子，写法和格子里一样 */
const D = MG_DELTAS.map((d) => d.map(mgFmt));

export const MG_STEPS: StepDef[] = [
  {
    title: '任务向量',
    caption: `三个从同一个底座微调出来的模型，各减去底座的权重，得到 ${N} 维的任务向量 Δ₁、Δ₂、Δ₃（示意的数，主色是正数、紫色是负数）。有 ${F.conflictsRaw.length} 维三个向量的符号不全一样（列号是警示色），其中不少只是很小的值。`,
  },
  {
    title: '任务算术',
    caption: `任务算术把三个向量加起来再乘 λ，这里 λ = 1/3，就是三个模型权重的平均。第 2 维的 ${D[0][1]} 和 ${D[1][1]} 互相抵消，加上 Δ₃ 的 ${D[2][1]} 再平均只剩 ${mgFmt(F.avg[1])}；第 4 维只有 Δ₂ 动得多（${D[1][3]}），平均以后只剩 ${mgFmt(F.avg[3])}；第 5 维只剩 ${mgFmt(F.avg[4])}。`,
  },
  {
    title: 'TIES 修剪',
    caption: `TIES 的第一步：每个向量只留绝对值最大的 k = ${100 * MG_K}%（这里 ${kept} 个，论文不用验证集时取 20%），其余置 0（虚线框）。丢掉的值绝对值都不超过 ${mgFmt(maxCut)}；修剪以后，符号不一致的只剩${dims(F.conflictsTrim)} 维。`,
  },
  {
    title: 'TIES 选符号',
    caption: `第二步，每一维按修剪后的值之和定符号，看的是总量，不是票数。第 5 维两个是正的（${D[0][4]}、${D[1][4]}），一个是 ${D[2][4]}，和是 ${mgFmt(F.trimmed[0][4] + F.trimmed[1][4] + F.trimmed[2][4])}，选负号；和选出的符号相反的值（警示色虚线框）不参加合并。三个值都被修剪掉的维，符号是 0。`,
  },
  {
    title: 'TIES 合并',
    caption: `第三步，每一维只平均符号和选出的一致的非零值，再乘 λ = 1（论文不用验证集时的默认）。第 4 维只有 Δ₂ 的 ${D[1][3]}，结果是 ${mgFmt(F.ties[3])}；第 5 维是 ${mgFmt(F.ties[4])}；第 2 维是 ${D[0][1]} 和 ${D[2][1]} 的平均 ${mgFmt(F.ties[1])}。`,
  },
  {
    title: 'DARE',
    caption: `DARE 把每个向量的每一维以概率 p = ${MG_P} 丢掉（固定种子 ${MG_SEED} 的掩码，这次每个向量都留下 ${keptDare[0]} 个），留下的乘上 1/(1 − p) = ${1 / (1 - MG_P)}，期望不变，再按任务算术平均（λ = 1/3）。这一次 Δ₂ 第 4 维的 ${D[1][3]} 恰好被丢掉，结果只剩 ${mgFmt(F.dare[3])}。只有 ${N} 维时一次抽样的波动很大；DARE 论文在单个 SFT 模型上丢掉的是整个模型的增量里的 90%，70B 的模型甚至 99%。`,
  },
];

/** Δ 格子的样子：full 照常，cut 被修剪或丢掉（虚线框），against 和选出的符号相反（警示色虚线框） */
type Look = 'full' | 'cut' | 'against';

function look(step: number, t: number, j: number): Look {
  if (step === 2 || step === 3 || step === 4) {
    const x = F.trimmed[t][j];
    if (x === 0) return 'cut';
    if (step >= 3 && Math.sign(x) !== F.sign[j]) return 'against';
    return 'full';
  }
  if (step === 5) return F.masks[t][j] ? 'full' : 'cut';
  return 'full';
}

const tone = (x: number) => (x > 0 ? 'mgx__cell--pos' : x < 0 ? 'mgx__cell--neg' : 'mgx__cell--zero');

function Head({ step }: { step: number }) {
  const mark = new Set(step === 0 ? F.conflictsRaw : step === 2 ? F.conflictsTrim : []);
  return (
    <g className="mgx__head">
      {Array.from({ length: N }, (_, j) => (
        <text key={j} className={mark.has(j) ? 'mgx__col mgx__col--x' : 'mgx__col'} x={mgxX(j) + MGX.CELL_W / 2} y={MGX.HEAD_Y} textAnchor="middle">
          {String(j + 1)}
        </text>
      ))}
    </g>
  );
}

function Deltas({ step }: { step: number }) {
  return (
    <g className="mgx__deltas" data-hl={step === 0 ? 'tv' : undefined}>
      {MG_DELTAS.map((d, t) => {
        const y = mgxY(t);
        const cells = d.map((x0, j) => {
          const lk = look(step, t, j);
          const x = step === 5 && lk === 'full' ? F.dared[t][j] : x0;
          return { j, lk, x };
        });
        const cell = ({ j, lk, x }: { j: number; lk: Look; x: number }) => (
          <g key={j} className={`mgx__c mgx__c--${lk}`} data-t={t} data-j={j}>
            <rect className={lk === 'full' ? `mgx__cell ${tone(x)}` : `mgx__cell mgx__cell--${lk}`} x={mgxX(j)} y={y} width={MGX.CELL_W} height={MGX.CELL_H} />
            <text className={lk === 'full' ? 'mgx__v' : 'mgx__v mgx__v--dim'} x={mgxX(j) + MGX.CELL_W / 2} y={y + 15} textAnchor="middle">
              {mgFmt(x)}
            </text>
          </g>
        );
        const keep = step === 2 ? cells.filter((c) => c.lk !== 'cut') : [];
        return (
          <g key={t} className="mgx__row" data-row={t}>
            <text className="mgx__name" x={MGX.NAME_X} y={y + 15} textAnchor="end">
              {`Δ${'₁₂₃'[t]}`}
            </text>
            {step === 2 ? (
              <>
                {cells.filter((c) => c.lk === 'cut').map(cell)}
                <g className="mgx__kept" data-hl="trim">
                  {keep.map(cell)}
                </g>
              </>
            ) : (
              cells.map(cell)
            )}
          </g>
        );
      })}
    </g>
  );
}

function Signs() {
  return (
    <g className="mgx__signs" data-hl="elect">
      {F.sign.map((s, j) => (
        <g key={j}>
          <rect className={`mgx__sign mgx__sign--${s > 0 ? 'pos' : s < 0 ? 'neg' : 'zero'}`} x={mgxX(j)} y={MGX.SIGN_Y} width={MGX.CELL_W} height={MGX.SIGN_H} />
          <text className="mgx__v" x={mgxX(j) + MGX.CELL_W / 2} y={MGX.SIGN_Y + 13} textAnchor="middle">
            {mgSignText(s)}
          </text>
        </g>
      ))}
    </g>
  );
}

function Merged({ values, hl }: { values: number[]; hl: string }) {
  return (
    <g className="mgx__merged" data-hl={hl}>
      {values.map((x, j) => (
        <g key={j}>
          <rect className={`mgx__cell ${tone(x)}`} x={mgxX(j)} y={MGX.MERGE_Y} width={MGX.CELL_W} height={MGX.CELL_H} />
          <text className="mgx__v" x={mgxX(j) + MGX.CELL_W / 2} y={MGX.MERGE_Y + 15} textAnchor="middle">
            {mgFmt(x)}
          </text>
        </g>
      ))}
    </g>
  );
}

export function MergeFigure({ step }: { step: number }) {
  if (!(Number.isInteger(step) && step >= 0 && step < MG_STEPS.length)) throw new Error(`step ${step} out of range`);
  const merged = step === 1 ? F.avg : step === 4 ? F.ties : step === 5 ? F.dare : null;
  const hl = step === 1 ? 'ta' : step === 4 ? 'disjoint' : 'dare';
  return (
    <div className="mgx" data-step={step}>
      <Board width={MGX.W} height={MGX.H} label={`模型合并第 ${step + 1} 步：${MG_STEPS[step].title}`}>
        <Head step={step} />
        <Deltas step={step} />
        {(step === 3 || step === 4) && (
          <text className="mgx__name" x={MGX.NAME_X} y={MGX.SIGN_Y + 13} textAnchor="end">
            符号
          </text>
        )}
        {(step === 3 || step === 4) && <Signs />}
        {merged && (
          <text className="mgx__name" x={MGX.NAME_X} y={MGX.MERGE_Y + 15} textAnchor="end">
            合并
          </text>
        )}
        {merged && <Merged values={merged} hl={hl} />}
      </Board>
      <div className="mgx__read">
        {step === 0 && (
          <p className="mgx__row-read" data-hl="tv">
            符号不一致：<b data-v="conflict">{`${F.conflictsRaw.length}\u00a0维（第 ${colList(F.conflictsRaw)}\u00a0维）`}</b>
          </p>
        )}
        {step === 1 && (
          <p className="mgx__row-read" data-hl="ta">
            平均的范数：<b data-v="norm">{mgNorm(F.avg).toFixed(2)}</b>
          </p>
        )}
        {step === 2 && (
          <p className="mgx__row-read" data-hl="trim">
            每个向量留下：<b data-v="kept">{`${kept} / ${N}\u00a0个`}</b>
            {`，修剪以后符号不一致的 ${F.conflictsTrim.length}\u00a0维（第 ${colList(F.conflictsTrim)}\u00a0维）`}
          </p>
        )}
        {step === 3 && (
          <p className="mgx__row-read" data-hl="elect">
            选出的符号：<b data-v="sign">{F.sign.map(mgSignText).join(' ')}</b>
          </p>
        )}
        {step === 4 && (
          <p className="mgx__row-read" data-hl="disjoint">
            TIES 的范数：<b data-v="norm">{mgNorm(F.ties).toFixed(2)}</b>
            {`，平均是 ${mgNorm(F.avg).toFixed(2)}`}
          </p>
        )}
        {step === 5 && (
          <p className="mgx__row-read" data-hl="dare">
            DARE 的范数：<b data-v="norm">{mgNorm(F.dare).toFixed(2)}</b>
            {`，平均是 ${mgNorm(F.avg).toFixed(2)}；留下 ${keptDare.join('、')}\u00a0个`}
          </p>
        )}
      </div>
    </div>
  );
}

export default function MergeStepper() {
  return (
    <Stepper
      label="三个 8 维的示意任务向量怎样合并：任务向量、任务算术的平均、TIES 的修剪、选符号和不相交的合并，以及 DARE 的随机丢弃和放大"
      steps={MG_STEPS}
    >
      {(step) => <MergeFigure step={step} />}
    </Stepper>
  );
}
