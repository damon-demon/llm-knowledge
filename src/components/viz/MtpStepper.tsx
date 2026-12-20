import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';
import { MTP_DEPTH, MTP_LAMBDAS, MTP_N, MTP_T, MTX, mtpCount, mtpFmt, mtpPeak, mtpSeq, mtpSeqWeights, mtpTargets, mtpTok, mtpParallelWeights, mtxBar, mtxX, mtxY } from '../../lib/mtp-objective';

const next = mtpTargets(1);
const heads = mtpTargets(MTP_N);
const seq = mtpSeq(MTP_DEPTH);
const seqCount = mtpCount(next) + seq.flat().filter((c) => c !== null).length;
const POS = Array.from({ length: MTP_T }, (_, i) => i + 1);

export const MTP_STEPS: StepDef[] = [
  {
    title: '下一个 token',
    caption: `每个位置只预测紧接着的一个 token：${MTP_T} 个位置里 ${mtpCount(next)} 个有目标，最后一个位置后面没有 token（虚线框）。`,
  },
  {
    title: `并行的头（Gloeckle 等，n = ${MTP_N}）`,
    caption: `共享的主干在每个位置给出一个表示，${MTP_N} 个独立的头（各一层）分别预测往后第 1、2、3 个 token，再经过同一个 unembedding。${MTP_T * MTP_N} 格里 ${mtpCount(heads)} 格有目标；头 1 就是下一个 token 预测。`,
  },
  {
    title: `顺序的模块（DeepSeek-V3，深度 ${MTP_DEPTH}）`,
    caption: `主模型照常预测下一个 token。MTP 模块在每个位置把主模型的表示和下一个 token 的嵌入拼起来，过一个 Transformer 块，再用主模型的输出头预测往后第 2 个 token：${mtpCount(next)} + ${seqCount - mtpCount(next)} = ${seqCount} 个目标。深度 ${MTP_DEPTH} 就是本页的 n = ${MTP_DEPTH + 1}。`,
  },
  {
    title: '损失的权重',
    caption: `Gloeckle 等把 ${MTP_N} 个头的交叉熵直接相加；DeepSeek-V3 在主模型的交叉熵上加 λ/(n − 1) 乘各深度的交叉熵之和，λ ${MTP_LAMBDAS.map((l) => `${l.tokens} 是 ${l.lam}`).join('、')}。`,
  },
  {
    title: '一个头一个头地反传',
    caption: `一起反传时 ${MTP_N} 个头的 logits 和它们的梯度同时在显存里；先算完主干，再一个头一个头地前向、反传，把梯度累加到主干的输出上，最后主干只反传一次，峰值从 nV + d 降到 V + d（2404.19737 §2）。`,
  },
];

function TokenRow() {
  return (
    <g className="mtx__inrow">
      <text className="mtx__name" x={MTX.NAME_X} y={MTX.IN_Y + 15} textAnchor="end">
        输入
      </text>
      {POS.map((p) => (
        <g key={p}>
          <rect className="mtx__in" x={mtxX(p)} y={MTX.IN_Y} width={MTX.CELL_W} height={MTX.CELL_H} />
          <text className="mtx__v" x={mtxX(p) + MTX.CELL_W / 2} y={MTX.IN_Y + 15} textAnchor="middle">
            {mtpTok(p)}
          </text>
        </g>
      ))}
    </g>
  );
}

function TargetRow({ row, name, cells }: { row: number; name: string; cells: readonly (number | null)[] }) {
  const y = mtxY(row);
  return (
    <g className="mtx__row" data-row={row}>
      <text className="mtx__name" x={MTX.NAME_X} y={y + 15} textAnchor="end">
        {name}
      </text>
      <g className="mtx__targets" data-hl="target">
        {cells.map((c, i) => (c === null ? null : <rect key={i} className="mtx__cell" x={mtxX(i + 1)} y={y} width={MTX.CELL_W} height={MTX.CELL_H} />))}
      </g>
      {cells.map((c, i) =>
        c === null ? (
          <rect key={i} className="mtx__none" x={mtxX(i + 1)} y={y} width={MTX.CELL_W} height={MTX.CELL_H} />
        ) : (
          <text key={i} className="mtx__v" x={mtxX(i + 1) + MTX.CELL_W / 2} y={y + 15} textAnchor="middle">
            {mtpTok(c)}
          </text>
        ),
      )}
    </g>
  );
}

function Bars({ y0, title, rows }: { y0: number; title: string; rows: { name: string; w: number; note?: string }[] }) {
  return (
    <g className="mtx__group">
      <text className="mtx__head" x={MTX.X0} y={y0}>
        {title}
      </text>
      {rows.map((r, i) => {
        const y = y0 + 8 + i * 22;
        return (
          <g key={r.name}>
            <text className="mtx__name" x={MTX.NAME_X} y={y + 12} textAnchor="end">
              {r.name}
            </text>
            <rect className="mtx__bar" x={MTX.X0} y={y} width={mtxBar(r.w)} height={16} data-hl="weight" />
            <text className="mtx__v" x={MTX.X0 + mtxBar(r.w) + 6} y={y + 12}>
              {`${mtpFmt(r.w)}${r.note ? `（${r.note}）` : ''}`}
            </text>
          </g>
        );
      })}
    </g>
  );
}

function Memory({ y, name, one }: { y: number; name: string; one: boolean }) {
  const peak = mtpPeak(MTP_N, one);
  return (
    <g className="mtx__mem" data-logits={peak.logits}>
      <text className="mtx__name" x={MTX.NAME_X} y={y + 15} textAnchor="end">
        {name}
      </text>
      {Array.from({ length: peak.logits }, (_, i) => (
        <g key={i}>
          <rect className="mtx__logits" x={MTX.X0 + i * 102} y={y} width={96} height={MTX.CELL_H} data-hl="head" />
          <text className="mtx__v" x={MTX.X0 + i * 102 + 48} y={y + 15} textAnchor="middle">
            {one ? '这个头的 logits' : `头 ${i + 1} 的 logits`}
          </text>
        </g>
      ))}
      <rect className="mtx__trunk" x={MTX.X0 + peak.logits * 102} y={y} width={24} height={MTX.CELL_H} data-hl="trunk" />
      <text className="mtx__v" x={MTX.X0 + peak.logits * 102 + 12} y={y + 15} textAnchor="middle">
        d
      </text>
    </g>
  );
}

export function MtpFigure({ step }: { step: number }) {
  if (!(Number.isInteger(step) && step >= 0 && step < MTP_STEPS.length)) throw new Error(`step ${step} out of range`);
  const lams = MTP_LAMBDAS.map((l) => mtpSeqWeights(MTP_DEPTH, l.lam)[1]);
  return (
    <div className="mtx" data-step={step}>
      <Board width={MTX.W} height={MTX.H} label={`多 token 预测第 ${step + 1} 步：${MTP_STEPS[step].title}`}>
        {step <= 2 && <TokenRow />}
        {step === 0 && <TargetRow row={0} name="下一个 token" cells={next[0]} />}
        {step === 1 && heads.map((cells, h) => <TargetRow key={h} row={h} name={`头 ${h + 1}`} cells={cells} />)}
        {step === 1 && (
          <g className="mtx__sharedbox" data-hl="shared">
            <rect className="mtx__shared" x={MTX.X0} y={mtxY(MTP_N) + 4} width={MTP_T * MTX.COL - (MTX.COL - MTX.CELL_W)} height={20} />
            <text className="mtx__v" x={MTX.X0 + (MTP_T * MTX.COL - (MTX.COL - MTX.CELL_W)) / 2} y={mtxY(MTP_N) + 18} textAnchor="middle">
              {`共享的 unembedding（${MTP_N} 个头共用一个）`}
            </text>
          </g>
        )}
        {step === 2 && <TargetRow row={0} name="主模型" cells={next[0]} />}
        {step === 2 && (
          <g className="mtx__row" data-row={1}>
            <text className="mtx__name" x={MTX.NAME_X} y={mtxY(1) + 15} textAnchor="end">
              拼上的嵌入
            </text>
            <g className="mtx__embeds" data-hl="embed">
              {seq[0].map((c, i) => (c === null ? null : <rect key={i} className="mtx__emb" x={mtxX(i + 1)} y={mtxY(1)} width={MTX.CELL_W} height={MTX.CELL_H} />))}
            </g>
            {seq[0].map((c, i) =>
              c === null ? null : (
                <text key={i} className="mtx__v" x={mtxX(i + 1) + MTX.CELL_W / 2} y={mtxY(1) + 15} textAnchor="middle">
                  {mtpTok(c.embed)}
                </text>
              ),
            )}
          </g>
        )}
        {step === 2 && <TargetRow row={2} name={`MTP 模块 ${MTP_DEPTH}`} cells={seq[0].map((c) => (c === null ? null : c.target))} />}
        {step === 3 && (
          <>
            <Bars y0={26} title={`Gloeckle 等，n = ${MTP_N}`} rows={mtpParallelWeights(MTP_N).map((w, i) => ({ name: `头 ${i + 1}`, w }))} />
            <Bars
              y0={112}
              title={`DeepSeek-V3，深度 ${MTP_DEPTH}`}
              rows={[{ name: '主模型', w: 1 }, ...MTP_LAMBDAS.map((l, i) => ({ name: 'MTP', w: lams[i], note: l.tokens }))]}
            />
          </>
        )}
        {step === 4 && (
          <>
            <Memory y={mtxY(0)} name="一起反传" one={false} />
            <Memory y={mtxY(2)} name="一个头一个头" one />
          </>
        )}
      </Board>
      <div className="mtx__read">
        {step === 0 && (
          <p className="mtx__row-read" data-hl="target">
            有目标的位置：<b data-v="targets">{mtpCount(next)}</b> 个（共 {MTP_T} 个位置）
          </p>
        )}
        {step === 1 && (
          <>
            <p className="mtx__row-read" data-hl="target">
              有目标的格子：<b data-v="targets">{mtpCount(heads)}</b> 个（{MTP_T} × {MTP_N} = {MTP_T * MTP_N} 格）
            </p>
            <p className="mtx__row-read" data-hl="shared">
              unembedding：<b data-v="shared">{MTP_N} 个头共用 1 个</b>
            </p>
          </>
        )}
        {step === 2 && (
          <>
            <p className="mtx__row-read" data-hl="target">
              有目标的格子：<b data-v="targets">{`${mtpCount(next)} + ${seqCount - mtpCount(next)} = ${seqCount}`}</b> 个
            </p>
            <p className="mtx__row-read" data-hl="embed">
              拼进模块的嵌入：<b data-v="embed">{`${mtpTok(seq[0][0]!.embed)} 到 ${mtpTok(seq[0][MTP_T - MTP_DEPTH - 2]!.embed)}`}</b>
            </p>
          </>
        )}
        {step === 3 && (
          <p className="mtx__row-read" data-hl="weight">
            MTP 的权重 λ/(n − 1)：<b data-v="weight">{lams.map(mtpFmt).join(' → ')}</b>（主模型是 1）
          </p>
        )}
        {step === 4 && (
          <>
            <p className="mtx__row-read" data-hl="head">
              同时放着的 logits：<b data-v="head">{`${mtpPeak(MTP_N, false).logits} 份 → ${mtpPeak(MTP_N, true).logits} 份`}</b>（按一个位置算，每份是词表大小 V）
            </p>
            <p className="mtx__row-read" data-hl="trunk">
              主干输出的梯度：<b data-v="trunk">d 维</b>，各个头的梯度累加在这里，主干只反传一次
            </p>
          </>
        )}
      </div>
    </div>
  );
}

export default function MtpStepper() {
  return (
    <Stepper
      label="一条 6 个 token 的序列上，下一个 token 预测、3 个并行的头和深度 1 的顺序模块各有哪些目标，两种做法的损失怎样加权，以及一个头一个头地反传时显存里同时放着几份 logits"
      steps={MTP_STEPS}
    >
      {(step) => <MtpFigure step={step} />}
    </Stepper>
  );
}
