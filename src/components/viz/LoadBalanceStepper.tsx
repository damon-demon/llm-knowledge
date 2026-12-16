import { auxLoss, biasHistory, f2, f3, fb, gateOf, globalAux, LB, LB_E, LB_GATE_TOKEN, LB_PROBS, LB_STEP_COUNT, LB_T, lbBarX, lbBarY, lbChipW, lbChipX, loads, microAux, movedAt, snapshotAt } from '../../lib/load-balance';
import { Board } from './primitives/Board';
import { Stepper, type StepDef } from './Stepper';

/** 6 步的标题和说明：机制照 1701.06538、2101.03961、2408.15664、2412.19437、2501.11873 */
export const LB_STEPS: StepDef[] = [
  {
    title: '① 不加约束：路由塌缩到少数 expert',
    caption: '16 个 token、4 个 expert、每个 token 选 1 个：10 个 token 选了 e0，平均每个 expert 应该是 4 个。1701.06538 观察到 router 会收敛到总给同几个 expert 大权重的状态，而且这种不均衡会自我强化：被选得多的 expert 训练得更快，更容易被选中。',
  },
  {
    title: '② 辅助损失：N · Σ f · P',
    caption: 'Switch Transformer（2101.03961）在训练损失里加一项 N · Σ f · P（对 N 个 expert 求和）：f 是分到这个 expert 的 token 比例，不可导；P 是 router 给这个 expert 的平均概率，梯度从这里走。完全均匀时等于 1，这里是 1.313。论文乘上系数 α = 0.01 再加进总损失。',
  },
  {
    title: '③ aux-loss-free：按负载调偏置',
    caption: '2408.15664 不加辅助损失，给每个 expert 一个偏置 b，只加在选 expert 用的分数上：这一步负载高于平均的减 γ，低于平均的加 γ，等于平均的不动。这里 γ = 0.03，为了几步就看到效果。更新一次以后 token 3、8、15 换了 expert（描边的格子）。',
  },
  {
    title: '④ 再更新两次：每个 expert 4 个',
    caption: '三次以后正好均匀。DeepSeek-V3（2412.19437）用的就是这种做法，前 14.3T 个 token 的 γ 是 0.001，另外保留一项系数很小（α = 0.0001）的按序列统计的辅助损失。这里辅助损失的读数是 1，但它没有参与训练，只拿来看均衡的程度。',
  },
  {
    title: '⑤ 偏置只决定选谁，门权重用原始分数',
    caption: 'token 9 原来分数最高的是 e0；加上偏置以后 e3 最高，所以送到 e3。乘到 e3 输出上的门权重仍是原始的分数 0.332，不是加了偏置的 0.422（2408.15664 的式 3）：偏置只影响 token 送到哪个 expert，不改门权重的大小。',
  },
  {
    title: '⑥ 统计范围：按序列还是按整个 batch',
    caption: 'token 0–7 是序列 A，8–15 是序列 B。现在 A 只用 e0、e1，B 只用 e2、e3，整个 batch 是均匀的。按序列（或只有几条序列的 micro-batch）算辅助损失，A、B 各自不均匀，损失会把每条序列的 token 往 4 个 expert 上打散；2501.11873 认为这会妨碍 expert 按领域分工，改成在整个 batch 上统计 f。',
  },
];

if (LB_STEPS.length !== LB_STEP_COUNT) throw new Error('LB_STEPS must match LB_STEP_COUNT');

const SEQ = LB_T / 2;
const slash = (v: readonly (number | string)[]) => v.join(' / ');

/** 第 step 步：上面 16 个 token（格子里是选中的 expert），下面 4 根负载柱和平均负载的虚线，读数一行一行加上去 */
export function LoadBalanceFigure({ step }: { step: number }) {
  if (!(Number.isInteger(step) && step >= 0 && step < LB_STEP_COUNT)) throw new Error(`step ${step} out of range`);
  const snap = snapshotAt(step);
  const load = loads(snap.idx);
  const moved = new Set(movedAt(step));
  const showBias = step >= 2;
  const scope = step === 5;
  const gate = gateOf(LB_GATE_TOKEN, snap.bias);
  const sb = LB_PROBS[LB_GATE_TOKEN][gate.expert] + snap.bias[gate.expert];
  const meanY = lbBarY(LB_T / LB_E);
  const seqLoads = [snap.idx.slice(0, SEQ), snap.idx.slice(SEQ)].map((part) => loads(part));
  const seqAux = [0, 1].map((i) => auxLoss(LB_PROBS.slice(i * SEQ, (i + 1) * SEQ), snap.idx.slice(i * SEQ, (i + 1) * SEQ)));
  return (
    <div className="lbx" data-step={step}>
      <Board width={LB.W} height={LB.H} label={`负载均衡第 ${step + 1} 步：${LB_STEPS[step].title}`}>
        <text className="lbx__title" x={LB.X0} y={LB.CHIP_Y - 5}>
          每个 token 选中的 expert
        </text>
        {snap.idx.map((e, t) => {
          const isGate = step === 4 && t === LB_GATE_TOKEN;
          const cls = isGate ? 'lbx__chip lbx__chip--gate' : moved.has(t) ? 'lbx__chip lbx__chip--moved' : 'lbx__chip';
          return (
            <g key={t} className={cls} data-hl={isGate ? 'gate' : undefined} data-t={t}>
              <rect x={lbChipX(t) + 1} y={LB.CHIP_Y} width={lbChipW - 2} height={LB.CHIP_H} rx={2} />
              <text x={lbChipX(t) + lbChipW / 2} y={LB.CHIP_Y + LB.CHIP_H / 2} textAnchor="middle" dominantBaseline="central">
                {`e${e}`}
              </text>
            </g>
          );
        })}
        <g className="lbx__seqs">
          {[0, 1].map((i) => {
            const x0 = lbChipX(i * SEQ) + 1;
            const x1 = lbChipX((i + 1) * SEQ) - 1;
            return (
              <g key={i}>
                <path d={`M${x0} ${LB.SEQ_Y - 8} V${LB.SEQ_Y - 5} H${x1} V${LB.SEQ_Y - 8}`} />
                {scope && <rect className={i === 0 ? 'lbx__swatch lbx__seg--a' : 'lbx__swatch lbx__seg--b'} x={(x0 + x1) / 2 - 52} y={LB.SEQ_Y - 1} width={8} height={8} />}
                <text x={(x0 + x1) / 2 + (scope ? 4 : 0)} y={LB.SEQ_Y + 6} textAnchor="middle">
                  {i === 0 ? '序列 A（token 0–7）' : '序列 B（token 8–15）'}
                </text>
              </g>
            );
          })}
        </g>
        <line className="lbx__axis" x1={LB.X0} y1={LB.BASE} x2={LB.X1} y2={LB.BASE} />
        {scope ? (
          <g className="lbx__scope" data-hl="scope">
            {load.map((_, e) => {
              const a = seqLoads[0][e];
              const b = seqLoads[1][e];
              return (
                <g key={e}>
                  {a > 0 && <rect className="lbx__seg lbx__seg--a" x={lbBarX(e)} y={lbBarY(a)} width={LB.BAR_W} height={a * LB.UNIT} />}
                  {b > 0 && <rect className="lbx__seg lbx__seg--b" x={lbBarX(e)} y={lbBarY(a + b)} width={LB.BAR_W} height={b * LB.UNIT} />}
                </g>
              );
            })}
          </g>
        ) : (
          load.map((n, e) => <rect key={e} className="lbx__bar" x={lbBarX(e)} y={lbBarY(n)} width={LB.BAR_W} height={n * LB.UNIT} />)
        )}
        <g className="lbx__mean">
          <line x1={LB.BAR_X0 - 8} y1={meanY} x2={lbBarX(LB_E - 1) + LB.BAR_W + 8} y2={meanY} />
          <text x={LB.BAR_X0 - 11} y={meanY} textAnchor="end" dominantBaseline="central">
            平均 4
          </text>
        </g>
        {load.map((n, e) => (
          <text key={e} className="lbx__count" x={lbBarX(e) + LB.BAR_W / 2} y={lbBarY(n) - 3} textAnchor="middle">
            {String(n)}
          </text>
        ))}
        {load.map((_, e) => (
          <text key={e} className="lbx__expert" x={lbBarX(e) + LB.BAR_W / 2} y={LB.EXPERT_Y} textAnchor="middle">
            {`e${e}`}
          </text>
        ))}
        {showBias && (
          <g className="lbx__bias" data-hl="bias">
            <rect className="lbx__biasbox" x={LB.BAR_X0 - 8} y={LB.BIAS_Y - 9} width={lbBarX(LB_E - 1) + LB.BAR_W - LB.BAR_X0 + 16} height={12} rx={3} />
            {snap.bias.map((b, e) => (
              <text key={e} className="lbx__b" x={lbBarX(e) + LB.BAR_W / 2} y={LB.BIAS_Y} textAnchor="middle">
                {fb(b)}
              </text>
            ))}
          </g>
        )}
      </Board>
      <div className="lbx__read mono">
        <p className="lbx__row">
          {'负载 '}
          <b data-v="load">{slash(load)}</b>
          {'（平均 4），最多的 expert 是平均的 '}
          <b data-v="max">{f2(Math.max(...load) / (LB_T / LB_E))}</b>
          {' 倍'}
        </p>
        {step >= 1 && (
          <p className="lbx__row" data-hl="aux">
            {'辅助损失 N · Σ f · P = '}
            <b data-v="aux">{f3(auxLoss(LB_PROBS, snap.idx))}</b>
            {step >= 2 ? '（只拿来量均衡，不参与训练）' : '（完全均匀时是 1）'}
          </p>
        )}
        {showBias && (
          <p className="lbx__row" data-hl="bias">
            {'偏置 b = '}
            <b data-v="bias">{slash(snap.bias.map(fb))}</b>
          </p>
        )}
        {step === 4 && (
          <p className="lbx__row" data-hl="gate">
            {`token ${LB_GATE_TOKEN}：s + b 最高的是 `}
            <b data-v="pick">{`e${gate.expert}`}</b>
            {'（'}
            <b data-v="sb">{f3(sb)}</b>
            {'），门权重用原始的 s = '}
            <b data-v="gate">{f3(gate.gate)}</b>
          </p>
        )}
        {scope && (
          <p className="lbx__row" data-hl="scope">
            {'按序列统计：A '}
            <b data-v="seqA">{f3(seqAux[0])}</b>
            {'、B '}
            <b data-v="seqB">{f3(seqAux[1])}</b>
            {'，平均 '}
            <b data-v="micro">{f3(microAux(snap.idx))}</b>
            {'；按整个 batch 统计 '}
            <b data-v="global">{f3(globalAux(snap.idx))}</b>
          </p>
        )}
      </div>
      <p className="lbx__note">{`示意：${LB_T} 个 token 的 router 打分是假设的，负载、偏置和辅助损失按规则精确算出；γ = 0.03 是为了几步就看到效果。`}</p>
    </div>
  );
}

/** 和 biasHistory 一样的轨迹，只是给读屏的整体说明用 */
const STEPS_TO_BALANCE = biasHistory().length - 1;

/** moe-load-balancing 页「图示」的分步动画：塌缩、辅助损失、aux-loss-free 的偏置更新、门权重和统计范围 */
export default function LoadBalanceStepper() {
  return (
    <Stepper label={`MoE 的负载均衡：4 个 expert 的玩具路由从塌缩开始，先看辅助损失，再按负载调偏置，${STEPS_TO_BALANCE} 次更新以后均匀；最后看门权重和按序列、按整个 batch 两种统计`} steps={LB_STEPS}>
      {(step) => <LoadBalanceFigure step={step} />}
    </Stepper>
  );
}
