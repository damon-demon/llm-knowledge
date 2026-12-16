import { AG, AG_H, agBase, agH, AGG_LMAX, AGG_MODES, AGG_NAME, agSum, agTok, agW, aggWeights } from '../../lib/loss-aggregation';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 正确回答和错误回答的长度（token 数） */
  pos: number;
  neg: number;
}

/**
 * 三行是 GRPO、DAPO、Dr. GRPO 三种聚合方式；每行左边的矩形是正确回答，右边是错误回答：
 * 宽是回答长度，高是每个 token 在 loss 里的权重，面积就是这条回答的总权重。下面的读数是同样的数。
 * 联动 key：seq、token、const（一行矩形、读数的一行 ↔ loss_aggregation.py 里对应的一行）。
 */
export function AggBars({ pos, neg }: Props) {
  const lens = [pos, neg];
  const ws = AGG_MODES.map((m) => aggWeights(m, lens));
  return (
    <div className="agx" data-lens={`${pos},${neg}`}>
      <Board width={AG.W} height={AG_H} label={`正确回答 ${pos} 个 token、错误回答 ${neg} 个 token 时，三种聚合方式下每个 token 的权重和每条回答的总权重`}>
        <text className="agx__head" x={AG.X_POS} y={12}>
          正确 A = +1
        </text>
        <text className="agx__head" x={AG.X_NEG} y={12}>
          错误 A = −1
        </text>
        {AGG_MODES.map((m, i) => {
          const base = agBase(i);
          const [hp, hn] = ws[i].token.map(agH);
          return (
            <g key={m} className="agx__mode" data-agx={m} data-hl={m}>
              <text className="agx__name" x={AG.NAME_X} y={base - 3}>
                {AGG_NAME[m]}
              </text>
              <line className="agx__base" x1={AG.X_POS} y1={base} x2={AG.X_NEG + AG.MAX_W} y2={base} />
              <rect className="agx__bar agx__bar--pos" x={AG.X_POS} y={base - hp} width={agW(pos)} height={hp} />
              <rect className="agx__bar agx__bar--neg" x={AG.X_NEG} y={base - hn} width={agW(neg)} height={hn} />
            </g>
          );
        })}
      </Board>
      <div className="agx__read mono">
        <p className="agx__th">
          <span />
          <span>每个 token ×10⁻³</span>
          <span>总权重</span>
        </p>
        {AGG_MODES.map((m, i) => (
          <p key={m} className="agx__row" data-agx={m} data-hl={m}>
            <span>{AGG_NAME[m]}</span>
            <span>
              <b data-v={`${m}-tok-pos`}>{agTok(ws[i].token[0])}</b>
              {' / '}
              <b data-v={`${m}-tok-neg`}>{agTok(ws[i].token[1])}</b>
            </span>
            <span>
              <b data-v={`${m}-sum-pos`}>{agSum(ws[i].total[0])}</b>
              {' / '}
              <b data-v={`${m}-sum-neg`}>{agSum(ws[i].total[1])}</b>
            </span>
          </p>
        ))}
      </div>
    </div>
  );
}

/** 拖动两条回答的长度，看三种聚合方式怎么分配权重（loss-aggregation 页「图示」） */
export default function AggWeightsExplorer() {
  return (
    <Explorable
      label="三种 loss 聚合方式：拖动正确回答和错误回答的长度，看每个 token 的权重和每条回答的总权重"
      params={[
        { key: 'pos', label: '正确回答的长度', min: 200, max: 2000, step: 200, initial: 400 },
        { key: 'neg', label: '错误回答的长度', min: 200, max: 2000, step: 200, initial: 1600 },
      ]}
    >
      {({ pos, neg }) => (
        <>
          <AggBars pos={pos} neg={neg} />
          <p className="agx__note">
            一道题采样 2 个回答，一个答对、一个答错，优势取 +1 和 −1。矩形的宽是回答长度，高是每个 token 在 loss 里的权重（不含优势），面积就是这条回答的总权重；读数里斜线前是正确回答，后是错误回答。Dr. GRPO 的常数取 G·L_max，L_max = {AGG_LMAX}。
          </p>
        </>
      )}
    </Explorable>
  );
}
