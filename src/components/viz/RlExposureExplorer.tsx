import { EP_HALF, EP_LR_INIT, EP_LRS, EP_REFS, EP_STEPS, EP_STEPS_INIT, EP_X_INIT, EP_X_MAX, EP_X_MIN, EPG, epCurve, epFmtX, epgPath, epgX, epgY, epReadouts, epStepsTo } from '../../lib/rl-exposure';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 接触度：正确解法的初始 logit */
  x: number;
  lr: number;
  steps: number;
}

const ROW = 12;
const Y_TICKS = [0, 0.5, 1];

/**
 * 横轴是梯度上升的步数（0 到滑块选的步数），纵轴是成功率 J（正确解法的概率）。灰色的细线是接触度 −6、−4、−2、0 的参照曲线，
 * 主色的线是滑块选的接触度；水平虚线是 50%，主色的线第一次不低于它的地方有一个点和一条竖的细线（在横轴以内时才画）。
 * 联动 key：init（起点和读数 ↔ mid_training_for_rl.py 里 initial_logits 设接触度的一行）、grad（主色的线和它的图例 ↔ expected_pg_step 算梯度的一行）、
 * half（虚线、到 50% 的点和读数 ↔ steps_to_threshold 的比较）、end（终点和读数 ↔ success_curve 的 return）。
 */
export function RlExposurePlot({ x, lr, steps }: Props) {
  const curve = epCurve(x, lr, steps);
  const rd = epReadouts(x, lr, steps);
  const half = epStepsTo(x, lr);
  const shown = half !== null && half <= steps;
  const base = EPG.TOP + EPG.PH;
  const yHalf = epgY(EP_HALF);
  const main = epgPath(curve);
  return (
    <div className="epg" data-x={x} data-lr={lr} data-steps={steps}>
      <Board width={EPG.W} height={EPG.H} label={`接触度 ${epFmtX(x)}、η = ${lr}，初始成功率 ${rd.init}：成功率到 50% 要 ${rd.half} 步${shown ? '' : '，在横轴以外'}，第 ${steps} 步是 ${rd.end}`}>
        <g className="epg__key" data-hl="grad">
          <line className="epg__line" x1={4} y1={ROW - 3} x2={18} y2={ROW - 3} />
          <text className="epg__name" x={22} y={ROW}>
            滑块选的接触度
          </text>
        </g>
        <line className="epg__ref" x1={150} y1={ROW - 3} x2={164} y2={ROW - 3} />
        <text className="epg__name" x={168} y={ROW}>
          接触度 −6、−4、−2、0
        </text>
        <line className="epg__axis" x1={EPG.X0} y1={base} x2={EPG.X1} y2={base} />
        <line className="epg__axis" x1={EPG.X0} y1={EPG.TOP} x2={EPG.X0} y2={base} />
        {Y_TICKS.map((p) => (
          <text key={`y${p}`} className="epg__tick" x={EPG.X0 - 4} y={epgY(p) + 3} textAnchor="end">
            {`${100 * p}%`}
          </text>
        ))}
        {[0, steps / 2, steps].map((t) => (
          <text key={`x${t}`} className="epg__tick" x={epgX(t, steps)} y={base + 11} textAnchor="middle">
            {String(t)}
          </text>
        ))}
        <text className="epg__tick" x={EPG.X1} y={base + 25} textAnchor="end">
          横轴是梯度上升的步数，纵轴是成功率 J
        </text>
        <g className="epg__refs">
          {EP_REFS.map((r) => (
            <path key={r} className="epg__ref" d={epgPath(epCurve(r, lr, steps))} />
          ))}
        </g>
        <g className="epg__half" data-hl="half">
          <line className="epg__dash" x1={EPG.X0} y1={yHalf} x2={EPG.X1} y2={yHalf} />
          <rect className="epg__hitbox" x={EPG.X0} y={yHalf - 4} width={EPG.X1 - EPG.X0} height={8} />
        </g>
        {shown && <line className="epg__guide" x1={epgX(half, steps)} y1={epgY(curve[half])} x2={epgX(half, steps)} y2={base} />}
        <g className="epg__curve" data-hl="grad">
          <path className="epg__line" d={main} />
          <path className="epg__hit" d={main} />
        </g>
        <circle className="epg__dot epg__dot--init" cx={epgX(0, steps)} cy={epgY(curve[0])} r={3} data-hl="init" />
        {shown && <circle className="epg__dot epg__dot--half" cx={epgX(half, steps)} cy={epgY(curve[half])} r={3} data-hl="half" />}
        <circle className="epg__dot epg__dot--end" cx={epgX(steps, steps)} cy={epgY(curve[steps])} r={3} data-hl="end" />
      </Board>
      <div className="epg__read">
        <p className="epg__row" data-hl="init">
          {'初始成功率 J₀ = π(正确解法)：'}
          <b data-v="init">{rd.init}</b>
        </p>
        <p className="epg__row" data-hl="half">
          {'成功率到 50% 要 '}
          <b data-v="half">{rd.half}</b>
          {shown ? ' 步' : ' 步，在横轴以外'}
        </p>
        <p className="epg__row" data-hl="end">
          {`第 ${steps} 步的成功率：`}
          <b data-v="end">{rd.end}</b>
        </p>
      </div>
    </div>
  );
}

export default function RlExposureExplorer() {
  return (
    <Explorable
      label="底座给正确解法的概率决定 RL 学得多快：拖动 mid-training 接触度、学习率 η 和步数，看精确的期望策略梯度把成功率推到 50% 要多少步"
      params={[
        { key: 'x', label: 'mid-training 接触度（正确解法的初始 logit）', min: EP_X_MIN, max: EP_X_MAX, initial: EP_X_INIT, format: epFmtX },
        { key: 'l', label: '学习率 η', min: 0, max: EP_LRS.length - 1, initial: EP_LR_INIT, format: (v) => String(EP_LRS[v]) },
        { key: 's', label: '步数（横轴画到第几步）', min: 0, max: EP_STEPS.length - 1, initial: EP_STEPS_INIT, format: (v) => String(EP_STEPS[v]) },
      ]}
    >
      {({ x, l, s }) => (
        <>
          <RlExposurePlot x={x} lr={EP_LRS[l]} steps={EP_STEPS[s]} />
          <p className="epg__note">
            {'K = 8 种解法、只有一种对，其余 7 个 logit 是 0；每一步按精确的期望策略梯度 z ← z + η·π ⊙ (R − J) 更新，不采样。灰线是接触度 −6、−4、−2、0 的参照，接触度越高的越早升起来，还没升起来的贴着横轴。示意：真实的模型里「接触度」是 mid-training 让底座更常生成这类解法，不是改一个 logit。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
