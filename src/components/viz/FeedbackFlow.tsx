import { FEEDBACK_NAME, FF, FF_H, FLOWS, rowY, SIDE, type FeedbackKind } from '../../lib/feedback-flow';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: FeedbackKind;
}

const PRINCIPLES = ['原', '则', '清', '单'];

/**
 * rlhf-rlaif 页 Compare 面板（静态）：一条偏好反馈流程的五步，由上往下。
 * 「谁来比较」那一行上主色（data-hl="label"）；CAI 的起点先做一轮按原则批评、修改的 SFT（data-hl="sl"），右边的原则清单指向第 1 行和第 3 行。
 */
export default function FeedbackFlow({ kind }: Props) {
  const f = FLOWS[kind];
  const cx = FF.BOX_X + FF.BOX_W / 2;
  const right = FF.BOX_X + FF.BOX_W;
  return (
    <div className="fbf" data-fbf={kind}>
      <Board width={FF.W} height={FF_H} label={`${FEEDBACK_NAME[kind]}：偏好标签由${f.labeler}给出，${f.rows.map((r) => r.text).join('，')}`} framed={false}>
        {f.rows.map((r, i) => (
          <g key={r.role} className={`fbf__row fbf__row--${r.tone}`} data-role={r.role}>
            {i > 0 && <Arrow x1={cx} y1={rowY(i - 1) + FF.ROW_H} x2={cx} y2={rowY(i)} />}
            <Block
              x={FF.BOX_X}
              y={rowY(i)}
              w={FF.BOX_W}
              h={FF.ROW_H}
              tone={r.tone === 'accent' ? 'accent' : 'muted'}
              hl={r.hl}
              label={r.text}
              className={`fbf__box fbf__box--${r.role}`}
            />
          </g>
        ))}
        {f.constitution && (
          <g className="fbf__side">
            <rect x={FF.SIDE_X} y={SIDE.y} width={FF.SIDE_W} height={SIDE.h} rx={3} />
            <text x={FF.SIDE_X + FF.SIDE_W / 2} y={SIDE.y + SIDE.h / 2 - 18} textAnchor="middle">
              {PRINCIPLES.map((c, i) => (
                <tspan key={c} x={FF.SIDE_X + FF.SIDE_W / 2} dy={i === 0 ? 0 : 12}>
                  {c}
                </tspan>
              ))}
            </text>
            <Arrow x1={FF.SIDE_X} y1={rowY(0) + FF.ROW_H / 2} x2={right + 1} y2={rowY(0) + FF.ROW_H / 2} tone="accent" />
            <Arrow x1={FF.SIDE_X} y1={rowY(2) + FF.ROW_H / 2} x2={right + 1} y2={rowY(2) + FF.ROW_H / 2} tone="accent" />
          </g>
        )}
      </Board>
      <p className="fbf__val">
        <span>
          偏好标签：<b data-v="labeler">{f.labeler}</b>
        </span>
        <span>
          人工：<b data-v="human">{f.human}</b>
        </span>
      </p>
    </div>
  );
}
