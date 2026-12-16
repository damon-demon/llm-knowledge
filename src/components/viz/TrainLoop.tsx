import { METHODS, MODEL_ROLES, modelCount, ROLE_LABEL, TL, TL_H, USE_LABEL, type AlignMethod } from '../../lib/alignment';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  method: AlignMethod;
}

/**
 * 一种对齐算法的训练循环要几个模型：四行依次是 policy、reference、reward、value。
 * 要训练的用主色，冻结（只推理）的用灰色，不需要的画成虚线框，换成规则程序的（RLVR 的验证器）用警示色。下面是一轮循环的步骤和模型个数。
 * 联动 key：policy、reference、reward、value。
 */
export default function TrainLoop({ method }: Props) {
  const m = METHODS[method];
  const { total, trained } = modelCount(m);
  return (
    <div className="tl" data-tl={method}>
      <Board width={TL.W} height={TL_H} label={`${m.name}：需要 ${total} 个模型，其中 ${trained} 个要训练`} framed={false}>
        {MODEL_ROLES.map((role, i) => {
          const use = m.models[role];
          const y = TL.TOP + i * (TL.ROW + TL.GAP);
          return (
            <g key={role} className={`tl__row tl__row--${use}`} data-role={role}>
              <Block
                x={2}
                y={y}
                w={TL.BOX}
                h={TL.ROW}
                tone={use === 'train' ? 'accent' : 'muted'}
                dashed={use === 'none'}
                hl={role}
                label={m.labels?.[role] ?? ROLE_LABEL[role]}
                className={`tl__box tl__box--${use}`}
              />
              <text className={`tl__tag tl__tag--${use}`} x={TL.TAG} y={y + TL.ROW / 2} dominantBaseline="central">
                {m.notes?.[role] ?? USE_LABEL[use]}
              </text>
            </g>
          );
        })}
      </Board>
      <ol className="tl__loop">
        {m.loop.map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ol>
      <div className="tl__count mono">
        {total} 个模型 · {trained} 个训练
      </div>
    </div>
  );
}
