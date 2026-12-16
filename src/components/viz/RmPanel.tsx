import { RM_NAME, RM_SPECS, RMP, RMP_H, RMP_ROWS, midLineY, RUBRIC, type RmKind } from '../../lib/rm-panel';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: RmKind;
}

/**
 * reward-models 页 Compare 面板（静态）：同一个回答交给一种 reward model，由上往下是输入、中间过程、出分方式、读数，最下面的虚线框是它怎么训练。
 * 出分方式一行上主色（data-hl="out"）；bt 的「取最后一个 token」（last）、训练 loss（bt），rubric 的细则（rubric）和手撕代码里对应的行联动。
 */
export default function RmPanel({ kind }: Props) {
  const s = RM_SPECS[kind];
  const cx = RMP.BOX_X + RMP.BOX_W / 2;
  const [input, mid, out, value, train] = RMP_ROWS;
  const box = { x: RMP.BOX_X, w: RMP.BOX_W };
  return (
    <div className="rmp" data-rmp={kind}>
      <Board width={RMP.W} height={RMP_H} label={`${RM_NAME[kind]} reward model：${s.input}，${s.middle.join('，')}，${s.out}，得到 ${s.value}；训练：${s.train}`} framed={false}>
        <Block {...box} y={input.y} h={input.h} label={s.input} className="rmp__box rmp__box--input" />
        <Arrow x1={cx} y1={input.y + input.h} x2={cx} y2={mid.y} />
        {/* 中间一格的几行文字和方框放在同一个 data-hl 组里：悬停在文字上也能联动 */}
        <g className="rmp__middle" data-hl={s.middleHl}>
          <Block {...box} y={mid.y} h={mid.h} className="rmp__box rmp__box--middle" />
          {s.middle.map((line, i) => (
            <text
              key={line}
              className={kind === 'rubric' && !RUBRIC[i].pass ? 'rmp__line rmp__line--fail' : 'rmp__line'}
              x={cx}
              y={midLineY(i, s.middle.length)}
              textAnchor="middle"
              dominantBaseline="central"
            >
              {line}
            </text>
          ))}
        </g>
        <Arrow x1={cx} y1={mid.y + mid.h} x2={cx} y2={out.y} />
        <Block {...box} y={out.y} h={out.h} tone="accent" hl="out" label={s.out} className="rmp__box rmp__box--out" />
        <Arrow x1={cx} y1={out.y + out.h} x2={cx} y2={value.y} />
        <text className="rmp__value" x={cx} y={value.y + value.h / 2} textAnchor="middle" dominantBaseline="central">
          {s.value}
        </text>
        <Block {...box} y={train.y} h={train.h} hl={s.trainHl} dashed label={s.train} className="rmp__box rmp__box--train" />
      </Board>
    </div>
  );
}
