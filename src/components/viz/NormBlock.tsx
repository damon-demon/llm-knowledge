import { curvePath, DEPTH, DEPTH_RULES, depthCurve, KIND_NAME, NB, NC, normBoxes, RULE_OF, type NormKind } from '../../lib/norm-placement';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: NormKind;
}

const WHERE: Record<NormKind, string> = {
  post: '加完残差之后归一化，norm 在主路径上',
  pre: '只归一化子层的输入，主路径直通',
  sandwich: '子层的输入和输出各一个 norm，主路径直通',
  peri: '子层的输入和输出各一个 norm，主路径直通',
};

/**
 * 一种 norm 位置：上面是一个子层的方框图（左边竖线是主路径，也就是恒等路径；右边是子层分支 F，在 ⊕ 处加回主路径），
 * 下面是 ‖h‖/√d 随子层数 l 变化的示意小图：本结构的曲线用主色，另外两种规则用灰色作对照。
 * 联动 key：ln（所有 LN 方框）、skip（主路径）、depth（本结构的曲线）。
 */
export default function NormBlock({ kind }: Props) {
  const boxes = normBoxes(kind);
  const branch = boxes.filter((b) => !b.main);
  const top = boxes.find((b) => b.main);
  const own = RULE_OF[kind];
  const ownCurve = depthCurve(own);
  const end = ownCurve[DEPTH.L].toFixed(2);
  const half = NB.BOX_H / 2;
  const { MAIN_X: mx, BR_X: bx, ADD_Y: ay, ADD_R: r } = NB;
  // 分支：从主路径分出 → 依次穿过方框 → 回到 ⊕
  const stops = [NB.SPLIT_Y, ...branch.flatMap((b) => [b.y + half, b.y - half]), ay];
  const segs: [number, number][] = [];
  for (let i = 0; i < stops.length; i += 2) segs.push([stops[i], stops[i + 1]]);
  return (
    <div className="nb" data-nb={kind}>
      <Board width={NB.W} height={NB.H} label={`${KIND_NAME[kind]}：${WHERE[kind]}`} framed={false}>
        <text className="nb__io" x={mx} y={NB.H - 2} textAnchor="middle">输入</text>
        <text className="nb__io" x={mx} y={8} textAnchor="middle">输出</text>
        <Arrow x1={mx} y1={NB.H - 12} x2={mx} y2={ay + r} hl="skip" />
        <Arrow x1={mx} y1={ay - r} x2={mx} y2={top ? top.y + half : NB.OUT_Y} hl="skip" />
        {top && <Arrow x1={mx} y1={top.y - half} x2={mx} y2={NB.OUT_Y} hl="skip" />}
        <Arrow x1={mx} y1={NB.SPLIT_Y} x2={bx} y2={NB.SPLIT_Y} head={false} />
        {segs.map(([from, to], i) => (
          <Arrow key={i} x1={bx} y1={from} x2={bx} y2={to} head={i < segs.length - 1} />
        ))}
        <Arrow x1={bx} y1={ay} x2={mx + r} y2={ay} />
        <g className="nb__add">
          <circle cx={mx} cy={ay} r={r} />
          <line x1={mx - r + 2} y1={ay} x2={mx + r - 2} y2={ay} />
          <line x1={mx} y1={ay - r + 2} x2={mx} y2={ay + r - 2} />
        </g>
        {boxes.map((b, i) => (
          <Block
            key={i}
            x={(b.main ? mx : bx) - NB.BOX_W / 2}
            y={b.y - half}
            w={NB.BOX_W}
            h={NB.BOX_H}
            tone={b.label === 'LN' ? 'accent' : 'muted'}
            hl={b.label === 'LN' ? 'ln' : undefined}
            label={b.label}
            className={b.label === 'LN' ? 'nb__ln' : 'nb__f'}
          />
        ))}
      </Board>
      <Board width={NC.W} height={NC.H} label={`${KIND_NAME[kind]}：第 ${DEPTH.L} 个子层之后 ‖h‖/√d 约为 ${end}（示意）`} framed={false}>
        <line className="nb__axis" x1={NC.X0} y1={NC.Y0} x2={NC.X1} y2={NC.Y0} />
        <line className="nb__axis" x1={NC.X0} y1={NC.Y0} x2={NC.X0} y2={NC.Y1} />
        <text className="nb__tick" x={NC.X0 - 3} y={NC.Y1 + 3} textAnchor="end">{NC.Y_MAX}</text>
        <text className="nb__tick" x={NC.X0 - 3} y={NC.Y0 - ((NC.Y0 - NC.Y1) * 1) / NC.Y_MAX + 3} textAnchor="end">1</text>
        <text className="nb__tick" x={NC.X0} y={NC.Y0 + 10} textAnchor="middle">0</text>
        <text className="nb__tick" x={NC.X1} y={NC.Y0 + 10} textAnchor="middle">{DEPTH.L}</text>
        <text className="nb__tick" x={(NC.X0 + NC.X1) / 2} y={NC.Y0 + 10} textAnchor="middle">子层 l</text>
        <text className="nb__tick" x={NC.X0 + 4} y={NC.Y1 + 3}>‖h‖/√d</text>
        {DEPTH_RULES.filter((rule) => rule !== own).map((rule) => (
          <path key={rule} className={`nb__curve nb__curve--${rule}`} d={curvePath(depthCurve(rule))} />
        ))}
        <path className={`nb__curve nb__curve--${own} nb__curve--own`} d={curvePath(ownCurve)} data-hl="depth" />
      </Board>
      <div className="nb__val mono">
        第 {DEPTH.L} 个子层后 <b data-v="end">{end}</b>
      </div>
    </div>
  );
}
