import { OO_MU, OO_BUFFER, OO_T, OOX, ooName, ooStats, ooUses, ooX, ooY, type OoKind } from '../../lib/on-off-policy';
import { Board } from './primitives/Board';

interface Props {
  kind: OoKind;
}

const WHAT: Record<OoKind, string> = {
  on: '8 次更新各用当前策略刚采的一批数据',
  ppo: 'θ₀ 采的一批数据用于第 1 到 4 次更新，θ₄ 采的用于第 5 到 8 次',
  replay: `每次更新前采一批放进缓冲区，缓冲区只留最近 ${OO_BUFFER} 批，每次更新从里面的全部数据抽样`,
  offline: '8 次更新都只用行为策略 μ 事先采好的数据集，不再采样',
};

const SAMPLED_NOTE: Record<OoKind, string> = {
  on: '每次更新前采一批',
  ppo: 'θ₀、θ₄ 各一批',
  replay: `缓冲区只留最近 ${OO_BUFFER} 批`,
  offline: '数据集是事先采好的',
};

/**
 * on-off-policy 页 Compare 面板（静态）：横轴是第 1 到 8 次更新，纵轴是采数据的策略（最上面一行是行为策略 μ，下面是 θ₀ 到 θ₇）。
 * 第 t 列、θ_v 行有一个点，表示第 t 次更新用了 θ_v 采的数据；虚线是当前策略 θ_{t−1}，点在虚线上方几行，数据就落后几步。
 * 灰点是当前策略刚采的数据（四个面板里相同的部分），主色点是旧策略或 μ 采的数据；主色点外面一圈透明的描边是命中区。
 * 联动 key：lag（主色点、「数据最多落后」那一行读数 ↔ 维度表「数据从哪来」一列）。
 */
export default function OnOffPanel({ kind }: Props) {
  const uses = ooUses(kind);
  const st = ooStats(kind);
  const rows = [OO_MU, ...Array.from({ length: OO_T }, (_, v) => v)];
  const x1 = ooX(1) - 10;
  const x2 = ooX(OO_T) + 10;
  const sampled = `新采 ${st.sampled} 批（${SAMPLED_NOTE[kind]}）`;
  const reuse = `一批数据最多用 ${st.maxReuse} 次`;
  const lag = st.maxLag === null ? null : `数据最多落后 ${st.maxLag} 步`;
  const label = kind === 'offline' ? `${WHAT[kind]}：${reuse}` : `${WHAT[kind]}：${sampled.replace(/（.*）/, '')}，${reuse}，${lag}`;
  const dot = (t: number, v: number) => <circle key={`${t}-${v}`} cx={ooX(t)} cy={ooY(v)} r={OOX.R} />;
  return (
    <div className="oop" data-oop={kind}>
      <Board width={OOX.W} height={OOX.H} label={label} framed={false}>
        <text className="oop__title" x={4} y={10}>
          采数据的策略
        </text>
        {rows.map((v) => (
          <g key={v}>
            <line className="oop__grid" x1={x1} y1={ooY(v)} x2={x2} y2={ooY(v)} />
            <text className="oop__name" x={OOX.LABEL_X} y={ooY(v) + 3} textAnchor="end">
              {ooName(v)}
            </text>
          </g>
        ))}
        <line className="oop__now" x1={ooX(1)} y1={ooY(0)} x2={ooX(OO_T)} y2={ooY(OO_T - 1)} />
        <g className="oop__fresh">{uses.filter((u) => u.lag === 0).map((u) => dot(u.t, u.v))}</g>
        <g className="oop__off" data-hl="lag">
          {uses.filter((u) => u.lag !== 0).map((u) => dot(u.t, u.v))}
        </g>
        <line className="oop__axis" x1={x1} y1={OOX.AXIS_Y} x2={x2} y2={OOX.AXIS_Y} />
        <text className="oop__title" x={OOX.LABEL_X} y={OOX.AXIS_Y + 10} textAnchor="end">
          更新
        </text>
        {Array.from({ length: OO_T }, (_, i) => (
          <text key={i} className="oop__tick" x={ooX(i + 1)} y={OOX.AXIS_Y + 10} textAnchor="middle">
            {String(i + 1)}
          </text>
        ))}
      </Board>
      <div className="oop__read">
        <p className="oop__row">
          {'新采 '}
          <b data-v="sampled">{String(st.sampled)}</b>
          {` 批（${SAMPLED_NOTE[kind]}）`}
        </p>
        <p className="oop__row">
          {'一批数据最多用 '}
          <b data-v="reuse">{String(st.maxReuse)}</b>
          {' 次'}
        </p>
        <p className="oop__row" data-hl="lag">
          {st.maxLag === null ? '数据来自行为策略 ' : '数据最多落后 '}
          <b data-v="lag">{st.maxLag === null ? 'μ' : String(st.maxLag)}</b>
          {st.maxLag === null ? '，不是哪一版 θ' : ' 步'}
        </p>
      </div>
    </div>
  );
}
