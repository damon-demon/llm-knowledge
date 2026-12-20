import { AN_BRANCH_AT, AN_BRANCH_LEN, AN_BRANCH_N, AN_DECAY, AN_FLOOR, AN_NAMES, ANP, anPanel, anPct, anpCandY, anpX, anpY, type AnnealKind } from '../../lib/anneal-recipes';
import { Board } from './primitives/Board';

interface Props {
  kind: AnnealKind;
}

const tick = (x: number) => (x === 0 ? '0' : anPct(x));

/**
 * mid-training-annealing 页 Compare 面板（静态）：横轴是训练进度，主色的线是学习率（按峰值归一化），下面一条是主线的数据，
 * 灰色是预训练主体的配比、绿色是退火的配比；branch 里虚线是从 50% 的 checkpoint 分出去的短退火，它下面三条警示色的是三份候选数据。
 * 联动 key：cosine（余弦的学习率 ↔ mid_training_annealing.py 里 cosine_lr 的余弦一行）、
 * decay（衰减段和短退火的学习率 ↔ wsd_lr 的衰减一行）、mix（退火配比和候选数据的条 ↔ phase_mixture 的 return）、
 * switch（「换数据」一行读数 ↔ 维度表「换数据的时机」一列）、eval（「评估一份数据要多训」一行读数 ↔ 维度表「评估一份数据」一列）。
 */
export default function AnnealTimelinePanel({ kind }: Props) {
  const p = anPanel(kind);
  const desc: Record<AnnealKind, string> = {
    cosine: `学习率预热以后余弦降到峰值的 ${anPct(AN_FLOOR)}，数据全程一种配比`,
    wsd: `学习率预热、恒定，最后 ${anPct(AN_DECAY)} 线性降到 0，${anPct(1 - AN_DECAY)} 处换成退火的配比`,
    branch: `同一条 WSD 主线，${anPct(AN_BRANCH_AT)} 的 checkpoint 上分出 ${AN_BRANCH_N} 次 ${anPct(AN_BRANCH_LEN)} 长的短退火，各混一份候选数据`,
  };
  const label = `${AN_NAMES[kind]}：${desc[kind]}；换数据：${p.switchText}；评估一份数据要多训 ${p.evalText}`;
  const litKey = kind === 'cosine' ? 'cosine' : 'decay';
  const bandBottom = ANP.BAND_Y + ANP.BAND_H;
  return (
    <div className="anp" data-anp={kind}>
      <Board width={ANP.W} height={ANP.H} label={label} framed={false}>
        <line className="anp__axis" x1={ANP.X0} y1={ANP.BASE} x2={ANP.X1} y2={ANP.BASE} />
        <text className="anp__tick" x={ANP.X0 - 4} y={ANP.TOP + 3} textAnchor="end">
          1
        </text>
        <text className="anp__tick" x={ANP.X0 - 4} y={ANP.BASE + 3} textAnchor="end">
          0
        </text>
        {p.ticks.slice(1, -1).map((x) => (
          <line key={x} className="anp__guide" x1={anpX(x)} y1={ANP.TOP} x2={anpX(x)} y2={bandBottom} />
        ))}
        <g className="anp__band">
          {p.band.map((s) => (
            <rect
              key={s.mix}
              className={`anp__${s.mix}`}
              x={anpX(s.from)}
              y={ANP.BAND_Y}
              width={Math.round((anpX(s.to) - anpX(s.from)) * 100) / 100}
              height={ANP.BAND_H}
              {...(s.mix === 'main' ? {} : { 'data-hl': 'mix' })}
            />
          ))}
        </g>
        {p.cands.length > 0 && (
          <g className="anp__cands" data-hl="mix">
            {p.cands.map((s, j) => (
              <rect key={j} className="anp__cand" x={anpX(s.from)} y={anpCandY(j)} width={Math.round((anpX(s.to) - anpX(s.from)) * 100) / 100} height={ANP.CAND_H} />
            ))}
          </g>
        )}
        {p.cands.length > 0 && (
          <text className="anp__note" x={anpX(AN_BRANCH_AT + AN_BRANCH_LEN) + 4} y={anpCandY(AN_BRANCH_N - 1) + ANP.CAND_H}>
            {`${AN_BRANCH_N} 份候选数据，各退火一次`}
          </text>
        )}
        {p.plain && <path className="anp__lr anp__plain" d={p.plain} />}
        <g className="anp__seg" data-hl={litKey}>
          <path className="anp__hit" d={p.lit} />
          <path className="anp__lr" d={p.lit} />
          {p.ramp && <path className="anp__hit" d={p.ramp} />}
          {p.ramp && <path className="anp__lr anp__ramp" d={p.ramp} />}
        </g>
        {p.ramp && (
          <text className="anp__note" x={anpX(AN_BRANCH_AT + AN_BRANCH_LEN / 2) + 5} y={anpY(0.5)}>
            {`× ${AN_BRANCH_N}`}
          </text>
        )}
        {p.ticks.map((x) => (
          <text key={x} className="anp__tick" x={anpX(x)} y={ANP.TICK_Y} textAnchor={x === 0 ? 'start' : x === 1 ? 'end' : 'middle'}>
            {tick(x)}
          </text>
        ))}
      </Board>
      <div className="anp__read">
        <p className="anp__row" data-hl="switch">
          {'换数据：'}
          <b data-v="switch">{p.switchText}</b>
        </p>
        <p className="anp__row" data-hl="eval">
          {'评估一份数据要多训：'}
          <b data-v="eval">{p.evalText}</b>
          {kind === 'cosine' ? '（从头训一遍）' : kind === 'wsd' ? '（重做一次衰减）' : '（一次短退火）'}
        </p>
      </div>
    </div>
  );
}
