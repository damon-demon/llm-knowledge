import { countParams, embedShare, fmtYi, pct1 } from '../../lib/param-count';
import { TB, TIE_NAME, barSegments, tieConfig, type TieKind } from '../../lib/tie-block';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: TieKind;
}

const WHERE: Record<TieKind, string> = {
  untied: '输入嵌入 W_E 和输出矩阵 W_U 是两个矩阵，各有 V×d 个参数',
  tied: '输出矩阵就是 W_E 的转置，只有一个 V×d 的矩阵',
};

/**
 * 不共享或共享的方框图（由下往上：token id → W_E → L 层 → W_U → logits），下面是 Llama 3.2 1B 配置的参数构成条。
 * 联动 key：emb（W_E、W_U 两个方块和参数条里的嵌入矩阵）。
 */
export default function TieBlock({ kind }: Props) {
  const c = tieConfig(kind);
  const total = countParams(c).total;
  const segs = barSegments(kind);
  const { CX, BW, WU_Y, WU_H, LAYERS_Y, LAYERS_H, WE_Y, WE_H, TIE_X, H } = TB;
  const left = CX - BW / 2;
  const right = CX + BW / 2;
  const tied = kind === 'tied';
  return (
    <div className="tbk" data-tbk={kind}>
      <Board width={TB.W} height={H} label={`${TIE_NAME[kind]}：${WHERE[kind]}`} framed={false}>
        <text className="tbk__io" x={CX} y={9} textAnchor="middle">logits（V 维）</text>
        <Arrow x1={CX} y1={WU_Y} x2={CX} y2={14} />
        <Block x={left} y={WU_Y} w={BW} h={WU_H} tone="accent" hl="emb" dashed={tied} label={tied ? 'W_Eᵀ（d×V）' : 'W_U（d×V）'} className="tbk__mat tbk__mat--wu" />
        <Arrow x1={CX} y1={LAYERS_Y} x2={CX} y2={WU_Y + WU_H} />
        <Block x={left} y={LAYERS_Y} w={BW} h={LAYERS_H} label="L 层 Transformer" className="tbk__layers" />
        <Arrow x1={CX} y1={WE_Y} x2={CX} y2={LAYERS_Y + LAYERS_H} />
        <Block x={left} y={WE_Y} w={BW} h={WE_H} tone="accent" hl="emb" label="W_E（V×d）" className="tbk__mat tbk__mat--we" />
        <Arrow x1={CX} y1={H - 14} x2={CX} y2={WE_Y + WE_H} />
        <text className="tbk__io" x={CX} y={H - 3} textAnchor="middle">token id（查表取一行）</text>
        {tied && (
          <g className="tbk__tie">
            <path d={`M ${right + 3} ${WE_Y + WE_H / 2} H ${TIE_X} V ${WU_Y + WU_H / 2} H ${right + 3}`} />
            <text className="tbk__tie-label" x={TIE_X + 5} y={(WU_Y + WE_Y + WE_H) / 2} dominantBaseline="central">
              <tspan x={TIE_X + 5} dy="-0.6em">同一个</tspan>
              <tspan x={TIE_X + 5} dy="1.2em">矩阵</tspan>
            </text>
          </g>
        )}
      </Board>
      <Board width={TB.BAR_W} height={TB.BAR_H} label={`Llama 3.2 1B 的配置${tied ? '' : '改成不共享'}：${segs.map((s) => `${s.label} ${pct1(s.params / total)}`).join('，')}`} framed={false}>
        {segs.map((s) => (
          <g key={s.key}>
            <text className="tbk__seg-name" x={s.x + s.w / 2} y={TB.BAR_Y - 5} textAnchor="middle">{s.label}</text>
            <rect className={`tbk__seg tbk__seg--${s.key}`} x={s.x} y={TB.BAR_Y} width={s.w} height={TB.BAR_T} data-hl={s.key === 'layers' ? undefined : 'emb'} />
            <text className="tbk__seg-pct" x={s.x + s.w / 2} y={TB.BAR_Y + TB.BAR_T + 11} textAnchor="middle">{pct1(s.params / total)}</text>
          </g>
        ))}
      </Board>
      <p className="tbk__val">
        总参数 <b data-v="total">{fmtYi(total)}</b> · {tied ? 'W_E 占' : 'W_E、W_U 共占'} <b data-v="share">{pct1(embedShare(c))}</b>
      </p>
    </div>
  );
}
