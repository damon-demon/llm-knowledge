import { PATH_G, PATH_N, PH, pathGradShare, pathShare, pct, peakOf, phX, phY, RS, shareIn, sharePath, SUBLAYERS } from '../../lib/residual-stream';
import { Arrow } from './primitives/Arrow';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

/**
 * residual-stream 页「图示」（静态）：
 * 上面是残差流的读写方框图：每个子层从残差流里读（先过 norm 再进子层），把输出加回去（⊕）；虚线是 logit lens，从中间层直接读出预测。
 * 下面是把 ∂x_L/∂x_0 = ∏(I + J_l) 展开后、经过 k 个子层的路径的比例（灰色柱），以及每经过一个子层梯度乘上 g 之后的比例（主色折线，示意）。
 */
export default function ResidualStream() {
  const { BX, LN_X, LN_W, LN_H, F_X, F_W, F_H, ADD_R: r, EMB_Y, TOP_Y, GAP_Y, LENS_X, LENS_W } = RS;
  const count = pathShare(PATH_N);
  const grad = pathGradShare(PATH_N, PATH_G);
  const step = (PH.X1 - PH.X0) / PATH_N;
  return (
    <figure className="rsf" aria-label="残差流：各子层从同一条残差流里读、把输出加回去；展开后的路径长度分布">
      <Board width={RS.W} height={RS.H} label="残差流的读写：每个子层先过 norm 读残差流，输出加回残差流；logit lens 从中间层直接读出预测">
        <text className="rsf__io" x={BX} y={9} textAnchor="middle">logits</text>
        <Arrow x1={BX} y1={20} x2={BX} y2={13} />
        <Block x={BX - 22} y={20} w={44} h={14} label="W_U" className="rsf__out" />
        <Arrow x1={BX} y1={44} x2={BX} y2={34} />
        <Block x={BX - 22} y={44} w={44} h={14} label="norm" className="rsf__out" />
        {/* 残差流：从嵌入一直到最后的 norm */}
        <g className="rsf__bus">
          <Arrow x1={BX} y1={EMB_Y} x2={BX} y2={TOP_Y} tone="accent" />
        </g>
        <Block x={BX - 42} y={EMB_Y} w={84} h={16} label="token 嵌入 x₀" className="rsf__emb" />
        {SUBLAYERS.map((s, i) => (
          <g key={s.name} className="rsf__sub">
            <g className="rsf__read">
              <Arrow x1={BX} y1={s.readY} x2={LN_X - LN_W / 2} y2={s.readY} />
              <Block x={LN_X - LN_W / 2} y={s.readY - LN_H / 2} w={LN_W} h={LN_H} label="norm" className="rsf__ln" />
              <Arrow x1={LN_X + LN_W / 2} y1={s.readY} x2={F_X - F_W / 2} y2={s.readY} />
            </g>
            <Block x={F_X - F_W / 2} y={s.readY - F_H / 2} w={F_W} h={F_H} label={s.name} className="rsf__f" />
            <g className="rsf__write">
              <Arrow x1={F_X} y1={s.readY - F_H / 2} x2={F_X} y2={s.writeY} head={false} />
              <Arrow x1={F_X} y1={s.writeY} x2={BX + r} y2={s.writeY} />
              <g className="rsf__add">
                <circle cx={BX} cy={s.writeY} r={r} />
                <line x1={BX - r + 2} y1={s.writeY} x2={BX + r - 2} y2={s.writeY} />
                <line x1={BX} y1={s.writeY - r + 2} x2={BX} y2={s.writeY + r - 2} />
              </g>
            </g>
            {i === 0 && (
              <>
                <text className="rsf__rw" x={BX + 10} y={s.readY - 4}>读</text>
                <text className="rsf__rw" x={BX + 10} y={s.writeY - 4}>写</text>
              </>
            )}
          </g>
        ))}
        <text className="rsf__gap" x={F_X} y={GAP_Y + 4} textAnchor="middle">⋮</text>
        {/* logit lens：中间层的残差流直接过最后的 norm 和 W_U */}
        <g className="rsf__lens">
          <Arrow x1={BX} y1={GAP_Y} x2={LENS_X + LENS_W / 2} y2={GAP_Y} dashed />
          <Block x={LENS_X - LENS_W / 2} y={GAP_Y - 8} w={LENS_W} h={16} label="norm·W_U" dashed />
          <text className="rsf__io" x={LENS_X} y={GAP_Y - 13} textAnchor="middle">logit lens</text>
        </g>
      </Board>
      <Board width={PH.W} height={PH.H} label={`${PATH_N} 个子层展开后，经过 k 个子层的路径的比例，以及按每层乘上 ${PATH_G} 加权后的比例（示意）`}>
        <line className="rsf__axis" x1={PH.X0} y1={PH.Y0} x2={PH.X1} y2={PH.Y0} />
        {count.map((v, k) => (
          <rect key={k} className="rsf__bar" data-k={k} x={phX(k) - step * 0.35} y={phY(v)} width={step * 0.7} height={PH.Y0 - phY(v)} />
        ))}
        <path className="rsf__grad" d={sharePath(grad)} />
        <text className="rsf__tick" x={phX(0)} y={PH.Y0 + 10} textAnchor="middle">0</text>
        <text className="rsf__tick" x={phX(PATH_N / 2)} y={PH.Y0 + 10} textAnchor="middle">{PATH_N / 2}</text>
        <text className="rsf__tick" x={phX(PATH_N)} y={PH.Y0 + 10} textAnchor="middle">{PATH_N}</text>
        <text className="rsf__tick" x={phX(PATH_N * 0.75)} y={PH.Y0 + 10} textAnchor="middle">经过的子层数 k</text>
        <text className="rsf__tick" x={phX(peakOf(count)) + 8} y={phY(count[peakOf(count)]) + 4}>路径条数</text>
        <text className="rsf__own" x={phX(peakOf(grad)) - 8} y={phY(grad[peakOf(grad)]) + 10} textAnchor="end">梯度（g = {PATH_G}）</text>
      </Board>
      <p className="rsf__val mono">
        2<sup>{PATH_N}</sup> 条路径 · 最常见的长度 <b data-v="peak">{peakOf(count)}</b>（28–36 占 <b data-v="mid">{pct(shareIn(count, 28, 36))}</b>）· 按梯度加权后 <b data-v="grad">{peakOf(grad)}</b>（14–28 占 <b data-v="short">{pct(shareIn(grad, 14, 28))}</b>）
      </p>
      <p className="rsf__note">
        上图：每个子层（attention 或 FFN）先过 norm 读残差流，再把输出加回去，残差流本身不做任何计算。下图：32 层（64 个子层）的模型，把梯度的连乘 ∏(I + J_l) 展开，每一项对应一条路径（每个子层要么经过、要么走恒等路径）。灰色柱是路径条数的比例；主色线假设每经过一个子层梯度乘上 g = {PATH_G}（示意），画的是路径条数乘上 gᵏ（k 是经过的子层数）再归一化后的比例。
      </p>
    </figure>
  );
}
