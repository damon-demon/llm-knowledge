import { fmt3, LB, LB_N, LB_OUT, LB_OUT_VAL, LB_SPEC, lbErrH, lbRun, lbX, lbY, type LbKind } from '../../lib/low-bit';
import { Board } from './primitives/Board';

interface Props {
  kind: LbKind;
}

/**
 * activation-fp8-fp4 页 Compare 面板（静态）：同一个 token 的 32 个激活值（第 10 个是离群值 23，柱在中间断开）。
 * 上半是原来的值（灰柱）和量化后的值（主色短横，被量化成 0 的用警示色），中间是共用一个 scale 的块，下半是每个值的误差。
 * 联动 key：int8 / e4m3 / e2m1（量化后的短横、离群值的标注和读数 ↔ activation_fp8_fp4.py 里对元素舍入的一行）；
 * scale（块的括号和 scale ↔ 维度表「scale 的粒度和格式」一列）；err（误差柱和读数）；bits（读数 ↔「平均比特数」一列）。
 */
export default function LowBitPanel({ kind }: Props) {
  const s = LB_SPEC[kind];
  const r = lbRun(kind);
  const scales = r.scales.map(fmt3);
  const half = LB.BAR_W / 2;
  const right = LB.X0 + LB_N * LB.CELL;
  const xOut = lbX(LB_OUT);
  const errTop = LB.ERR_BASE - LB.ERR_CLIP * LB.ERR_UNIT;
  const label = `${s.name}：${s.share} scale ${scales.join(' 和 ')}；离群值 ${LB_OUT_VAL} 量化成 ${fmt3(r.outHat)}，其余 ${LB_N - 1} 个值的平均误差 ${fmt3(r.restErr)}，${r.zeros} 个变成 0`;
  return (
    <div className="lbp" data-lbp={kind}>
      <Board width={LB.W} height={LB.H} label={label} framed={false}>
        {[2, -2].map((g) => (
          <line key={g} className="lbp__grid" x1={LB.X0} y1={lbY(g)} x2={right} y2={lbY(g)} />
        ))}
        <line className="lbp__zero" x1={LB.X0} y1={LB.ZERO_Y} x2={right} y2={LB.ZERO_Y} />
        <line className="lbp__zero" x1={LB.X0} y1={LB.ERR_BASE} x2={right} y2={LB.ERR_BASE} />
        {[
          ['2', lbY(2)],
          ['0', LB.ZERO_Y],
          ['−2', lbY(-2)],
          ['1', LB.ERR_BASE - LB.ERR_UNIT],
          ['0', LB.ERR_BASE],
        ].map(([t, y], i) => (
          <text key={i} className="lbp__ax" x={LB.X0 - 4} y={Number(y) + 2.5} textAnchor="end">
            {t}
          </text>
        ))}
        <text className="lbp__ax" x={LB.X0 - 4} y={LB.ERR_BASE - LB.ERR_UNIT / 2 + 2.5} textAnchor="end">
          误差
        </text>
        {r.x.map((x, j) =>
          j === LB_OUT ? null : (
            <rect
              key={j}
              className="lbp__bar"
              x={lbX(j) - half}
              y={Math.min(lbY(x), LB.ZERO_Y)}
              width={LB.BAR_W}
              height={Math.abs(lbY(x) - LB.ZERO_Y)}
            />
          ),
        )}
        <rect className="lbp__bar lbp__bar--out" x={xOut - half} y={LB.BREAK[1]} width={LB.BAR_W} height={LB.ZERO_Y - LB.BREAK[1]} />
        <rect className="lbp__bar lbp__bar--out" x={xOut - half} y={lbY(LB_OUT_VAL)} width={LB.BAR_W} height={LB.BREAK[0] - lbY(LB_OUT_VAL)} />
        <text className="lbp__out" x={xOut + half + 3} y={lbY(LB_OUT_VAL) + 7} data-hl={s.elem}>
          {`${LB_OUT_VAL} → ${fmt3(r.outHat)}`}
        </text>
        <g className="lbp__q" data-hl={s.elem}>
          {r.xh.map((q, j) =>
            j === LB_OUT ? null : (
              <g key={j}>
                <line className="lbp__hit" x1={lbX(j) - 3.5} y1={lbY(q)} x2={lbX(j) + 3.5} y2={lbY(q)} />
                <line
                  className={q === 0 && r.x[j] !== 0 ? 'lbp__tick lbp__tick--zero' : 'lbp__tick'}
                  x1={lbX(j) - 3.5}
                  y1={lbY(q)}
                  x2={lbX(j) + 3.5}
                  y2={lbY(q)}
                />
              </g>
            ),
          )}
        </g>
        <g className="lbp__scale" data-hl="scale">
          {r.scales.map((sc, b) => {
            const x0 = LB.X0 + b * r.block * LB.CELL + 1;
            const x1 = LB.X0 + (b + 1) * r.block * LB.CELL - 1;
            return (
              <g key={b}>
                <line className="lbp__hit" x1={x0} y1={LB.BR_Y} x2={x1} y2={LB.BR_Y} />
                <path className="lbp__br" d={`M ${x0} ${LB.BR_Y - 3} V ${LB.BR_Y} H ${x1} V ${LB.BR_Y - 3}`} />
                <text x={(x0 + x1) / 2} y={LB.SCALE_Y} textAnchor="middle">
                  {`${s.share} scale ${fmt3(sc)}`}
                </text>
              </g>
            );
          })}
        </g>
        <g className="lbp__errs" data-hl="err">
          <rect className="lbp__errhit" x={LB.X0} y={errTop} width={right - LB.X0} height={LB.ERR_BASE - errTop} />
          {r.err.map((e, j) => (
            <rect key={j} className="lbp__err" x={lbX(j) - half} y={LB.ERR_BASE - lbErrH(e)} width={LB.BAR_W} height={lbErrH(e)} />
          ))}
        </g>
      </Board>
      <div className="lbp__read mono">
        <p className="lbp__row" data-hl="bits">
          {'平均每个值 '}
          <b data-v="bits">{String(s.bits)}</b>
          {' bit'}
        </p>
        <p className="lbp__row" data-hl="scale">
          {'scale '}
          <b data-v="scale">{scales.join('、')}</b>
        </p>
        <p className="lbp__row" data-hl={s.elem}>
          {`离群值 ${LB_OUT_VAL} → `}
          <b data-v="out">{fmt3(r.outHat)}</b>
        </p>
        <p className="lbp__row" data-hl="err">
          {`其余 ${LB_N - 1} 个的平均误差 `}
          <b data-v="err">{fmt3(r.restErr)}</b>
          {'，'}
          <b data-v="zeros">{String(r.zeros)}</b>
          {' 个变成 0'}
        </p>
      </div>
    </div>
  );
}
