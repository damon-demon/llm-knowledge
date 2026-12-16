import { DL, DL_H, DLP_SPEC, dlpLoss, dlpPath, dlX, dlY, type DlpKind } from '../../lib/dpo-loss';
import { Board } from './primitives/Board';

const TICKS = [-2, 0, 2, 4];
const NAME: Record<DlpKind, string> = { dpo: 'DPO', ipo: 'IPO', kto: 'KTO', simpo: 'SimPO' };

interface Props {
  kind: DlpKind;
}

/**
 * 一种 DPO 变体的 loss 随 margin m 的变化（Compare 面板，静态）：实线是这种方法，虚线是 DPO 作对照；
 * KTO 的实线是好的回答、点线是坏的回答；竖虚线是 IPO 的目标和 SimPO 的 γ；圆点是 m = 0 的位置。
 * 下面两个标签：要不要 reference，序列 log-prob 是求和还是按长度平均。
 * 联动 key：margin（曲线和竖虚线 ↔ 维度表「margin 越大时」）、ref、len（两个标签 ↔ 维度表的同名列 ↔ dpo_variants.py 里对应的行）。
 */
export default function DpoLossPanel({ kind }: Props) {
  const spec = DLP_SPEC[kind];
  const zero = dlpLoss(kind, 0);
  const base = DL.TOP + DL.PLOT_H;
  return (
    <div className="dlp" data-dlp={kind}>
      <Board width={DL.W} height={DL_H} label={`${NAME[kind]} 的 loss 随 margin 的变化，margin 为 0 时是 ${zero.toFixed(2)}`} framed={false}>
        <line className="dlp__axis" x1={DL.X0} y1={base} x2={DL.X1} y2={base} />
        <line className="dlp__axis" x1={dlX(0)} y1={DL.TOP} x2={dlX(0)} y2={base} />
        {kind !== 'dpo' && <path className="dlp__base" d={dlpPath('dpo')} />}
        <g className="dlp__loss" data-hl="margin">
          <path className="dlp__curve" d={dlpPath(kind)} />
          {spec.pair && <path className="dlp__curve dlp__curve--bad" d={dlpPath(kind, true)} />}
          {spec.target && (
            <>
              <line className="dlp__target" x1={dlX(spec.target.m)} y1={DL.TOP} x2={dlX(spec.target.m)} y2={base} />
              <text className="dlp__tick" x={dlX(spec.target.m) + 3} y={DL.TOP + 8}>
                {spec.target.label}
              </text>
            </>
          )}
        </g>
        <circle className="dlp__dot" cx={dlX(0)} cy={dlY(zero)} r={3} />
        {TICKS.map((t) => (
          <text key={t} className="dlp__tick" x={dlX(t)} y={base + 10} textAnchor="middle">
            {t < 0 ? `−${-t}` : t}
          </text>
        ))}
      </Board>
      <div className="dlp__read mono">
        {'m = 0 时 '}<b data-v="zero">{zero.toFixed(2)}</b>
      </div>
      <div className="dlp__tags">
        <span className={spec.ref ? 'dlp__tag' : 'dlp__tag dlp__tag--diff'} data-hl="ref">
          {spec.ref ? '要 π_ref' : '不要 π_ref'}
        </span>
        <span className={spec.len ? 'dlp__tag dlp__tag--diff' : 'dlp__tag'} data-hl="len">
          {spec.len ? '按长度平均' : '序列求和'}
        </span>
      </div>
    </div>
  );
}
