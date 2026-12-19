import {
  LSH_B_INIT,
  LSH_B_MAX,
  LSH_B_MIN,
  LSH_FN_S,
  LSH_FP_S,
  LSH_R_INIT,
  LSH_R_MAX,
  LSH_R_MIN,
  LSH_T_INIT,
  LSH_TS,
  LSHX,
  lshProb,
  lshReadouts,
  lshSteepest,
  lshThreshold,
  lshxCurve,
  lshxX,
  lshxY,
} from '../../lib/lsh-curve';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  b: number;
  r: number;
  t: number;
}

const S_TICKS = [0, 0.5, 0.9, 1];
const P_TICKS = [0, 0.5, 1];
const ROW1 = 12;
const ROW2 = 27;

/**
 * 横轴是两篇文档的 Jaccard 相似度 s，纵轴是成为候选对的概率 1 − (1 − s^r)^b（主色的曲线）。
 * 虚线是近似阈值 (1/b)^(1/r)，灰色的竖线是去重阈值 t，空心圆是曲线最陡的点，两个警示色的圆点在 s = 0.5 和 s = 0.9。
 * 联动 key：prob（曲线和它的图例 ↔ data_curation.py 里 candidate_probability 的 return）、thr（虚线、图例和读数 ↔ lsh_threshold 的 return）、
 * steep（空心圆、图例和读数 ↔ steepest_point 的 return）、cut（阈值 t 的竖线、图例和读数 ↔ near_duplicates 里按 Jaccard 留下的那一行）、
 * fp、fn（两个圆点和各自的读数 ↔ error_rates 里算假阳性、假阴性的两行）。
 */
export function LshCurvePlot({ b, r, t }: Props) {
  const rd = lshReadouts(b, r, t);
  const thr = lshThreshold(b, r);
  const steep = lshSteepest(b, r);
  const base = LSHX.TOP + LSHX.PH;
  const curve = lshxCurve(b, r);
  return (
    <div className="lshx" data-b={b} data-r={r} data-t={t.toFixed(2)}>
      <Board width={LSHX.W} height={LSHX.H} label={`b = ${b}、r = ${r}：签名长 ${rd.k}，近似阈值 ${rd.thr}，s = 0.5 时成为候选的概率 ${rd.fp}，s = 0.9 时没成为候选的概率 ${rd.fn}`}>
        <g className="lshx__key" data-hl="prob">
          <line className="lshx__curve-line" x1={4} y1={ROW1 - 3} x2={18} y2={ROW1 - 3} />
          <text className="lshx__name" x={22} y={ROW1}>
            成为候选的概率
          </text>
        </g>
        <g className="lshx__key" data-hl="thr">
          <line className="lshx__thr" x1={108} y1={ROW1 - 3} x2={122} y2={ROW1 - 3} />
          <text className="lshx__name" x={126} y={ROW1}>
            近似阈值
          </text>
        </g>
        <g className="lshx__key" data-hl="cut">
          <line className="lshx__cut" x1={180} y1={ROW1 - 3} x2={194} y2={ROW1 - 3} />
          <text className="lshx__name" x={198} y={ROW1}>
            去重阈值 t
          </text>
        </g>
        <g className="lshx__key" data-hl="steep">
          <circle className="lshx__steep" cx={9} cy={ROW2 - 3} r={3.5} />
          <text className="lshx__name" x={17} y={ROW2}>
            最陡的点
          </text>
        </g>
        <g className="lshx__key lshx__key--probe">
          <circle className="lshx__probe" cx={80} cy={ROW2 - 3} r={3} />
          <text className="lshx__name" x={87} y={ROW2}>
            s = 0.5 和 0.9 处
          </text>
        </g>
        <line className="lshx__axis" x1={LSHX.X0} y1={base} x2={LSHX.X1} y2={base} />
        <line className="lshx__axis" x1={LSHX.X0} y1={LSHX.TOP} x2={LSHX.X0} y2={base} />
        {P_TICKS.map((p) => (
          <text key={p} className="lshx__tick" x={LSHX.X0 - 4} y={lshxY(p) + 3} textAnchor="end">
            {String(p)}
          </text>
        ))}
        {S_TICKS.map((s) => (
          <text key={s} className="lshx__tick" x={lshxX(s)} y={base + 11} textAnchor="middle">
            {String(s)}
          </text>
        ))}
        <text className="lshx__tick" x={LSHX.X1} y={base + 25} textAnchor="end">
          两篇文档的 Jaccard 相似度 s
        </text>
        <g className="lshx__cutline" data-hl="cut">
          <line className="lshx__cut" x1={lshxX(t)} y1={LSHX.TOP} x2={lshxX(t)} y2={base} />
          <rect className="lshx__hitbox" x={lshxX(t) - 4} y={LSHX.TOP} width={8} height={LSHX.PH} />
        </g>
        <g className="lshx__thrline" data-hl="thr">
          <line className="lshx__thr" x1={lshxX(thr)} y1={LSHX.TOP} x2={lshxX(thr)} y2={base} />
          <rect className="lshx__hitbox" x={lshxX(thr) - 4} y={LSHX.TOP} width={8} height={LSHX.PH} />
        </g>
        <g className="lshx__curve" data-hl="prob">
          <path className="lshx__curve-line" d={curve} />
          <path className="lshx__hit" d={curve} />
        </g>
        {steep !== null && <circle className="lshx__steep" cx={lshxX(steep)} cy={lshxY(lshProb(steep, b, r))} r={3.5} data-hl="steep" />}
        <circle className="lshx__probe" cx={lshxX(LSH_FP_S)} cy={lshxY(lshProb(LSH_FP_S, b, r))} r={3} data-hl="fp" />
        <circle className="lshx__probe" cx={lshxX(LSH_FN_S)} cy={lshxY(lshProb(LSH_FN_S, b, r))} r={3} data-hl="fn" />
      </Board>
      <div className="lshx__read">
        <p className="lshx__row">
          {'签名长度 k = b·r：'}
          <b data-v="k">{rd.k}</b>
        </p>
        <p className="lshx__row" data-hl="thr">
          {'近似阈值 (1/b)'}
          <sup>1/r</sup>
          {'：'}
          <b data-v="thr">{rd.thr}</b>
        </p>
        <p className="lshx__row" data-hl="steep">
          {'曲线最陡的点：'}
          <b data-v="steep">{rd.steep ?? '没有'}</b>
          {rd.steep === null ? '（b = 1 或 r = 1 时曲线不是 S 形）' : ''}
        </p>
        <p className="lshx__row" data-hl="cut">
          {`相似度正好是 t = ${t.toFixed(2)} 的一对成为候选的概率：`}
          <b data-v="cut">{rd.cut}</b>
        </p>
        <p className="lshx__row" data-hl="fp">
          {'s = 0.5 的一对成为候选的概率（低于 t，假阳性）：'}
          <b data-v="fp">{rd.fp}</b>
        </p>
        <p className="lshx__row" data-hl="fn">
          {'s = 0.9 的一对没成为候选的概率（高于 t，假阴性）：'}
          <b data-v="fn">{rd.fn}</b>
        </p>
      </div>
    </div>
  );
}

export default function LshCurveExplorer() {
  return (
    <Explorable
      label="MinHash LSH 的 S 形曲线：拖动段数 b、每段的哈希数 r 和去重阈值 t，看相似度为 s 的一对文档成为候选的概率、近似阈值、最陡的点和两种错误的概率"
      params={[
        { key: 'b', label: 'b（签名切成几段）', min: LSH_B_MIN, max: LSH_B_MAX, initial: LSH_B_INIT },
        { key: 'r', label: 'r（每段几个哈希值）', min: LSH_R_MIN, max: LSH_R_MAX, initial: LSH_R_INIT },
        { key: 't', label: 't（去重阈值）', min: 0, max: LSH_TS.length - 1, initial: LSH_T_INIT, format: (v) => LSH_TS[v].toFixed(2) },
      ]}
    >
      {({ b, r, t }) => (
        <>
          <LshCurvePlot b={b} r={r} t={LSH_TS[t]} />
          <p className="lshx__note">
            {'横轴是两篇文档 shingle 集合的 Jaccard 相似度 s，纵轴是 MinHash 签名切成 b 段、每段 r 个值以后，两篇有任一段完全相同、成为候选对的概率 1 − (1 − s'}
            <sup>r</sup>
            {')'}
            <sup>b</sup>
            {'。这里假设签名的每一位相等的概率都是 s、各位相互独立。初值 b = 14、r = 8 是 FineWeb 的设置。示意：曲线按公式算，不是在真实语料上量的。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
