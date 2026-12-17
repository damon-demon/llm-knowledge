import {
  fmt2,
  SD,
  SD_A,
  SD_C,
  SD_G,
  SD_Y_TICKS,
  sdBest,
  sdCycle,
  sdSpeedup,
  sdTokens,
  sdX,
  sdY,
} from '../../lib/speculative-decoding';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  alpha: number;
  gamma: number;
  c: number;
}

const GAMMAS = Array.from({ length: SD_G.max }, (_, i) => i + 1);

/**
 * 横轴是草稿长度 γ = 1 到 8。灰色的柱是每轮平均写出的 token 数 τ（当前的 γ 用主色），折线是相对逐个解码的加速，
 * 虚线是不加速的 1，警示色的圈是横轴 1 到 8 里加速最大的 γ（sdBest）。
 * 联动 key：accept（接受率那一行读数）、tokens（柱和 τ 那一行）、speedup（折线和加速那一行）、best（圈和最好的 γ 那一行）。
 */
export function SpecDecodePlot({ alpha, gamma, c }: Props) {
  const tau = sdTokens(alpha, gamma);
  const s = sdSpeedup(alpha, gamma, c);
  const best = sdBest(alpha, c);
  const pts = GAMMAS.map((g) => `${sdX(g)},${sdY(sdSpeedup(alpha, g, c))}`).join(' ');
  const even = alpha <= c + 1e-9;
  return (
    <div className="sdx">
      <Board width={SD.W} height={SD.H} label={`接受率 ${fmt2(alpha)}、草稿长度 ${gamma}、草稿的相对时间 ${fmt2(c)}：每轮平均写出 ${fmt2(tau)} 个 token，加速 ${fmt2(s)} 倍；横轴 1 到 8 里最好的草稿长度是 ${best}`}>
        {SD_Y_TICKS.map((t) => (
          <g key={t}>
            <line className="sdx__grid" x1={SD.X0} y1={sdY(t)} x2={SD.X1} y2={sdY(t)} />
            <text className="sdx__tick" x={SD.X0 - 3} y={sdY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        <line className="sdx__one" x1={SD.X0} y1={sdY(1)} x2={SD.X1} y2={sdY(1)} />
        <g className="sdx__tokens" data-hl="tokens">
          {GAMMAS.map((g) => (
            <rect key={g} className={g === gamma ? 'sdx__bar sdx__bar--on' : 'sdx__bar'} data-g={g} x={sdX(g) - SD.BAR / 2} y={sdY(sdTokens(alpha, g))} width={SD.BAR} height={SD.Y0 - sdY(sdTokens(alpha, g))} />
          ))}
        </g>
        <g className="sdx__speedup" data-hl="speedup">
          <polyline className="sdx__hit" points={pts} />
          <polyline className="sdx__line" points={pts} />
          {GAMMAS.map((g) => (
            <circle key={g} className={g === gamma ? 'sdx__dot sdx__dot--on' : 'sdx__dot'} cx={sdX(g)} cy={sdY(sdSpeedup(alpha, g, c))} r={g === gamma ? 3 : 2.2} />
          ))}
        </g>
        <circle className="sdx__best" data-hl="best" cx={sdX(best)} cy={sdY(sdSpeedup(alpha, best, c))} r={5.5} />
        {GAMMAS.map((g) => (
          <text key={g} className={g === gamma ? 'sdx__g sdx__g--on' : 'sdx__g'} x={sdX(g)} y={SD.LABEL_Y} textAnchor="middle">
            {String(g)}
          </text>
        ))}
        <text className="sdx__axis" x={(SD.X0 + SD.X1) / 2} y={SD.AXIS_Y} textAnchor="middle">
          草稿长度 γ
        </text>
      </Board>
      <div className="sdx__read mono">
        <p className="sdx__row" data-hl="accept">
          {'接受率 α '}
          <b data-v="alpha">{fmt2(alpha)}</b>
          {'：每个草稿 token 被接受的概率'}
        </p>
        <p className="sdx__row" data-hl="tokens">
          {'γ = '}
          <b data-v="gamma">{String(gamma)}</b>
          {' 时每轮平均写出 τ = '}
          <b data-v="tau">{fmt2(tau)}</b>
          {' 个 token'}
        </p>
        <p className="sdx__row" data-hl="speedup">
          {'一轮的时间 γc + 1 = '}
          <b data-v="cost">{fmt2(sdCycle(gamma, c))}</b>
          {'，加速 τ / (γc + 1) = '}
          <b data-v="speedup">{fmt2(s)}</b>
        </p>
        <p className="sdx__row" data-hl="best">
          {'横轴 1 到 8 里最好的 γ = '}
          <b data-v="best">{String(best)}</b>
          {'，加速 '}
          <b data-v="best-s">{fmt2(sdSpeedup(alpha, best, c))}</b>
          {even ? '（α 不大于 c，γ 取多少都不比逐个解码快）' : ''}
        </p>
      </div>
    </div>
  );
}

/** speculative-decoding 页「图示」：拖动接受率、草稿长度和草稿的相对时间，看每轮写出几个 token、加速多少、草稿写多长最好 */
export default function SpecDecodeExplorer() {
  return (
    <Explorable
      label="投机解码的期望：拖动接受率 α、草稿长度 γ 和草稿模型的相对时间 c，看每轮平均写出的 token 数、相对逐个解码的加速和最好的草稿长度"
      params={[
        { key: 'a', label: '接受率 α', min: SD_A.min, max: SD_A.max, step: SD_A.step, initial: SD_A.initial, format: (v) => fmt2(v / 100) },
        { key: 'g', label: '草稿长度 γ', min: SD_G.min, max: SD_G.max, initial: SD_G.initial, format: (v) => String(v) },
        { key: 'c', label: '草稿的相对时间 c', min: SD_C.min, max: SD_C.max, step: SD_C.step, initial: SD_C.initial, format: (v) => fmt2(v / 100) },
      ]}
    >
      {({ a, g, c }) => (
        <>
          <SpecDecodePlot alpha={a / 100} gamma={g} c={c / 100} />
          <p className="sdx__note">
            {'灰色的柱是每轮（草稿模型写 γ 个、目标模型验证一次）平均写出的 token 数 τ，算上验证时目标模型自己写的那一个，当前的 γ 用主色；折线是相对逐个解码的加速 τ / (γc + 1)，虚线是不加速的 1，警示色的圈是横轴 1 到 8 里加速最大的 γ（c = 0 时 γ 越长越好，α 大、c 小时最好的 γ 也可能超过 8）。示意：公式照 2211.17192，假设每个草稿 token 被接受的概率都是 α、各位置相互独立，目标模型一次验证 γ + 1 个位置和写一个 token 一样快（decode 受显存带宽限制时近似成立，比如 batch 小，或者上下文很长）；c 是草稿模型写一个 token 的时间，以目标模型一次前向为 1。真实的接受率随位置和内容变，相邻位置之间也相关。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
