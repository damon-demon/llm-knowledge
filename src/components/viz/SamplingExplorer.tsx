import { entropy } from '../../lib/attention';
import {
  fmt2,
  SP,
  SP_K,
  SP_M,
  SP_P,
  SP_PRESETS,
  SP_S,
  SP_T,
  SP_Y_TICKS,
  spCut,
  spCx,
  spRun,
  spSettings,
  spY,
  type SpPreset,
  type SpSettings,
  type SpStage,
} from '../../lib/sampling-strategies';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  preset: SpPreset;
  settings: SpSettings;
}

const MARK: Record<SpStage, string> = { topk: 'k', topp: 'p', minp: 'm' };

/** 一步截断之后剩几个：这一步没开时写「不截」，不带联动 key */
function StageCell({ stage, name, on, n }: { stage: SpStage; name: string; on: boolean; n: number }) {
  return (
    <span className="smp__cell" data-hl={on ? stage : undefined}>
      {`${name} `}
      <b data-v={stage}>{on ? `${n} 个` : '不截'}</b>
    </span>
  );
}

/**
 * 12 个 token 按 logit 从大到小排开，每个 token 两根柱：左边灰色的是只除以温度的概率，右边主色的是截断、重新归一化之后的概率（截掉的没有）。
 * 竖的虚线是 top-k 截在哪，竖的实线是 top-p 截在哪，警示色的横线是 min-p 的阈值（按灰色的柱量）；截掉的 token 下面标着是哪一步截的。
 * 联动 key：temp（灰色的柱和温度那一行读数）、topk / topp / minp（各自的线、截掉的标记和读数里那一格）、renorm（主色的柱和最后一行读数）。
 */
export function SamplingPlot({ preset, settings }: Props) {
  const r = spRun(preset.logits, settings);
  const kept = r.after.minp;
  const on = { topk: settings.k < preset.logits.length, topp: settings.p < 1, minp: settings.minP > 0 };
  const top = Math.max(...r.final);
  return (
    <div className="smp" data-preset={preset.key}>
      <Board width={SP.W} height={SP.H} label={`${preset.label}，温度 ${settings.T.toFixed(1)}：截断以后留下 ${kept} 个 token，最大的概率 ${fmt2(top)}`}>
        {SP_Y_TICKS.map((t) => (
          <g key={t}>
            <line className="smp__grid" x1={SP.X0} y1={spY(t)} x2={SP.X1} y2={spY(t)} />
            <text className="smp__tick" x={SP.X0 - 3} y={spY(t) + 3} textAnchor="end">
              {String(t)}
            </text>
          </g>
        ))}
        <g className="smp__temp" data-hl="temp">
          {r.tempered.map((q, i) => (
            <rect key={i} x={spCx(i) - SP.BAR - 1} y={spY(q)} width={SP.BAR} height={SP.Y0 - spY(q)} />
          ))}
        </g>
        <g className="smp__final" data-hl="renorm">
          {r.final.map((q, i) => (q > 0 ? <rect key={i} data-i={i} x={spCx(i) + 1} y={spY(q)} width={SP.BAR} height={SP.Y0 - spY(q)} /> : null))}
        </g>
        <line className="smp__axis" x1={SP.X0} y1={SP.Y0} x2={SP.X1} y2={SP.Y0} />
        {preset.tokens.map((t, i) => (
          <text key={t} className={r.cutBy[i] ? 'smp__tok smp__tok--cut' : 'smp__tok'} x={spCx(i)} y={SP.LABEL_Y} textAnchor="middle">
            {t}
          </text>
        ))}
        {r.cutBy.map((c, i) =>
          c ? (
            <text key={i} className="smp__mark" data-hl={c} x={spCx(i)} y={SP.MARK_Y} textAnchor="middle">
              {MARK[c]}
            </text>
          ) : null,
        )}
        {on.topk && (
          <g className="smp__k" data-hl="topk">
            <line className="smp__hit" x1={spCut(r.after.topk)} y1={SP.Y1} x2={spCut(r.after.topk)} y2={SP.Y0} />
            <line className="smp__line" x1={spCut(r.after.topk)} y1={SP.Y1} x2={spCut(r.after.topk)} y2={SP.Y0} />
          </g>
        )}
        {on.topp && (
          <g className="smp__p" data-hl="topp">
            <line className="smp__hit" x1={spCut(r.after.topp)} y1={SP.Y1} x2={spCut(r.after.topp)} y2={SP.Y0} />
            <line className="smp__line" x1={spCut(r.after.topp)} y1={SP.Y1} x2={spCut(r.after.topp)} y2={SP.Y0} />
          </g>
        )}
        {r.minPThreshold !== null && (
          <g className="smp__m" data-hl="minp">
            <line className="smp__hit" x1={SP.X0} y1={spY(r.minPThreshold)} x2={SP.X1} y2={spY(r.minPThreshold)} />
            <line className="smp__line" x1={SP.X0} y1={spY(r.minPThreshold)} x2={SP.X1} y2={spY(r.minPThreshold)} />
          </g>
        )}
      </Board>
      <div className="smp__read mono">
        <p className="smp__row" data-hl="temp">
          {`温度 ${settings.T.toFixed(1)}：最大的概率 `}
          <b data-v="q0">{fmt2(Math.max(...r.tempered))}</b>
          {'，熵 '}
          <b data-v="h0">{fmt2(entropy(r.tempered))}</b>
          {' nat'}
        </p>
        <p className="smp__row smp__stages">
          {'依次截断：'}
          <StageCell stage="topk" name="top-k" on={on.topk} n={r.after.topk} />
          {' → '}
          <StageCell stage="topp" name="top-p" on={on.topp} n={r.after.topp} />
          {' → '}
          <StageCell stage="minp" name="min-p" on={on.minp} n={r.after.minp} />
        </p>
        <p className="smp__row" data-hl="renorm">
          {'重新归一化：留下 '}
          <b data-v="kept">{kept}</b>
          {' 个，最大的概率 '}
          <b data-v="top">{fmt2(top)}</b>
          {'，熵 '}
          <b data-v="h1">{fmt2(entropy(r.final))}</b>
          {' nat'}
        </p>
      </div>
    </div>
  );
}

/** 选一个预设，拖动温度、top-k、top-p、min-p，看留下哪些 token、重新归一化以后的概率（sampling-strategies 页「图示」） */
export default function SamplingExplorer() {
  return (
    <Explorable
      label="12 个候选 token 的玩具 logits：选尖锐或平坦的预设，拖动温度和三种截断，看留下哪些 token、重新归一化以后的概率和熵"
      params={[
        { key: 's', label: '预设', min: SP_S.min, max: SP_S.max, initial: SP_S.initial, format: (v) => SP_PRESETS[v].label },
        { key: 't', label: '温度', min: SP_T.min, max: SP_T.max, initial: SP_T.initial, format: (v) => (v / 10).toFixed(1) },
        { key: 'k', label: 'top-k', min: SP_K.min, max: SP_K.max, initial: SP_K.initial, format: (v) => (v === SP_K.max ? '不截' : String(v)) },
        { key: 'p', label: 'top-p', min: SP_P.min, max: SP_P.max, step: SP_P.step, initial: SP_P.initial, format: (v) => (v === SP_P.max ? '不截' : fmt2(v / 100)) },
        { key: 'm', label: 'min-p', min: SP_M.min, max: SP_M.max, step: SP_M.step, initial: SP_M.initial, format: (v) => (v === SP_M.min ? '不截' : fmt2(v / 100)) },
      ]}
    >
      {({ s, t, k, p, m }) => (
        <>
          <SamplingPlot preset={SP_PRESETS[s]} settings={spSettings(t, k, p, m)} />
          <p className="smp__note">
            {'每个字两根柱：左边灰色的是只除以温度的概率，右边主色的是截断、重新归一化以后的概率，截掉的字没有主色的柱，下面标着是哪一步截的（k 是 top-k，p 是 top-p，m 是 min-p）。竖的虚线是 top-k 截在哪，竖的实线是 top-p 截在哪，警示色的横线是 min-p 的阈值（最大概率乘以 min-p，按灰色的柱量）。顺序和 Hugging Face transformers 一样：温度、top-k、top-p、min-p，后一步在前一步重新归一化以后的分布上算。示意：logits 是编的，只有 12 个候选；真实的词表有十几万个 token，长尾更长。熵用自然对数。'}
          </p>
        </>
      )}
    </Explorable>
  );
}
