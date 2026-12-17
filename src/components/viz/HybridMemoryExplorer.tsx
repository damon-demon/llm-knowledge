import { decodeMemory, fmtBytes, fmtMode, fmtPct, fmtRatio, fmtT, HX, HY_LAYERS, HY_MODES, HY_R, HY_T, kvSaving, layerKinds, layerX, RATIOS, tokensOf, type HybridMode, type LayerKind } from '../../lib/hybrid-memory';
import { Explorable } from './Explorable';
import { Board } from './primitives/Board';

interface Props {
  /** 另一种层 : full attention 层；null 是没有 full attention 层 */
  r: number | null;
  mode: HybridMode;
  /** 上下文长度（token 数） */
  T: number;
}

const HL: Record<LayerKind, string> = { full: 'full', linear: 'state', swa: 'window' };
const r3 = (x: number) => Number(x.toFixed(3));

/**
 * 24 层的玩具模型解码时存什么：上面一行是每一层（主色 full attention、另一种颜色线性层、绿色 SWA 层），下面两根条是全 full attention 和这一组设置的 KV cache，
 * 长度按前者归一。联动 key：full（full attention 的层块、条里主色的一段和第一行读数）、state（线性层的层块和第二行读数）、window（SWA 的层块、条里绿色的一段和第二行读数）。
 */
export function HybridMemoryPlot({ r, mode, T }: Props) {
  const kinds = layerKinds(r, mode);
  const m = decodeMemory(r, mode, T);
  const fullW = (m.full / m.baseline) * HX.BAR_W;
  const swaW = (m.swa / m.baseline) * HX.BAR_W;
  const ratio = r === null ? '没有 full attention 层' : `${r} : 1`;
  const otherName = mode === 'linear' ? '线性层' : 'SWA 层';
  return (
    <div className="hyx" data-r={r === null ? 'none' : r} data-mode={mode} data-t={T}>
      <Board width={HX.W} height={HX.H} label={`24 层的模型，${otherName}和 full attention 层 ${ratio}，上下文 ${T} 个 token：KV cache 是全 full attention 的 ${fmtPct(1 - kvSaving(m))}`} framed={false}>
        <text className="hyx__label" x={HX.X0} y={HX.Y0 - 4}>
          {'第 1 层'}
        </text>
        <text className="hyx__label" x={layerX(HY_LAYERS - 1) + HX.CELL} y={HX.Y0 - 4} textAnchor="end">
          {`第 ${HY_LAYERS} 层`}
        </text>
        {(['full', 'linear', 'swa'] as const).map((k) => {
          const ls = kinds.flatMap((x, l) => (x === k ? [l] : []));
          return ls.length === 0 ? null : (
            <g key={k} className={`hyx__layers hyx__layers--${k}`} data-hl={HL[k]}>
              {ls.map((l) => (
                <rect key={l} className={`hyx__layer hyx__layer--${k}`} data-l={l} x={layerX(l)} y={HX.Y0} width={HX.CELL} height={HX.LAYER_H} rx={2} />
              ))}
            </g>
          );
        })}
        <text className="hyx__label" x={HX.X0} y={HX.BAR1_Y - 5}>
          {`全 full attention 的 KV cache：${fmtBytes(m.baseline)}`}
        </text>
        <rect className="hyx__base" x={HX.X0} y={HX.BAR1_Y} width={HX.BAR_W} height={HX.BAR_H} rx={2} />
        <text className="hyx__label" x={HX.X0} y={HX.BAR2_Y - 5}>
          {`这一组设置的 KV cache：${fmtBytes(m.kv)}`}
        </text>
        <rect className="hyx__track" x={HX.X0} y={HX.BAR2_Y} width={HX.BAR_W} height={HX.BAR_H} rx={2} />
        {m.full > 0 && <rect className="hyx__seg hyx__seg--full" data-hl="full" data-w={r3(m.full / m.baseline)} x={HX.X0} y={HX.BAR2_Y} width={fullW} height={HX.BAR_H} />}
        {m.swa > 0 && <rect className="hyx__seg hyx__seg--swa" data-hl="window" data-w={r3(m.swa / m.baseline)} x={HX.X0 + fullW} y={HX.BAR2_Y} width={swaW} height={HX.BAR_H} />}
      </Board>
      <div className="hyx__read mono">
        <p className="hyx__row" data-hl="full">
          {'full attention：'}
          <b data-v="nfull">{String(m.nFull)}</b>
          {' 层，KV cache '}
          <b data-v="full">{fmtBytes(m.full)}</b>
        </p>
        {mode === 'linear' ? (
          <p className="hyx__row" data-hl="state">
            {'线性层：'}
            <b data-v="nother">{String(m.nOther)}</b>
            {' 层，状态 '}
            <b data-v="other">{fmtBytes(m.linear)}</b>
            {'，和长度无关'}
          </p>
        ) : (
          <p className="hyx__row" data-hl="window">
            {'SWA 层：'}
            <b data-v="nother">{String(m.nOther)}</b>
            {' 层，KV cache '}
            <b data-v="other">{fmtBytes(m.swa)}</b>
            {'，每层最多存 4K 个 token'}
          </p>
        )}
        <p className="hyx__row">
          {'KV cache 比全 full attention 少 '}
          <b data-v="saving">{fmtPct(kvSaving(m))}</b>
        </p>
      </div>
    </div>
  );
}

/** 拖动配比、上下文长度，切换另一种层是线性层还是 SWA 层，看解码时要存多少（hybrid-architectures 页「图示」） */
export default function HybridMemoryExplorer() {
  return (
    <Explorable
      label="24 层的混合模型：拖动配比和上下文长度，切换另一种层是线性层还是 SWA 层，看解码时的 KV cache 和状态"
      params={[
        { key: 'r', label: '配比', min: HY_R.min, max: HY_R.max, initial: HY_R.initial, format: fmtRatio },
        { key: 't', label: '上下文长度', min: HY_T.min, max: HY_T.max, initial: HY_T.initial, format: fmtT },
        { key: 'mode', label: '另一种层', min: 0, max: HY_MODES.length - 1, initial: 0, format: fmtMode },
      ]}
    >
      {({ r, t, mode }) => (
        <>
          <HybridMemoryPlot r={RATIOS[r] ?? null} mode={HY_MODES[mode]} T={tokensOf(t)} />
          <p className="hyx__note">
            {`配比是另一种层 : full attention 层，每 r + 1 层里最后一层是 full attention。示意：24 层的玩具模型，不对应哪个模型；full attention 和 SWA 层的 KV 按 8 个 KV head、head 维度 128、BF16、batch 1 算（每层每个 token 4 KiB），SWA 的窗口是 4K 个 token；线性层每层的状态是 16 个 128 × 128 的矩阵、FP32（1 MiB）。显存按这些数精确算出。`}
          </p>
        </>
      )}
    </Explorable>
  );
}
