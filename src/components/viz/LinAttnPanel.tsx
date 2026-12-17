import { cellX, cellY, chipX, countVia, decodeMemory, LIN_C, LIN_T, LN, S_X, via, type LinKind } from '../../lib/linear-attention';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: LinKind;
}

const LABEL: Record<LinKind, string> = {
  softmax: `softmax attention：${LIN_T} 个 token，${countVia('softmax', 'pair')} 对打分全部显式算出、按行 softmax；解码时存前面全部的 k、v`,
  parallel: `并行形式：${countVia('parallel', 'pair')} 对打分全部显式算出，乘上因果 mask，不做 softmax；训练时用，解码时改用 recurrent 形式`,
  recurrent: `recurrent 形式：一对都不显式算，每个 token 写进同一个状态 S，${countVia('recurrent', 'state')} 对都经过 S；解码时只存 S`,
  chunk: `chunkwise 形式，块长 ${LIN_C}：块内 ${countVia('chunk', 'pair')} 对显式算出，块间 ${countVia('chunk', 'state')} 对经过前一块留下的 S；解码时只存 S`,
};

/**
 * linear-attention 页 Compare 面板（静态）：8 × 8 的格子里，行是 query、列是 key，主色是显式算出打分的一对，另一种颜色是经过状态 S 的一对，虚线格看不见（j > i）。
 * 下面一行是解码时存的东西：softmax 存全部 k、v（每个 token 一个小方块），recurrent 和 chunkwise 只存一个 S。
 * 联动 key：pair（显式算的格子、读数的第一行 ↔ linear_attention.py 里算打分的一行）；
 * state（recurrent 里经过 S 的格子、S 方块、解码那一行读数 ↔ recurrent 形式更新 S 的一行）；
 * chunk（chunkwise 里块间经过 S 的格子 ↔ chunkwise 形式里加上前一块状态的一行）。
 */
export default function LinAttnPanel({ kind }: Props) {
  const cells = Array.from({ length: LIN_T * LIN_T }, (_, n) => ({ i: Math.floor(n / LIN_T), j: n % LIN_T }));
  const at = (how: ReturnType<typeof via>) => cells.filter((c) => via(kind, c.i, c.j) === how);
  const cell = (c: { i: number; j: number }, cls: string) => (
    <rect key={`${c.i}-${c.j}`} className={`lna__cell ${cls}`} data-i={c.i} data-j={c.j} x={cellX(c.j)} y={cellY(c.i)} width={LN.CELL} height={LN.CELL} />
  );
  const pairs = at('pair');
  const viaState = at('state');
  const hasState = kind === 'recurrent' || kind === 'chunk';
  return (
    <div className="lna" data-lna={kind}>
      <Board width={LN.W} height={LN.H} label={LABEL[kind]} framed={false}>
        <g className="lna__masked">{at(null).map((c) => cell(c, 'lna__cell--masked'))}</g>
        {pairs.length > 0 && (
          <g className="lna__pairs" data-hl="pair">
            {pairs.map((c) => cell(c, 'lna__cell--pair'))}
          </g>
        )}
        {viaState.length > 0 && (
          <g className="lna__via" data-hl={kind === 'chunk' ? 'chunk' : 'state'}>
            {viaState.map((c) => cell(c, 'lna__cell--state'))}
          </g>
        )}
        {kind === 'softmax' && (
          <g className="lna__kv">
            {Array.from({ length: LIN_T }, (_, t) => (
              <rect key={t} className="lna__chip" x={chipX(t)} y={LN.MEM_Y - LN.CHIP / 2} width={LN.CHIP} height={LN.CHIP} rx={1.5} />
            ))}
          </g>
        )}
        {hasState && <Block x={S_X} y={LN.MEM_Y - LN.S_H / 2} w={LN.S_W} h={LN.S_H} tone="latent" hl="state" label="S" className="lna__s" />}
      </Board>
      <div className="lna__read mono">
        <p className="lna__row" data-hl="pair">
          {'显式算 '}
          <b data-v="pair">{String(pairs.length)}</b>
          {' 对'}
        </p>
        <p className="lna__row" data-hl={hasState ? 'state' : undefined}>
          {kind === 'parallel' ? '解码' : '解码存 '}
          <b data-v="mem">{decodeMemory(kind)}</b>
        </p>
      </div>
    </div>
  );
}
