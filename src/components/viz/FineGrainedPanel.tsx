import { activeUnits, bigX, bigY, combos, FG, FG_H, FG_SMALL_H, FG_SMALL_W, FINE, smallX, smallY, thousands, type FineKind } from '../../lib/fine-grained';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

interface Props {
  kind: FineKind;
}

const LABEL: Record<FineKind, string> = {
  coarse: '常规：8 个 expert，每个 token 选 2 个，激活 2 份参数，路由组合 28 种，没有共享 expert',
  fine: '细粒度：每个 expert 切成 4 份，32 个 expert，每个 token 选 8 个，激活的还是 2 份参数，路由组合 10,518,300 种',
  shared: '细粒度加共享：32 份里的 1 份是共享 expert，每个 token 都经过；其余 31 个路由 expert 选 7 个，激活 2 份参数，路由组合 2,629,575 种',
};

/**
 * moe-fine-grained-shared 页 Compare 面板（静态）：同样 8 份 FFN 参数，按三种切法画出来，主色的是这个 token 选中的路由 expert。
 * 联动 key：active（选中的路由 expert、读数的第一行和维度表的「激活参数」一列）；combo（读数的第二行和「路由组合」一列）；
 * shared（共享 expert、读数的第三行和「共享 expert」一列）。
 */
export default function FineGrainedPanel({ kind }: Props) {
  const s = FINE[kind];
  const n = s.routed + s.shared;
  const picked = new Set(s.picked);
  const size = s.split === 1 ? '1' : `1/${s.split}`;
  const at = (i: number) =>
    s.split === 1 ? { x: bigX(i), y: bigY(i), w: FG.BIG_W, h: FG.BIG_H } : { x: smallX(i), y: smallY(i), w: FG_SMALL_W, h: FG_SMALL_H };
  const rest = Array.from({ length: n }, (_, i) => i).filter((i) => i >= s.shared && !picked.has(i));
  return (
    <div className="fgx" data-fgx={kind}>
      <Board width={FG.W} height={FG_H} label={LABEL[kind]} framed={false}>
        {rest.map((i) => (
          <Block key={i} {...at(i)} />
        ))}
        {s.shared > 0 && <Block {...at(0)} tone="latent" hl="shared" className="fgx__shared" />}
        <g className="fgx__picked" data-hl="active">
          {s.picked.map((i) => (
            <Block key={i} {...at(i)} tone="accent" />
          ))}
        </g>
      </Board>
      <div className="fgx__read mono">
        <p className="fgx__row" data-hl="active">
          {'激活 '}
          <b data-v="active">{String(activeUnits(s))}</b>
          {` 份 = ${s.shared > 0 ? `(${s.shared}+${s.k})` : s.k} × ${size}`}
        </p>
        <p className="fgx__row" data-hl="combo">
          {'路由组合 '}
          <b data-v="combo">{thousands(combos(s))}</b>
        </p>
        <p className="fgx__row" data-hl="shared">
          {'共享 expert：'}
          <b data-v="shared">{s.shared > 0 ? `${s.shared} 个` : '没有'}</b>
        </p>
      </div>
    </div>
  );
}
