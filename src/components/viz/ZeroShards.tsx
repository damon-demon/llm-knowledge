import { isSharded, ZERO_STATES, zeroBytesPerParam, ZS, type ZeroStage, type ZeroState } from '../../lib/zero';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

const ROW_LABEL: Record<ZeroState, string> = { param: 'P', grad: 'G', optim: 'OS' };
const STATE_NAME: Record<ZeroState, string> = { param: '参数', grad: '梯度', optim: '优化器状态' };

interface Props {
  /** 面板名，用在读屏说明里 */
  name: string;
  /** 0 = DDP，1–3 = ZeRO-1/2/3 */
  stage: ZeroStage;
  /** 数据并行的卡数 N */
  gpus: number;
}

const fmt = (n: number) => String(Number(n.toFixed(2)));

/**
 * 一种数据并行方案下每张卡存什么：每列一张卡，三行依次是参数 P、梯度 G、优化器状态 OS，行高按每参数字节数（2 : 2 : 12）。
 * 没切分的状态画成灰色完整方块；切分的状态画成 N 格虚线框，本卡负责的那一格用主色。
 * 底部条是每卡模型状态字节数，和 DDP 用同一比例尺。联动 key：param、grad、optim。
 */
export default function ZeroShards({ name, stage, gpus }: Props) {
  const sharded = ZERO_STATES.filter((s) => isSharded(stage, s));
  const bytes = zeroBytesPerParam(stage, gpus);
  const full = zeroBytesPerParam(0, gpus);
  const pct = Math.round((bytes / full) * 100);
  const label = sharded.length === 0 ? `${name}：${gpus} 张卡，每卡存完整的参数、梯度和优化器状态` : `${name}：${gpus} 张卡，切分${sharded.map((s) => STATE_NAME[s]).join('、')}`;
  return (
    <div className="zs" data-zs={stage}>
      <Board width={ZS.W} height={ZS.H} label={label} framed={false}>
        {Array.from({ length: gpus }, (_, g) => {
          const x = ZS.LEFT + g * (ZS.COL + ZS.GAP);
          return (
            <text key={`t${g}`} className="zs__gpu" x={x + ZS.COL / 2} y={9} textAnchor="middle">
              GPU{g}
            </text>
          );
        })}
        {ZERO_STATES.map((s) => (
          <text key={`r${s}`} className="zs__row" x={0} y={ZS.rows[s].y + Math.min(ZS.rows[s].h, 12) / 2} dominantBaseline="central">
            {ROW_LABEL[s]}
          </text>
        ))}
        {ZERO_STATES.flatMap((s) =>
          Array.from({ length: gpus }, (_, g) => {
            const x = ZS.LEFT + g * (ZS.COL + ZS.GAP);
            const { y, h } = ZS.rows[s];
            if (!isSharded(stage, s)) return <Block key={`${s}${g}`} x={x} y={y} w={ZS.COL} h={h} tone="muted" hl={s} className="zs__full" />;
            const w = ZS.COL / gpus;
            return (
              <g key={`${s}${g}`}>
                <Block x={x} y={y} w={ZS.COL} h={h} tone="muted" hl={s} cells={gpus} dashed className="zs__absent" />
                <Block x={x + g * w} y={y} w={w} h={h} tone="accent" hl={s} className="zs__own" />
              </g>
            );
          }),
        )}
      </Board>
      <div className="zs__bar" aria-hidden="true">
        <span className="zs__fill" style={{ width: `${pct}%` }} />
      </div>
      <div className="zs__val mono">
        {fmt(bytes)}Ψ<span className="zs__ratio">{stage === 0 ? '（基准）' : `（DDP 的 ${pct}%）`}</span>
      </div>
    </div>
  );
}
