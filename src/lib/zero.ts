/** ZeRO 级别；0 表示普通 DDP（什么都不切） */
export type ZeroStage = 0 | 1 | 2 | 3;

/** 模型状态：参数、梯度、优化器状态 */
export type ZeroState = 'param' | 'grad' | 'optim';
export const ZERO_STATES: readonly ZeroState[] = ['param', 'grad', 'optim'];

/**
 * 混合精度 Adam 每个参数占的字节：BF16 / FP16 参数 2、梯度 2，
 * 优化器状态 K = 12（FP32 主参数、一阶矩、二阶矩各 4）。合计 16，见 ZeRO 论文。
 */
export const BYTES_PER_PARAM: Readonly<Record<ZeroState, number>> = { param: 2, grad: 2, optim: 12 };

/** 第 stage 级 ZeRO 是否切分这一种状态：1 切优化器状态，2 再切梯度，3 再切参数 */
export function isSharded(stage: ZeroStage, state: ZeroState): boolean {
  const from: Record<ZeroState, ZeroStage> = { optim: 1, grad: 2, param: 3 };
  return stage >= from[state];
}

/** 每张卡上、每个参数平均占的模型状态字节数（gpus = 数据并行的卡数 N） */
export function zeroBytesPerParam(stage: ZeroStage, gpus: number): number {
  if (!Number.isInteger(gpus) || gpus < 1) throw new Error(`zeroBytesPerParam: gpus must be a positive integer, got ${gpus}`);
  return ZERO_STATES.reduce((s, st) => s + BYTES_PER_PARAM[st] / (isSharded(stage, st) ? gpus : 1), 0);
}

/**
 * 每一步训练每张卡的通信量，单位是 Ψ（参数个数）个元素，按 ZeRO 论文的口径（忽略 (N−1)/N）：
 * DDP 的 all-reduce = reduce-scatter + all-gather = 2Ψ；ZeRO-1/2 同样是 2Ψ；
 * ZeRO-3 在 forward、backward 前各 all-gather 一次参数，再 reduce-scatter 梯度，共 3Ψ。
 */
export function zeroCommPerParam(stage: ZeroStage): number {
  return stage === 3 ? 3 : 2;
}

/** 分步图里一个分片格子的状态：不在本卡 / 本卡持有 / 这一步刚出现或刚改变 */
export type CellState = 'absent' | 'held' | 'new';

export interface FsdpFrame {
  /** param[g][j]：GPU g 上参数第 j 个分片的状态 */
  param: CellState[][];
  /** grad[g][j]：GPU g 上梯度第 j 个分片的状态 */
  grad: CellState[][];
  /** 这一步的集合通信；只计算、不通信时为 null */
  collective: 'all-gather' | 'reduce-scatter' | null;
  /** 分步图下方色条上的文字 */
  band: string;
}

/** FSDP（FULL_SHARD，即 ZeRO-3）一层的分步过程，共 7 步 */
export const FSDP_STEP_COUNT = 7;

/** 第 step 步（0 起）时各卡的参数 / 梯度分片状态 */
export function fsdpFrame(step: number, gpus = 4): FsdpFrame {
  if (!Number.isInteger(step) || step < 0 || step >= FSDP_STEP_COUNT) throw new Error(`fsdpFrame: step must be in [0, ${FSDP_STEP_COUNT - 1}], got ${step}`);
  const grid = (f: (g: number, j: number) => CellState) => Array.from({ length: gpus }, (_, g) => Array.from({ length: gpus }, (_, j) => f(g, j)));
  const own = (mine: CellState, others: CellState) => grid((g, j) => (g === j ? mine : others));
  const none = grid(() => 'absent');
  switch (step) {
    case 0:
      return { param: own('held', 'absent'), grad: none, collective: null, band: '常驻：每卡只存自己的 1/4' };
    case 1:
      return { param: own('held', 'new'), grad: none, collective: 'all-gather', band: 'all-gather 参数' };
    case 2:
      return { param: own('held', 'absent'), grad: none, collective: null, band: 'forward 计算，算完释放' };
    case 3:
      return { param: own('held', 'new'), grad: none, collective: 'all-gather', band: 'all-gather 参数' };
    case 4:
      return { param: grid(() => 'held'), grad: grid(() => 'new'), collective: null, band: 'backward 计算本地梯度' };
    case 5:
      return { param: own('held', 'absent'), grad: own('new', 'absent'), collective: 'reduce-scatter', band: 'reduce-scatter 梯度' };
    default:
      return { param: own('new', 'absent'), grad: own('held', 'absent'), collective: null, band: '优化器只更新本卡分片' };
  }
}

/** 一张卡持有几个分片（absent 以外的格子数） */
export function heldCount(row: CellState[]): number {
  return row.filter((c) => c !== 'absent').length;
}

/** ZeroShards 面板的几何（SVG 坐标）：宽、高、左侧标签宽、GPU 列宽与间距、各行的 y 与高（高度按每参数字节数 ×4） */
export const ZS = {
  W: 132,
  H: 92,
  LEFT: 16,
  COL: 26,
  GAP: 4,
  rows: { param: { y: 16, h: 8 }, grad: { y: 28, h: 8 }, optim: { y: 40, h: 48 } } as Record<ZeroState, { y: number; h: number }>,
} as const;

/** FsdpStepFigure 的几何：宽、高、GPU 列起点 / 间距 / 列宽，两行的 y、格子高，色条 y / 高，底部文字 y */
export const FS = { W: 320, H: 124, X0: 44, STEP: 68, COL: 60, PY: 20, GY: 44, CH: 14, BY: 70, BH: 20, TY: 112 } as const;
