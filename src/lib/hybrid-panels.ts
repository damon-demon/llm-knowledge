/**
 * hybrid-thinking「图示」：一个模型既能思考也能不思考时，谁来决定走哪一边。
 * 用户开关：用户在提示里加标记，模板按标记切换，不思考时写一个空的思考块（Qwen3 一类）。
 * 模型自己选：模型写的第一个 token 决定，直接写 </think> 就是不思考（AdaptThink 一类）。
 * 外部路由：模型外面的路由器先读模型对题目的表示，再选思考或不思考的模式（ThinkSwitcher 一类）。
 * 示意：两边的长度是假设的，只用来比较谁来决定、在哪里分叉、多花什么。
 */

export type HybridKind = 'switch' | 'self' | 'route';
export const HYBRID_KINDS: readonly HybridKind[] = ['switch', 'self', 'route'];

export interface HybridSpec {
  /** 最上面的输入 */
  question: string;
  /** 做决定的那一格 */
  decide: string;
  /** 决定是不是在模型外面做的（虚线框） */
  external: boolean;
  /** 思考那一边、不思考那一边的第一格 */
  think: string;
  skip: string;
  /** 读数：谁决定、额外开销 */
  who: string;
  cost: string;
}

export const HYBRID: Record<HybridKind, HybridSpec> = {
  switch: { question: '题目 + 用户的标记', decide: '按用户的标记', external: false, think: '<think>', skip: '空思考块', who: '用户', cost: '没有' },
  self: { question: '题目', decide: '第一个 token', external: false, think: '开始推理', skip: '</think>', who: '模型自己', cost: '没有' },
  route: { question: '题目', decide: '路由器选模式', external: true, think: '思考模式', skip: '不思考模式', who: '外面的路由器', cost: '多一次判断' },
};

/** 思考那一边：第一格之后写几步推理再作答（示意） */
export const THINK_STEPS = 3;

/** 几何（SVG 坐标，y 向下）：题目、决定、两边分叉；左边是思考，右边是不思考 */
export const HYB = {
  W: 150,
  X0: 10,
  Q_H: 14,
  DEC_X: 30,
  DEC_Y: 24,
  DEC_W: 90,
  DEC_H: 14,
  /** 两边的列：左边 x 10–70，右边 x 80–140 */
  COL_W: 60,
  RIGHT_X: 80,
  TOP: 58,
  NODE_H: 10,
  ROW_GAP: 5,
  LABEL_Y: 49,
} as const;
export const hybY = (row: number): number => HYB.TOP + row * (HYB.NODE_H + HYB.ROW_GAP);
/** 左边一共几行：第一格、THINK_STEPS 步推理、答案 */
export const THINK_ROWS = THINK_STEPS + 2;
/** 右边：第一格、答案 */
export const SKIP_ROWS = 2;
export const HYB_H = hybY(THINK_ROWS - 1) + HYB.NODE_H + 4;
export const leftCx = HYB.X0 + HYB.COL_W / 2;
export const rightCx = HYB.RIGHT_X + HYB.COL_W / 2;
