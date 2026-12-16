/**
 * rlhf-rlaif「图示」：RLHF、RLAIF、CAI 三条流程。五行由上往下对齐：RL 的起点、采两个回答、谁来比较、训练偏好模型、RL。
 * 三个面板只有两处不同：第 3 行（偏好标签从哪来，三个面板都上主色），以及 CAI 的第 1 行（先做一轮按原则批评、修改的 SFT）。
 */

export type FeedbackKind = 'rlhf' | 'rlaif' | 'cai';

export const FEEDBACK_NAME: Record<FeedbackKind, string> = { rlhf: 'RLHF', rlaif: 'RLAIF', cai: 'CAI' };

export type FlowRole = 'start' | 'sample' | 'label' | 'rm' | 'rl';

export interface FlowRow {
  role: FlowRole;
  text: string;
  tone: 'muted' | 'accent' | 'latent';
  /** 联动 key：label 是第 3 行，sl 是 CAI 的第 1 行 */
  hl?: 'label' | 'sl';
}

export interface FeedbackFlowSpec {
  rows: FlowRow[];
  /** 右边有没有「原则清单」，箭头指向第 1 行和第 3 行 */
  constitution: boolean;
  /** 读数：偏好标签由谁给，人要做什么 */
  labeler: string;
  human: string;
}

const SAMPLE: FlowRow = { role: 'sample', text: '同一 prompt 采两个回答', tone: 'muted' };
const RM: FlowRow = { role: 'rm', text: '训练偏好模型（RM）', tone: 'muted' };
const RL: FlowRow = { role: 'rl', text: 'RL：RM 分 − β·KL', tone: 'muted' };

export const FLOWS: Record<FeedbackKind, FeedbackFlowSpec> = {
  rlhf: {
    rows: [{ role: 'start', text: 'SFT 模型', tone: 'muted' }, SAMPLE, { role: 'label', text: '人来判断哪个更好', tone: 'accent', hl: 'label' }, RM, RL],
    constitution: false,
    labeler: '人',
    human: '每一对都要标',
  },
  rlaif: {
    rows: [{ role: 'start', text: 'SFT 模型', tone: 'muted' }, SAMPLE, { role: 'label', text: 'LLM 判断哪个更好', tone: 'accent', hl: 'label' }, RM, RL],
    constitution: false,
    labeler: 'LLM',
    human: '写标注提示词',
  },
  cai: {
    rows: [
      { role: 'start', text: 'SL：批评、修改后 SFT', tone: 'latent', hl: 'sl' },
      SAMPLE,
      { role: 'label', text: 'LLM 按原则判断', tone: 'accent', hl: 'label' },
      RM,
      RL,
    ],
    constitution: true,
    labeler: 'LLM + 原则',
    human: '有害性只写原则',
  },
};

/** 面板的几何（SVG 坐标，y 向下）：方块的 x、宽、行高、行距、上边距；右边「原则清单」的 x 和宽 */
export const FF = { W: 200, BOX_X: 2, BOX_W: 136, ROW_H: 22, GAP: 10, TOP: 4, SIDE_X: 154, SIDE_W: 42 } as const;

/** 第 i 行方块的顶边 y */
export const rowY = (i: number): number => FF.TOP + i * (FF.ROW_H + FF.GAP);

/** 五行的总高度 */
export const FF_H = rowY(4) + FF.ROW_H + FF.TOP;

/** 原则清单方块：从第 1 行的顶边到第 3 行的底边 */
export const SIDE = { y: rowY(0), h: rowY(2) + FF.ROW_H - rowY(0) } as const;
