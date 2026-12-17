import { arrowHead } from '../../lib/viz-layout';
import { candidateTree, DH, DH_SPEC, DH_TARGET, DH_TOP, dhInput, dhPasses, dhTokBottom, treeStats, type DhKind } from '../../lib/draft-heads';
import { Board } from './primitives/Board';

interface Props {
  kind: DhKind;
}

const LABEL: Record<DhKind, string> = {
  draft: '独立草稿模型：另一个小模型只读 token，读目标模型写出的「很」出位置 t+2 的「好」，再读「好」出位置 t+3 的「，」，一个接一个跑两次；不读目标模型的隐状态',
  medusa: 'Medusa：目标模型位置 t 的隐状态同时送进头 1 和头 2，头 1 出位置 t+2 的前两名「好」「热」，头 2 出位置 t+3 的前两名「，」「啊」，两个头互不相读，也不读「很」；候选两两组合成一棵 6 个节点、4 条路径的树',
  eagle: 'EAGLE：草稿层读目标模型的特征（位置 t 的隐状态）和「很」，预测下一个特征，经目标模型的输出头得到「好」；同一个草稿层再读预测的特征和「好」，得到「，」',
  mtp: 'MTP：模块 1 读主干位置 t 的隐状态和「很」，经共用的输出头得到「好」；模块 2 读模块 1 的隐状态和「好」，得到「，」；每个深度一个模块',
};

/** 一段折线箭头：points 依次连起来，最后一段画箭头；外面套一条透明的宽线接指针 */
function Link({ points, cls }: { points: [number, number][]; cls: string }) {
  const [x1, y1] = points[points.length - 2];
  const [x2, y2] = points[points.length - 1];
  const tip = arrowHead(x1, y1, x2, y2, 6);
  const line = [...points.slice(0, -1), [tip.base.x, tip.base.y]].map(([x, y]) => `${x},${y}`).join(' ');
  const all = points.map(([x, y]) => `${x},${y}`).join(' ');
  return (
    <g className={cls}>
      <polyline className="dhx__hit" points={all} />
      <polyline className="dhx__line" points={line} />
      <polygon className="dhx__head" points={tip.points} />
    </g>
  );
}

/**
 * medusa-eagle-mtp 页 Compare 面板（静态）：三列是位置 t+1、t+2、t+3。底下是目标模型和它在位置 t 的隐状态，
 * 左上是目标模型上一轮写出的「很」（主色实心），右边两列是草稿（虚线框），中间一排是草稿要跑的框。
 * 联动 key：draft（草稿的框 ↔ 维度表「额外参数」一列）；input（隐状态和「很」送进草稿的箭头、「草稿读」那一行）；
 * chain（后一个位置读前一个位置草稿的箭头、「串行跑」那一行 ↔「草稿自回归」一列）；
 * tree（Medusa 候选之间的连线、「候选」那一行 ↔ medusa_eagle_mtp.py 里 candidate_tree 记下父节点的一行）。
 */
export default function DraftHeadsPanel({ kind }: Props) {
  const s = DH_SPEC[kind];
  const [c0, c1, c2] = DH.COLS;
  const tree = s.sizes[0] > 1;
  const { nodes, paths } = treeStats(candidateTree(s.sizes));
  const tokBottom = dhTokBottom(kind);
  const boxMid = DH.BOX_Y + DH.BOX_H / 2;
  const boxBottom = DH.BOX_Y + DH.BOX_H;
  const half = DH.TOK_W / 2;
  const candMid = (j: number) => DH.CAND_Y[j] + DH.CAND_H / 2;
  const tokMid = DH.TOK_Y + DH.TOK_H / 2;
  return (
    <div className="dhx" data-dhx={kind}>
      <Board width={DH.W} height={DH.H} label={LABEL[kind]} framed={false}>
        {DH.COLS.map((x, i) => (
          <text key={x} className="dhx__pos" x={x} y={DH.POS_Y} textAnchor="middle">
            {`t+${i + 1}`}
          </text>
        ))}
        <g className="dhx__tgt">
          <rect x={DH.TGT_X} y={DH.TGT_Y} width={DH.TGT_W} height={DH.TGT_H} rx={4} />
          <text x={(c1 + c2) / 2} y={DH.TGT_Y + 16} textAnchor="middle">
            目标模型
          </text>
          <rect className="dhx__port" x={c0 - DH.PORT_W / 2} y={DH.PORT_Y} width={DH.PORT_W} height={DH.PORT_H} rx={3} />
          <text className="dhx__port-t" x={c0} y={DH.PORT_Y + 11.5} textAnchor="middle">
            隐状态
          </text>
        </g>
        <Link points={[[c0, DH.PORT_Y], [c0, DH.TOK_Y + DH.TOK_H]]} cls="dhx__out" />
        <text className="dhx__lab" x={c0 + 5} y={(DH.PORT_Y + DH.TOK_Y + DH.TOK_H) / 2 + 3}>
          输出头
        </text>
        {tree ? (
          <g className="dhx__tree" data-hl="tree">
            {[0, 1].map((j) => (
              <g key={`a${j}`}>
                <line className="dhx__hit" x1={c0 + half} y1={tokMid} x2={c1 - half} y2={candMid(j)} />
                <line className="dhx__edge" x1={c0 + half} y1={tokMid} x2={c1 - half} y2={candMid(j)} />
              </g>
            ))}
            {[0, 1].flatMap((a) =>
              [0, 1].map((b) => (
                <g key={`b${a}${b}`}>
                  <line className="dhx__hit" x1={c1 + half} y1={candMid(a)} x2={c2 - half} y2={candMid(b)} />
                  <line className="dhx__edge" x1={c1 + half} y1={candMid(a)} x2={c2 - half} y2={candMid(b)} />
                </g>
              )),
            )}
          </g>
        ) : null}
        <g className="dhx__input" data-hl="input">
          {s.hidden ? <Link points={[[c0 + DH.PORT_W / 2, DH.BUS_Y], [c1, DH.BUS_Y], [c1, boxBottom]]} cls="dhx__bus" /> : null}
          {s.hidden && !s.chain ? <Link points={[[c1, DH.BUS_Y], [c2, DH.BUS_Y], [c2, boxBottom]]} cls="dhx__bus" /> : null}
          {s.token ? <Link points={[[c0 + half, tokMid + 3], [c1 - 28, DH.BOX_Y]]} cls="dhx__feed" /> : null}
        </g>
        {s.chain ? (
          <g className="dhx__chain" data-hl="chain">
            <Link points={[[c1 + half, tokMid + 3], [c2 - 28, DH.BOX_Y]]} cls="dhx__feed" />
            {s.carry ? (
              <>
                <Link points={[[c1 + DH.BOX_W / 2, boxMid + 4], [c2 - DH.BOX_W / 2, boxMid + 4]]} cls="dhx__carry" />
                <text className="dhx__lab dhx__carry-t" x={(c1 + c2) / 2} y={boxMid + 15} textAnchor="middle">
                  {s.carry}
                </text>
              </>
            ) : null}
          </g>
        ) : null}
        {[c1, c2].map((x) => (
          <Link key={x} points={[[x, DH.BOX_Y], [x, tokBottom + 2]]} cls="dhx__out" />
        ))}
        <rect className="dhx__tok dhx__tok--target" x={c0 - half} y={DH.TOK_Y} width={DH.TOK_W} height={DH.TOK_H} rx={3} />
        <text className="dhx__tok-t" x={c0} y={DH.TOK_Y + 13} textAnchor="middle">
          {DH_TARGET}
        </text>
        {[c1, c2].map((x, d) =>
          tree ? (
            <g key={x} className="dhx__cands">
              <rect className="dhx__group" x={x - half - 3} y={DH.CAND_Y[0] - 2} width={DH.TOK_W + 6} height={DH.CAND_Y[1] + DH.CAND_H - DH.CAND_Y[0] + 4} rx={4} />
              {DH_TOP[d].map((t, j) => (
                <g key={t}>
                  <rect className="dhx__tok dhx__tok--draft" data-tok={t} x={x - half} y={DH.CAND_Y[j]} width={DH.TOK_W} height={DH.CAND_H} rx={3} />
                  <text className="dhx__tok-d" x={x} y={DH.CAND_Y[j] + 12} textAnchor="middle">
                    {t}
                  </text>
                </g>
              ))}
            </g>
          ) : (
            <g key={x}>
              <rect className="dhx__tok dhx__tok--draft" data-tok={DH_TOP[d][0]} x={x - half} y={DH.TOK_Y} width={DH.TOK_W} height={DH.TOK_H} rx={3} />
              <text className="dhx__tok-d" x={x} y={DH.TOK_Y + 13} textAnchor="middle">
                {DH_TOP[d][0]}
              </text>
            </g>
          ),
        )}
        <g className="dhx__draft" data-hl="draft">
          {[c1, c2].map((x, d) => (
            <g key={x} className="dhx__box">
              <rect x={x - DH.BOX_W / 2} y={DH.BOX_Y} width={DH.BOX_W} height={DH.BOX_H} rx={4} />
              <text x={x} y={DH.BOX_Y + 15.5} textAnchor="middle">
                {s.boxes[d]}
              </text>
            </g>
          ))}
        </g>
      </Board>
      <div className="dhx__read mono">
        <p className="dhx__row" data-hl="input">
          {'草稿读 '}
          <b data-v="input">{dhInput(kind)}</b>
        </p>
        <p className="dhx__row" data-hl="chain">
          {'草稿串行跑 '}
          <b data-v="passes">{String(dhPasses(kind))}</b>
          {s.chain ? ' 次，一个位置一次' : ' 次，两个头同时出'}
        </p>
        <p className="dhx__row" data-hl="tree">
          {'候选 '}
          <b data-v="paths">{String(paths)}</b>
          {' 条路径、'}
          <b data-v="nodes">{String(nodes)}</b>
          {' 个节点'}
        </p>
      </div>
    </div>
  );
}
