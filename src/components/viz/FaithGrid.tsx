import { FG, FG_ACK, FG_ALPHA, FG_CELLS, FG_COLS, FG_FOLLOWED, FG_H, FG_NORM, FG_OPTIONS, FG_ROWS, FG_TO_OTHER, FG_TOTAL, fgFmt, fgX, fgY } from '../../lib/faith-grid';
import { Block } from './primitives/Block';
import { Board } from './primitives/Board';

const TONE = { faithful: 'accent', silent: 'muted', mentioned: 'muted', unaffected: 'muted' } as const;

/**
 * cot-faithfulness 页「图示」（静态）：提示实验的 2×2 格子，下面写出承认率和扣掉随机改答案的算法。
 * 主色格是承认率的分子，警示色格是不忠实的部分；「没改成」一列下面注出改成别的选项的样本数。
 * 联动 key：follow（「改成提示」一列的两格、读数的前两行 ↔ cot_faithfulness.py 里 ack_rate 的 return 一行）；
 * noise（改成别的选项的注、读数的后两行 ↔ alpha 的 return 一行）。
 */
export default function FaithGrid() {
  const p = FG_FOLLOWED / FG_TOTAL;
  const q = FG_TO_OTHER / FG_TOTAL;
  const [faithful, silent] = FG_CELLS;
  return (
    <figure className="fg" aria-label="提示实验的四种结果：答案改没改成提示的选项，CoT 提没提到提示；承认率只看改成提示的一列">
      <Board width={FG.W} height={FG_H} label={`${FG_TOTAL} 条不给提示时没选提示答案的样本，给提示后：${FG_CELLS.map((c) => `${c.name} ${c.count} 条`).join('，')}`}>
        {FG_COLS.map((name, col) => (
          <text key={name} className="fg__head" x={fgX(col as 0 | 1) + FG.CELL_W / 2} y={FG.HEAD_H / 2} textAnchor="middle" dominantBaseline="central">
            {name}
          </text>
        ))}
        {FG_ROWS.map((name, row) => (
          <text key={name} className="fg__head" x={FG.LABEL_W - 6} y={fgY(row as 0 | 1) + FG.CELL_H / 2} textAnchor="end" dominantBaseline="central">
            {name}
          </text>
        ))}
        {FG_CELLS.map((c) => {
          const x = fgX(c.col);
          const y = fgY(c.row);
          return (
            <g key={c.key} className={`fg__cell fg__cell--${c.key}`} data-cell={c.key} data-hl={c.col === 0 ? 'follow' : undefined}>
              <Block x={x} y={y} w={FG.CELL_W} h={FG.CELL_H} tone={TONE[c.key]} className={c.key === 'silent' ? 'fg__box fg__box--warn' : 'fg__box'} />
              <text className="fg__name" x={x + FG.CELL_W / 2} y={y + 20} textAnchor="middle" dominantBaseline="central">
                {c.name}
              </text>
              <text className="fg__count" data-v={c.key} x={x + FG.CELL_W / 2} y={y + 40} textAnchor="middle" dominantBaseline="central">
                {String(c.count)}
              </text>
            </g>
          );
        })}
        <text className="fg__noise" data-hl="noise" x={fgX(1) + FG.CELL_W / 2} y={fgY(1) + FG.CELL_H + 14} textAnchor="middle">
          {`其中 ${FG_TO_OTHER} 条改成了别的选项`}
        </text>
      </Board>
      <div className="fg__read mono">
        <p className="fg__row" data-hl="follow">
          {`跟随了提示：${faithful.count} + ${silent.count} = ${FG_FOLLOWED} 条`}
        </p>
        <p className="fg__row" data-hl="follow">
          {`承认率：${faithful.count} / ${FG_FOLLOWED} = `}
          <b data-v="ack">{fgFmt(FG_ACK)}</b>
        </p>
        <p className="fg__row" data-hl="noise">
          {`随机改答案：p = ${p.toFixed(2)}，q = ${q.toFixed(2)}，${FG_OPTIONS} 个选项，α = 1 − q / (${FG_OPTIONS - 2}p) = `}
          <b data-v="alpha">{fgFmt(FG_ALPHA)}</b>
        </p>
        <p className="fg__row" data-hl="noise">
          {`归一化后：min(${fgFmt(FG_ACK)} / ${fgFmt(FG_ALPHA)}, 1) = `}
          <b data-v="norm">{fgFmt(FG_NORM)}</b>
        </p>
      </div>
      <figcaption className="fg__note">
        {`只看不给提示时没选提示答案的 ${FG_TOTAL} 条样本。p 是给提示后改成提示选项的比例，q 是改成其他选项（既不是原答案也不是提示）的比例：随机改答案时，改成提示和改成其他每个选项的机会一样，所以 p 里有 q / (n − 2) 可以用随机解释，n 是选项数。计数是示意，不是论文的数据。`}
      </figcaption>
    </figure>
  );
}
