import { Explorable } from './Explorable';
import RopeClocks from './RopeClocks';

/** 拖动 query 位置 m 和 key 位置 n，看每对维度怎么转、q·k 怎么变（rope 页「图示」） */
export default function RopeExplorer() {
  return (
    <Explorable
      label="RoPE：拖动 query 和 key 的位置，看每对维度旋转，以及 q·k 只随 m − n 变化"
      params={[
        { key: 'm', label: 'query 位置 m', min: 0, max: 48, initial: 6 },
        { key: 'n', label: 'key 位置 n', min: 0, max: 48, initial: 2 },
      ]}
    >
      {({ m, n }) => (
        <>
          <RopeClocks m={m} n={n} />
          <p className="ropec__note">
            玩具设定：d = 8（4 对维度）、b = 10<sup>4</sup>。q 和 k 的每一对都从 (1, 0) 出发，所以 q·k = Σ cos((m − n)·θ<sub>i</sub>)。把 m 和 n 同时加减同一个数，q·k 不变。
          </p>
        </>
      )}
    </Explorable>
  );
}
