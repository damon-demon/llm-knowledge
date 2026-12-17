"""SGLang 式的 prefix cache：一棵 radix tree，每条边上是一段 token，节点存这段 token 的 KV（这里只记长度）。
新请求从根往下找最长的公共前缀，命中的部分不用再算；没命中的部分算完插进树里，插在一条边的中间时把这条边切成两段。
显存不够时删最久没用过的叶子，正在被请求用着（引用计数大于 0）的节点不删。纯 Python。
prefix-caching 页的图走的是同一串请求，树、命中的长度和删掉的节点都和图里一样。"""


# @region:main
class Node:
    def __init__(self, tokens, parent):
        self.tokens = tokens
        self.parent = parent
        self.children = {}
        self.ref = 0
        self.last = 0


def common_len(a, b):
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


class RadixCache:
    def __init__(self, capacity):
        self.root = Node([], None)
        self.capacity = capacity
        self.size = 0
        self.clock = 0

    def match(self, tokens):
        # @step:1 从根往下走：按下一个 token 找子节点，比到第一个不同的 token 为止
        node, n, path = self.root, 0, []
        while n < len(tokens) and tokens[n] in node.children:
            child = node.children[tokens[n]]
            k = common_len(child.tokens, tokens[n:])  # @hl:match
            path.append(child)
            n += k
            if k < len(child.tokens):
                break
            node = child
        return n, path

    def split(self, node, k):
        # @step:2 只命中一条边的前 k 个 token：切成两段，前一段是新的父节点，原来的节点挂在它下面
        top = Node(node.tokens[:k], node.parent)
        top.ref, top.last = node.ref, node.last
        node.parent.children[top.tokens[0]] = top
        node.tokens = node.tokens[k:]  # @hl:split
        node.parent = top
        top.children[node.tokens[0]] = node
        return top

    def request(self, tokens):
        # @step:3 新请求：命中的前缀锁住（引用计数加 1），时间戳更新为现在
        self.clock += 1
        hit, path = self.match(tokens)
        if path:
            k = hit - sum(len(x.tokens) for x in path[:-1])
            if k < len(path[-1].tokens):
                path[-1] = self.split(path[-1], k)
        for x in path:
            x.ref += 1  # @hl:lock
            x.last = self.clock
        # @step:4 剩下的 token 要新算：先腾出地方，再挂成一个新的叶子
        rest = tokens[hit:]
        if rest:
            self.evict(len(rest))
            parent = path[-1] if path else self.root
            leaf = Node(rest, parent)
            leaf.ref, leaf.last = 1, self.clock
            parent.children[rest[0]] = leaf
            self.size += len(rest)
        return hit

    def release(self, tokens):
        # 请求结束：路径上的引用计数减 1，KV 留在树里给以后的请求用
        for x in self.match(tokens)[1]:
            x.ref -= 1

    def evict(self, need):
        # @step:5 删最久没用过的叶子；被锁住的跳过，删完父节点可能变成新的叶子
        while self.size + need > self.capacity:
            leaves = [x for x in self.nodes() if not x.children and x.ref == 0]
            if not leaves:
                raise MemoryError("every leaf is in use")
            # ⚠️ 只能删叶子：删中间的节点，它下面的子节点就接不上前缀了
            leaf = min(leaves, key=lambda x: x.last)  # @hl:evict
            del leaf.parent.children[leaf.tokens[0]]
            self.size -= len(leaf.tokens)

    def nodes(self):
        out, todo = [], list(self.root.children.values())
        while todo:
            x = todo.pop(0)
            out.append(x)
            todo.extend(x.children.values())
        return out


def usable_prefix(hit, interval):
    # 💡 混合模型：SSM 层的状态只在每 interval 个 token 存一份，命中的前缀只能用到最近的那一份
    return hit // interval * interval  # @hl:ckpt
# @endregion
