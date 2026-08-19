from graphviz import Digraph

from engine import Value


def trace(root: Value) -> tuple[set[Value], set[tuple[Value, Value]]]:
    """Collect every Value node and directed dependency edge below root."""
    nodes: set[Value] = set()
    edges: set[tuple[Value, Value]] = set()

    def build(node: Value) -> None:
        if node in nodes:
            return

        nodes.add(node)
        for child in node._prev:
            edges.add((child, node))
            build(child)

    build(root)
    return nodes, edges


def draw_dot(root: Value, format: str = "svg", rankdir: str = "LR") -> Digraph:
    """Build a Graphviz representation of a Value computation graph."""
    assert rankdir in {"LR", "TB"}, "rankdir must be 'LR' or 'TB'"
    nodes, edges = trace(root)
    dot = Digraph(format=format, graph_attr={"rankdir": rankdir})

    for node in nodes:
        node_id = str(id(node))
        label = "{ %s | data %.4f | grad %.4f }" % (node.label, node.data, node.grad)
        dot.node(name=node_id, label=label, shape="record")

        if node._op:
            op_id = node_id + node._op
            dot.node(name=op_id, label=node._op)
            dot.edge(op_id, node_id)

    for source, target in edges:
        dot.edge(str(id(source)), str(id(target)) + target._op)

    return dot
