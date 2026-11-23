from graphviz import Digraph
from deep_build.tensor import Tensor




def build_graph(data, operation):
    requires_grad = any(c.requires_grad for c in operation.children) and GradState.enabled
    out = Tensor(
        data,
        _op=operation if requires_grad else None,
        requires_grad=requires_grad
    )

    return out

def backward(tensor, grad=None):
    if tensor.shape() != ():
        raise RuntimeError("backward() can only be called on scalar tensors.")

    tensor.grad = Tensor(1.0) if grad is None else grad

    visited = set()
    topo_order = []
    stack = [(tensor, False)]

    while stack:
        node, expanded = stack.pop()

        if id(node) in visited:
            continue

        if expanded:
            visited.add(id(node))
            topo_order.append(node)

        else:
            stack.append((node, True))

            if node._op is not None:
                for ch in reversed(node._op.children):
                    if id(ch) not in visited:
                        stack.append((ch, False))

    for node in reversed(topo_order):
        if node._op is not None:
            node._backward()

def visualize(tensor):
    dot = Digraph(
        format="png",
        graph_attr={"rankdir": "TB"},
        node_attr={"fontname": "Helvetica"},
        edge_attr={"fontname": "Helvetica"}
    )

    nodes = {}
    edges = set()

    # Trace computational graph
    def trace(node):
        node_id = id(node)

        if node_id in nodes:
            return

        nodes[node_id] = node

        if node._op is not None:
            for child in node._op.children:
                edges.add((id(child), node_id))
                trace(child)

    trace(tensor)

    # Draw Tensor nodes
    for node_id, node in nodes.items():

        grad = node.grad.data if node.grad is not None else None

        label = (
            f"{node.shape()}"
        )

        if node.requires_grad:
            fillcolor = "black"
            fontcolor = "white"
        else:
            fillcolor = "white"
            fontcolor = "black"

        dot.node(
            str(node_id),
            label=label,
            shape="record",
            style="filled",
            fillcolor=fillcolor,
            fontcolor=fontcolor,
            color="black",
            penwidth="1.5"
        )

        # Draw operation node associated with this Tensor
        if node._op is not None:
            op_id = id(node._op)

            dot.node(
                str(op_id),
                label=str(node._op),
                shape="ellipse",
                style="filled",
                fillcolor="lightyellow",
                fontcolor="black",
                color="black"
            )

            # Operation -> output Tensor
            dot.edge(str(op_id), str(node_id))

    # Connect input Tensors -> Operations
    for child_id, output_id in edges:
        op_id = id(nodes[output_id]._op)

        dot.edge(
            str(child_id),
            str(op_id)
        )

    return dot


class GradState:
    enabled = True

class no_grad:
    def __enter__(self):
        self.prev = GradState.enabled
        GradState.enabled = False
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        GradState.enabled = self.prev
        return False
