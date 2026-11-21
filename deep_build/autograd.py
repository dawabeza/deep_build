from graphviz import Digraph

def backward(tensor):
    if tensor.shape() != ():
        raise RuntimeError("backward() can only be called on scalar tensors.")

    visited = set()
    topo_order = []

    def dfs(node):
        if node not in visited:
            visited.add(node)
            if node._op is not None:
                for ch in tensor.children:
                    dfs(ch)
            topo_order.append(node)
    dfs(topo_order)

    for node in reversed(topo_order):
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

