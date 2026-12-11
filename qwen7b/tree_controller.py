"""Greedy, lossless tree verification using standard full-feature EAGLE-3."""
from dataclasses import dataclass
import time


@dataclass
class Node:
    parent: int
    token: int
    score: float
    depth: int


def propose(cluster, seed, hidden, width=6, steps=4, budget=24):
    nodes = [Node(-1,seed,0.0,0)]
    frontier = [0]
    slots = {0:-1}
    parents = []
    for depth in range(1,steps+1):
        head, _ = cluster.call(4, {"op":"logprobs", "width":width}, hidden)
        children = []
        for row, parent in enumerate(frontier):
            for tok, score in zip(head["ids"][row], head["scores"][row]):
                children.append((len(nodes),row))
                nodes.append(Node(parent,tok,nodes[parent].score+score,depth))
        if depth < steps:
            selected = sorted(children,key=lambda item:(-nodes[item[0]].score,item[0]))[:width]
            frontier = [child for child,_ in selected]
            for child in frontier:
                slots[child] = len(parents)
                parents.append(slots[nodes[child].parent])
            _, hidden = cluster.call(0,dict(op="draft_expand",tokens=[nodes[i].token for i in frontier],
                                             source=[row for _,row in selected],depth=depth,parents=parents))
    selected = [0]+sorted(sorted(range(1,len(nodes)),key=lambda i:(-nodes[i].score,i))[:budget-1])
    index = {old:new for new,old in enumerate(selected)}
    return [Node(index.get(nodes[i].parent,-1),nodes[i].token,nodes[i].score,nodes[i].depth) for i in selected]


def propose_chain(cluster, seed, hidden, steps=4, cancelled=None, roll=None):
    nodes = [Node(-1, seed, 0.0, 0)]
    if cluster.draft_last:
        if cancelled and cancelled():
            return None
        result,_ = cluster.call(cluster.draft_rank, dict(op="draft_local_chain",steps=steps,roll=roll))
        return nodes+[Node(i,token,0.0,i+1) for i,token in enumerate(result["tokens"])]
    for depth in range(1, steps+1):
        if cancelled is not None and cancelled():
            return None
        head, _ = cluster.call(4, {"op": "draft_argmax"}, hidden)
        token = head["token"]
        nodes.append(Node(depth-1, token, 0.0, depth))
        if depth < steps:
            if cancelled is not None and cancelled():
                return None
            _, hidden = cluster.call(0, {"op": "draft_step", "token": token, "depth": depth})
    return nodes


def add_lookup_branch(nodes, history, max_match=12, max_tokens=4):
    """Continue the longest repeated output suffix using only committed target IDs."""
    for size in range(min(max_match, len(history)-1), 1, -1):
        suffix = history[-size:]
        for end in range(len(history)-1, size-1, -1):
            if history[end-size:end] != suffix:
                continue
            edges = {(node.parent,node.token): i for i,node in enumerate(nodes) if i}
            parent = 0
            for token in history[end:end+max_tokens]:
                child = edges.get((parent,token))
                if child is None:
                    child = len(nodes)
                    nodes.append(Node(parent,token,0.0,nodes[parent].depth+1))
                parent = child
            return


def decode(cluster, ids, context, limit, rounds, chain=False, lookup=False, *, steps=4, width=6, budget=24):
    eos = {151643,151645}
    if ids[-1] in eos or len(ids)>=limit:
        return
    start = time.perf_counter()
    _,hidden = cluster.call(cluster.draft_rank,dict(op="draft_init",tokens=ids[-1:]),cluster.draft_features(None))
    base = context
    previous_path = None
    previous_base = None
    while True:
        draft_at = time.perf_counter()
        nodes = (propose_chain(cluster,ids[-1],hidden,steps) if chain
                 else propose(cluster,ids[-1],hidden,width=width,steps=steps,budget=budget))
        model_nodes = len(nodes)
        if lookup:
            add_lookup_branch(nodes,ids)
        verify_at = time.perf_counter()
        tokens = [n.token for n in nodes]
        if chain:
            meta,_ = cluster.target("block", tokens=tokens, base=base)
        else:
            meta,_ = cluster.target("tree",tokens=tokens,parents=[n.parent for n in nodes],
                                    depths=[n.depth for n in nodes],base=base,previous_path=previous_path,
                                    previous_base=previous_base)
        verified_at = time.perf_counter()
        children = {(n.parent,n.token):i for i,n in enumerate(nodes) if i}
        path = [0]
        emitted = []
        while True:
            token = meta["tokens"][path[-1]]
            emitted.append(token)
            child = children.get((path[-1],token))
            if child is not None:
                path.append(child)
            if child is None or token in eos or len(ids)+len(emitted)==limit:
                break
        ids.extend(emitted)
        rounds.append(dict(accepted=len(path)-1,emitted=len(emitted),nodes=len(nodes),
                           draft_s=verify_at-draft_at,verify_s=verified_at-verify_at,
                           feature_update_s=draft_at-start))
        if not chain:
            rounds[-1]["verified_depth"] = max(n.depth for n in nodes)
        if lookup:
            rounds[-1].update(lookup_added=len(nodes)-model_nodes,
                              lookup_accepted=sum(i>=model_nodes for i in path))
        if ids[-1] in eos or len(ids)>=limit:
            break
        start = time.perf_counter()
        assert len(emitted)==len(path)
        _,hidden = cluster.call(cluster.draft_rank,dict(op="draft_commit",tokens=emitted,path=path),cluster.draft_features(path))
        previous_base,previous_path = base,path
        base += len(path)
