"""PLLAMA fixed-block streaming, ordered shard queues and epoch rollback for EAGLE-2."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import threading

from tree_controller import propose, propose_chain


@dataclass
class Block:
    seq: int
    base: int
    nodes: list
    continuation: list
    future: object


def continuation(nodes):
    """Use the best-scoring deepest retained leaf for the next in-flight block."""
    i = max(range(1,len(nodes)), key=lambda i:(nodes[i].depth,nodes[i].score,-i))
    path = []
    while i >= 0:
        path.append(i)
        i = nodes[i].parent
    return path[::-1]


def advance_stage(cluster, rank, packet, cancel, timing):
    if hasattr(packet, "result"):
        packet = packet.result()
    if packet is None or cancel.is_set():
        return None
    return cluster.call(rank, *packet, timing=timing)


def verify(block, predictions, ids, limit, next_token=None):
    children = {(n.parent,n.token):i for i,n in enumerate(block.nodes) if i}
    path = []
    accepted = 0
    current = 0
    while True:
        path.append(current)
        token = predictions[current]
        ids.append(token)
        child = children.get((current,token))
        accepted += child is not None
        if token in {151643,151645} or len(ids) == limit:
            return path, accepted, "finished"
        if child is None:
            return path, accepted, "correct"
        if child == block.continuation[-1]:
            if next_token is not None and predictions[child] != next_token:
                path.append(child)
                ids.append(predictions[child])
                finished = ids[-1] in {151643,151645} or len(ids) == limit
                return path, accepted, "finished" if finished else "correct"
            return path, accepted, "advance"
        current = child


def overlap_seconds(draft, verify):
    # Union across target shards to count each overlapping wall-clock interval once.
    spans = sorted(verify)
    merged = []
    for start,end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1],end)
        else:
            merged.append([start,end])
    return sum(max(0,min(b,y)-max(a,x)) for a,b in draft for x,y in merged)


def decode_pipeline(cluster, ids, context, limit, rounds, chain, queue_limit=5, *, steps=4, width=6, budget=24):
    stats = dict(submitted=0, discarded=0, corrections=0, max_outstanding=0)
    proposal = propose_chain if chain else propose
    _,hidden = cluster.call(cluster.draft_rank,dict(op="draft_init",tokens=ids[-1:]),cluster.draft_features(None))
    epoch_base = context
    target_times = []
    with ExitStack() as stack:
        stages = [stack.enter_context(ThreadPoolExecutor(1)) for _ in cluster.ranks]
        epoch = 0
        while ids[-1] not in {151643,151645} and len(ids) < limit:
            stop = threading.Event()
            pending = deque()
            confirmed_features = []
            epoch_start = len(ids)
            previous = None
            seq = 0
            while True:
                if pending and (pending[0].future.done() or len(pending) >= queue_limit):
                    block = pending.popleft()
                    response,_ = block.future.result()
                    next_token = pending[0].nodes[1].token if chain and pending else None
                    path,accepted,action = verify(block,response["tokens"],ids,limit,next_token)
                    confirmed_features.append((block.seq,path))
                    rounds.append(dict(epoch=epoch,seq=block.seq,nodes=len(block.nodes),
                                       accepted=accepted,emitted=len(path),action=action))
                    if action == "advance":
                        continue
                    stop.set()
                    stats["discarded"] += len(pending)
                    for stale in pending:
                        stale.future.result()
                    if action == "finished":
                        break
                    stats["corrections"] += 1
                    finish = dict(op="pipe_finish",epoch=epoch,seq=block.seq,path=path,features=confirmed_features)
                    restored = list(cluster.pool.map(lambda r:cluster.call(r,finish),cluster.ranks))
                    tokens = ids[epoch_start:]
                    _,hidden = cluster.call(cluster.draft_rank,dict(op="draft_commit",tokens=tokens,path=list(range(len(tokens))),
                                                   epoch_base=epoch_base),restored[-1][1])
                    epoch_base += len(tokens)
                    break

                roll = None
                if previous is None:
                    seed,base = ids[-1],epoch_base
                    parents = previous_base = None
                else:
                    route = previous.continuation
                    guesses = [previous.nodes[i].token for i in route[1:]]
                    if cluster.draft_last:
                        roll = guesses
                    else:
                        _,hidden = cluster.call(0,dict(op="draft_roll",tokens=guesses,chain=chain))
                    seed,base = guesses[-1], previous.base+len(guesses)
                    parents,previous_base = route[:-1],previous.base
                def stale():
                    if not pending or not pending[0].future.done():
                        return False
                    block = pending[0]
                    response,_ = block.future.result()
                    _,_,action = verify(block,response["tokens"],list(ids),limit)
                    return action != "advance"

                nodes = (proposal(cluster,seed,hidden,steps=steps,cancelled=stale,roll=roll) if chain
                         else proposal(cluster,seed,hidden,width=width,steps=steps,budget=budget))
                if nodes is None:
                    stats["aborted_drafts"] = stats.get("aborted_drafts",0) + 1
                    continue
                message = dict(op="block" if chain else "tree",base=base,epoch=epoch,seq=seq,
                               tokens=[n.token for n in nodes])
                if not chain:
                    message.update(parents=[n.parent for n in nodes],depths=[n.depth for n in nodes],
                                   previous_path=parents,previous_base=previous_base)
                packet = (message,b"")
                for rank,stage in zip(cluster.ranks,stages):
                    packet = stage.submit(advance_stage,cluster,rank,packet,stop,target_times)
                previous = Block(seq,base,nodes,continuation(nodes),packet)
                pending.append(previous)
                seq += 1
                stats["submitted"] += 1
                stats["max_outstanding"] = max(stats["max_outstanding"],len(pending))
            epoch += 1
    stats["draft_verify_overlap_s"] = overlap_seconds(cluster.draft_rpc_times,target_times)
    stats["draft_rpc_count"] = len(cluster.draft_rpc_times)
    stats["draft_rpc_s"] = sum(end-start for start,end in cluster.draft_rpc_times)
    return stats
