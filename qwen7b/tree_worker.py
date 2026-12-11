"""Synchronous EAGLE3 on the five-stage target. Each tree position keeps its own ancestry."""
import numpy as np
import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
from transformers import DynamicCache
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2RMSNorm

from eagle_chain_probe import Draft


def encode_tensor(value):
    return value.contiguous().cpu().numpy().tobytes()


def tensor_from(data, width):
    return torch.from_numpy(np.frombuffer(data, dtype=np.float16).copy()).reshape(1, -1, width).cuda()


def tree_mask(base, parents, new_count):
    n = len(parents)
    mask = torch.ones((new_count, base+n), dtype=torch.bool)
    mask[:, base:] = False
    for row, node in enumerate(range(n-new_count, n)):
        while node != -1:
            mask[row, base+node] = True
            parent = parents[node]
            assert -1 <= parent < node
            node = parent
    return mask.cuda()[None,None]


def compact(cache, offset, path):
    slots = torch.tensor(path, device="cuda") + offset
    for keys, values in zip(cache.key_cache, cache.value_cache):
        for item in (keys, values):
            item[..., offset:offset+len(path), :].copy_(item.index_select(-2, slots))
    cache.crop(offset+len(path))
    assert cache.get_seq_length() == offset+len(path)


class Eagle:
    full_vocab = False

    def __init__(self, rank, net, cfg):
        self.width = cfg.hidden_size
        tap = {0:1, 2:13, 4:24}.get(rank)
        if tap is not None:
            net.model.layers[str(tap)].register_forward_hook(self.capture)
        if rank == 0:
            with init_empty_weights(include_buffers=False):
                core = Draft(cfg)
            core.embed_tokens = net.model.embed_tokens
            del core.lm_head, core.norm
            with safe_open("eagle3/core.safetensors", framework="pt") as f:
                assert set(f.keys()) == set(core.state_dict()) - {"embed_tokens.weight"}
                for name in f.keys():
                    set_module_tensor_to_device(core,name,"cuda",value=f.get_tensor(name),dtype=torch.float16)
            self.core = core.cuda().eval()
        if rank == 4:
            self.target_head = net.lm_head
            with safe_open("eagle3/model.safetensors", framework="pt") as f:
                self.head = f.get_tensor("lm_head.weight").to("cuda",dtype=torch.float16)
                self.norm = Qwen2RMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps).cuda().half()
                self.norm.weight.copy_(f.get_tensor("norm.weight"))
                self.vocab = f.get_tensor("d2t").cuda() + torch.arange(len(self.head),device="cuda")

    def capture(self, module, inputs, output):
        self.aux = output[0].detach()

    def draft_features(self, path, raw):
        local = self.aux if path is None else self.aux[:,path]
        count = local.shape[1]
        remote = tensor_from(raw,self.width)
        assert remote.shape[1] == 2*count
        return torch.cat([local, remote[:,:count], remote[:,count:]],dim=-1)

    def draft_positions(self, path, count):
        return self.target_pos if path is None else self.target_pos[:,:,path]

    def dispatch(self, op, msg, raw):
        if op == "aux":
            values = self.aux if msg["path"] is None else self.aux[:,msg["path"]]
            return {}, encode_tensor(values)
        if op in {"logprobs", "draft_argmax"}:
            hidden = tensor_from(raw, self.width)
            full = self.full_vocab or msg.get("head") == "target"
            normalized = self.norm(hidden)
            logits = self.target_head(normalized) if full else torch.nn.functional.linear(normalized, self.head)
            if op == "draft_argmax":
                idx = logits[0,0].argmax()
                return {"token": (idx if full else self.vocab[idx]).item()}, b""
            scores, ids = logits.float().log_softmax(-1).topk(msg["width"])
            target_ids = ids if full else self.vocab[ids]
            return {"ids":target_ids[0].tolist(), "scores":scores[0].tolist()}, b""
        if op in {"draft_init", "draft_commit"}:
            path = msg.get("path")
            aux = self.draft_features(path,raw)
            count = aux.shape[1]
            pos = self.draft_positions(path,count)
            ids = torch.tensor([msg["tokens"]],device="cuda")
            if op == "draft_init":
                self.cache = DynamicCache()
                embeds = torch.cat([self.prompt_x[:,1:],self.core.embed_tokens(ids)],dim=1)
                mask = None
            else:
                self.cache.crop(self.base)
                embeds = self.core.embed_tokens(ids)
                mask = tree_mask(self.base,list(range(-1,count-1)),count)
            assert embeds.shape == (1,count,self.width)
            output = self.core.advance(embeds,aux,pos,self.cache,mask)
            self.base = self.cache.get_seq_length()
            self.last_pos = pos[:,:,-1:]
            self.frontier = output[:,-1:].contiguous()
            if op == "draft_commit" and msg.get("all_hidden"):
                return {}, encode_tensor(output)
        elif op == "draft_step":
            token = torch.tensor([[msg["token"]]], device="cuda")
            self.frontier = self.core.advance(self.core.embed_tokens(token),self.frontier,
                                              self.last_pos+msg["depth"],self.cache)
        elif op == "draft_expand":
            tok = torch.tensor([msg["tokens"]],device="cuda")
            parent_hidden = self.frontier[:,msg["source"]]
            pos = (self.last_pos+msg["depth"]).expand(3,1,tok.shape[1])
            mask = tree_mask(self.base,msg["parents"],tok.shape[1])
            self.frontier = self.core.advance(self.core.embed_tokens(tok),parent_hidden,pos,self.cache,mask)
        else:
            raise ValueError(op)
        return {}, b"" if getattr(self, "draft_last", False) else encode_tensor(self.frontier)
