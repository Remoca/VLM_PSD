"""Cloudriver EAGLE-2 draft: post-norm target features, 1-D RoPE, full target head."""
from pathlib import Path

import torch
from torch import nn
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaMLP, LlamaRMSNorm, LlamaRotaryEmbedding

from tree_worker import Eagle, tensor_from


class Draft2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size)
        block = nn.Module()
        block.self_attn = LlamaAttention(cfg, layer_idx=0)
        block.post_attention_layernorm = LlamaRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        block.mlp = LlamaMLP(cfg)
        self.layers = nn.ModuleList([block])
        self.rope = LlamaRotaryEmbedding(config=cfg)

    def advance(self, embeds, hidden, pos, cache, attention_mask=None):
        block = self.layers[0]
        fused = self.fc(torch.cat((embeds, hidden), dim=-1))
        attn, _ = block.self_attn(fused, attention_mask=attention_mask, past_key_value=cache,
                                  position_embeddings=self.rope(fused, pos[0]))
        residual = fused + attn
        return residual + block.mlp(block.post_attention_layernorm(residual))


class DiskEmbedding(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.source = weight

    def forward(self, ids):
        return self.source[ids.cpu()].to(device=ids.device, dtype=torch.float16)


class Eagle2(Eagle):
    full_vocab = True

    def __init__(self, rank, net, target_cfg, draft_last=False):
        self.width = target_cfg.hidden_size
        self.draft_last = draft_last
        if rank == 4:
            self.target_head = net.lm_head
            self.norm = nn.Identity()
        if rank != (4 if draft_last else 0):
            return
        folder = Path("eagle2_local" if draft_last else "eagle2")
        cfg = LlamaConfig.from_pretrained(folder, local_files_only=True)
        assert cfg.num_hidden_layers == 1 and (cfg.hidden_size,cfg.vocab_size)==(self.width,target_cfg.vocab_size)
        cfg._attn_implementation = "sdpa"
        with init_empty_weights(include_buffers=False):
            core = Draft2(cfg)
        with safe_open(str(folder/"model.safetensors"),framework="pt") as f:
            names = set(core.state_dict())
            assert names == set(f.keys())-{"weight","embed_tokens.weight"}
            for name in sorted(names):
                set_module_tensor_to_device(core,name,"cuda",value=f.get_tensor(name),dtype=torch.float16)
            self.core = core.cuda().eval()
            src = f.get_tensor("embed_tokens.weight")
            if draft_last:
                assert src.shape == (cfg.vocab_size, self.width) and src.dtype == torch.float16
                core.embed_tokens = nn.Embedding.from_pretrained(src.cuda())
                self.shared_embedding = False
                return
            shared = net.model.embed_tokens
            assert src.shape == shared.weight.shape
            self.shared_embedding = all(torch.equal(src[i:i+256].half(),shared.weight[i:i+256].cpu())
                                        for i in range(0,len(src),256))
            core.embed_tokens = shared if self.shared_embedding else DiskEmbedding(src)

    def draft_features(self, path, raw):
        if self.draft_last:
            return self.aux if path is None else self.aux[:,path]
        return tensor_from(raw,self.width)

    def draft_positions(self, path, count):
        offset = 0 if path is None else self.base
        return torch.arange(offset,offset+count,device="cuda").view(1,1,-1)

    def dispatch(self, op, msg, raw):
        if self.draft_last and op == "draft_init":
            self.prompt_x = tensor_from(raw, self.width)
        if op == "draft_local_chain":
            if msg.get("roll"):
                self.dispatch("draft_roll",dict(op="draft_roll",tokens=msg["roll"],chain=True),b"")
            tokens = []
            for depth in range(1, msg["steps"]+1):
                token = self.target_head(self.frontier).argmax(-1)
                tokens.append(token)
                if depth < msg["steps"]:
                    self.frontier = self.core.advance(self.core.embed_tokens(token), self.frontier,
                                                      self.last_pos+depth, self.cache)
            return {"tokens": torch.cat(tokens,dim=1)[0].tolist()}, b""
        if msg["op"] == "draft_roll":
            # Continue a still-unverified branch using the draft's own recurrence.
            # Replay from the block root so tree siblings never enter the chain KV.
            from tree_worker import encode_tensor
            tokens = msg["tokens"]
            if msg.get("chain"):
                assert self.cache.get_seq_length() == self.base + len(tokens) - 1
                hidden = self.frontier
                start = len(tokens) - 1
            else:
                self.cache.crop(self.base)
                hidden = self.block_root
                start = 0
            for depth, token in enumerate(tokens[start:], start+1):
                ids = torch.tensor([[token]], device="cuda")
                hidden = self.core.advance(self.core.embed_tokens(ids), hidden, self.last_pos+depth, self.cache)
            self.last_pos = self.last_pos + len(msg["tokens"])
            self.base = self.cache.get_seq_length()
            self.frontier = self.block_root = hidden
            return {}, b"" if self.draft_last else encode_tensor(hidden)
        if msg["op"] == "draft_commit" and "epoch_base" in msg:
            self.base = msg["epoch_base"]
        out = super().dispatch(op, msg, raw)
        if msg["op"] in {"draft_init", "draft_commit"}:
            self.block_root = self.frontier
        return out
