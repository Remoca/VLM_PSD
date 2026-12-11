"""Measure top-1 EAGLE3 proposals on the real method-C prefix, with warm draft KV."""
import argparse
import json
import time
from pathlib import Path

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
from torch import nn
from transformers import DynamicCache, Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2RMSNorm, Qwen2MLP, Qwen2_5_VLRotaryEmbedding, Qwen2_5_VLSdpaAttention)

class Draft(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        width=cfg.hidden_size
        self.embed_tokens=nn.Embedding(cfg.vocab_size,width)
        self.fc=nn.Linear(3*width,width,bias=False)
        self.norm=Qwen2RMSNorm(width,cfg.rms_norm_eps)
        self.lm_head=nn.Linear(width,32000,bias=False)
        mid=self.midlayer=nn.Module()
        mid.hidden_norm=Qwen2RMSNorm(width,cfg.rms_norm_eps)
        mid.input_layernorm=Qwen2RMSNorm(width,cfg.rms_norm_eps)
        mid.post_attention_layernorm=Qwen2RMSNorm(width,cfg.rms_norm_eps)
        mid.mlp=Qwen2MLP(cfg)
        mid.self_attn=Qwen2_5_VLSdpaAttention(cfg,0)
        for name in ("q_proj","k_proj","v_proj"):
            dim=getattr(mid.self_attn,name).out_features
            setattr(mid.self_attn,name,nn.Linear(2*width,dim,bias=False))
        self.rope=Qwen2_5_VLRotaryEmbedding(cfg)

    def advance(self,embeds,hidden,pos,cache,attention_mask=None):
        mid=self.midlayer
        if hidden.shape[-1]!=embeds.shape[-1]:
            hidden=self.fc(hidden)
        x=torch.cat([mid.input_layernorm(embeds),mid.hidden_norm(hidden)],dim=-1)
        x=hidden+mid.self_attn(x,past_key_value=cache,use_cache=True,attention_mask=attention_mask,
                               position_embeddings=self.rope(hidden,pos))[0]
        return x+mid.mlp(mid.post_attention_layernorm(x))

@torch.inference_mode()
def main(seed):
    torch.set_num_threads(2)
    cfg=Qwen2_5_VLConfig.from_pretrained("weights",local_files_only=True)
    draft_config=json.loads(Path("eagle3/config.json").read_text())
    for key in ["hidden_size","num_key_value_heads","rope_theta","rms_norm_eps","intermediate_size"]:
        assert getattr(cfg,key)==draft_config[key]
    with init_empty_weights(include_buffers=False):
        net=Draft(cfg)
    expected=set(net.state_dict())
    with safe_open("eagle3/model.safetensors",framework="pt") as f:
        assert expected==set(f.keys())-{"d2t","t2d"}
        for name in sorted(expected):
            set_module_tensor_to_device(net,name,"cuda",value=f.get_tensor(name),dtype=torch.float16)
        mapping=f.get_tensor("d2t").cuda()+torch.arange(32000,device="cuda")
    net.cuda().eval()
    path=Path("e3bench")
    def read(name):return torch.load(path/name,map_location="cuda",weights_only=True)
    prefix=read("prompt.pt")
    aux=torch.cat([read(f"layer{i}.pt") for i in [1,13,24]],dim=-1)
    pos=prefix["positions"]
    length=pos.shape[-1]
    seed=torch.tensor([[seed]],device="cuda")
    cache=DynamicCache()
    # Shift target multimodal input embeddings by one; the last position uses the target's first emitted token.
    net.advance(prefix["inputs"][:,1:],aux[:,:-1],pos[:,:,:-1],cache)
    for rep in range(7):
        sizes=[4,5,6]
        for k in sizes[rep%3:]+sizes[:rep%3]:
            cache.crop(length-1)
            tok=seed
            hidden=aux[:,-1:]
            position=pos[:,:,-1:]
            proposed=[]
            torch.cuda.synchronize()
            begin=time.perf_counter()
            for step in range(k):
                hidden=net.advance(net.embed_tokens(tok),hidden,position,cache)
                tok=mapping[net.lm_head(net.norm(hidden)).argmax(-1)]
                proposed.append(tok)
                position=position+1
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-begin
            print(json.dumps(dict(rep=rep,k=k,seconds=elapsed,context=length,proposal=torch.cat(proposed,1)[0].tolist(),
                                  cuda_allocated=torch.cuda.memory_allocated())),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    main(parser.parse_args().seed)
