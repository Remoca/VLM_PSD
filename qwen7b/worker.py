"""Run only the layers stored on this Jetson. KV cache stays with each layer."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from PIL import Image
from safetensors import safe_open
from torch import nn
from transformers import AutoProcessor, DynamicCache, Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLDecoderLayer,
    Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLRotaryEmbedding, Qwen2RMSNorm,
)
from fetch_stage import REV,RANGES,FOUR_DEVICE_RANGES
from protocol import send,receive

def build(rank, config, shift=False, four=False, forward_one=False):
    start,end=RANGES[rank]
    manifest=json.loads(Path("weights/stage.json").read_text())
    direct = manifest.get("layout") == "4-9-9-6"
    if direct:
        if not (four and forward_one):
            raise ValueError("This checkpoint uses the four-device 4/9/9/6 layout")
        start,end = FOUR_DEVICE_RANGES[rank]
    if (manifest["rank"],manifest["revision"],manifest["layers"])!=(rank,REV,[start,end]):
        raise RuntimeError("Incorrect shard manifest")
    paths = sorted(Path("weights").glob("*.safetensors"))
    if four and not direct:
        from shift_layer import FOUR_RANGES, extra_layers
        start, end = FOUR_RANGES[rank]
        if rank < 4:
            paths.append(Path("shifted_weights") / f"layer-{RANGES[rank][1]}.safetensors")
        paths.extend(Path("four_weights") / f"layer-{i}.safetensors" for i in extra_layers(rank))
        if forward_one:
            if rank != 4:
                paths.append(Path("forward_one_weights") / f"layer-{end}.safetensors")
                end += 1
            if rank != 0:
                start += 1
    elif shift and not direct:
        from shift_layer import SHIFTED_RANGES
        start, end = SHIFTED_RANGES[rank]
        if rank < 4:
            paths.append(Path("shifted_weights") / f"layer-{end-1}.safetensors")
    with init_empty_weights(include_buffers=False):
        net=nn.Module()
        net.model=nn.Module()
        net.model.layers=nn.ModuleDict({str(i):Qwen2_5_VLDecoderLayer(config,i-start) for i in range(start,end)})
        if rank==0:
            net.visual=Qwen2_5_VisionTransformerPretrainedModel(config.vision_config)
            net.model.embed_tokens=nn.Embedding(config.vocab_size,config.hidden_size)
        if rank==4:
            net.model.norm=Qwen2RMSNorm(config.hidden_size,eps=config.rms_norm_eps)
            net.lm_head=nn.Linear(config.hidden_size,config.vocab_size,bias=False)
    needed=set(net.state_dict())
    if not (shift or four) and needed!=set(manifest["tensors"]):
        raise RuntimeError(f"Checkpoint parameter mismatch: {needed ^ set(manifest['tensors'])}")
    for f in paths:
        with safe_open(f,framework="pt",device="cpu") as tensors:
            for name in tensors.keys():
                if (shift or four) and name.startswith("model.layers."):
                    if not start <= int(name.split(".")[2]) < end:
                        continue
                needed.remove(name)
                set_module_tensor_to_device(net,name,"cuda",value=tensors.get_tensor(name),dtype=torch.float16)
    if needed:
        raise RuntimeError(f"Missing tensors: {needed}")
    if shift or four:
        state = net.state_dict()
        manifest = dict(manifest, layers=[start, end], tensors=sorted(state),
                        bytes=sum(t.numel() * t.element_size() for t in state.values()))
    return net.cuda().eval(),manifest

def embed(net, proc, cfg, message):
    paths=sorted(Path("../views").glob("*.jpg"))
    order=message["order"]
    content=[]
    for i in range(len(order)):
        content.extend([{"type":"text","text":f"Robot {i+1} camera: "},{"type":"image"}])
    content.append({"type":"text","text":message["prompt"]})
    chat=proc.apply_chat_template([{"role":"user","content":content}],add_generation_prompt=True,tokenize=False)
    batch=proc(text=[chat],images=[Image.open(paths[j]).convert("RGB") for j in order],
               return_tensors="pt").to("cuda")
    ids=batch.input_ids
    positions,delta=Qwen2_5_VLForConditionalGeneration.get_rope_index(
        SimpleNamespace(config=cfg),ids,image_grid_thw=batch.image_grid_thw,attention_mask=batch.attention_mask)
    x=net.model.embed_tokens(ids)
    features=net.visual(batch.pixel_values.half(),grid_thw=batch.image_grid_thw)
    mask=ids==cfg.image_token_id
    assert mask.sum().item()==features.shape[0]
    x[mask]=features
    return x,positions,int(delta.item())

def run_layers(layers,rope,cache,x,pos,mask=None):
    offset=cache.get_seq_length()
    cache_pos=torch.arange(offset,offset+x.shape[1],device="cuda")
    rotary=rope(x,pos)
    if mask is None and offset and x.shape[1] > 1:
        keys = torch.arange(offset + x.shape[1], device=x.device)
        mask = (keys[None, :] <= cache_pos[:, None])[None, None, :, :]
    for layer in layers:
        x=layer(x,attention_mask=mask,position_ids=pos,past_key_value=cache,use_cache=True,
                cache_position=cache_pos,position_embeddings=rotary)[0]
    return x

@torch.inference_mode()
def main(rank):
    torch.set_num_threads(2)
    cfg=Qwen2_5_VLConfig.from_pretrained("weights",local_files_only=True)
    cfg._attn_implementation="sdpa"
    cfg.vision_config._attn_implementation="sdpa"
    net,manifest=build(rank,cfg)
    rope=Qwen2_5_VLRotaryEmbedding(cfg,device="cuda")
    proc=AutoProcessor.from_pretrained("weights", min_pixels=28*28*32,max_pixels=28*28*128,
                                       local_files_only=True,use_fast=False) if rank==0 else None
    output=sys.stdout.buffer
    send(output,dict(rank=rank,layers=RANGES[rank],revision=REV,weight_bytes=manifest["bytes"],
                     tensors=len(manifest["tensors"]),allocated_bytes=torch.cuda.memory_allocated()))
    cache=DynamicCache()
    while True:
        try:
            msg,raw=receive(sys.stdin.buffer)
        except EOFError:
            return
        if msg["op"]=="text":
            send(output,{"text":proc.decode(msg["ids"],skip_special_tokens=True)})
            continue
        if msg["op"]=="prefill":
            cache=DynamicCache()
        offset=cache.get_seq_length()
        if rank==0:
            if msg["op"]=="prefill":
                x,pos,delta=embed(net,proc,cfg,msg)
            else:
                x=net.model.embed_tokens(torch.tensor([[msg["token"]]],device="cuda"))
                pos=torch.full((3,1,1),offset+delta,device="cuda",dtype=torch.long)
        else:
            pos=torch.tensor(msg["pos"],device="cuda")
            x=torch.from_numpy(np.frombuffer(raw,dtype=np.float16).copy()).reshape(1,pos.shape[-1],cfg.hidden_size).cuda()
        torch.cuda.synchronize()
        stage_begin=time.monotonic()
        x=run_layers(net.model.layers.values(),rope,cache,x,pos)
        if rank==4:
            logits=net.lm_head(net.model.norm(x[:,-1]))
            if not logits.isfinite().all().item():
                raise FloatingPointError("Nonfinite logits")
            token=int(logits.argmax().item())
            send(output,dict(token=token,context=cache.get_seq_length(),stage_s=time.monotonic()-stage_begin))
        else:
            torch.cuda.synchronize()
            send(output,dict(op=msg["op"],pos=pos.tolist(),stage_s=time.monotonic()-stage_begin),x.contiguous().cpu().numpy().tobytes())
if __name__=="__main__":
    main(int(sys.argv[1]))
