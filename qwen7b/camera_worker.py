"""Paired input-path benchmark. Run through camera_compare.py."""
import io
import hashlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
from transformers import AutoProcessor, DynamicCache, Qwen2VLImageProcessor
from worker import (build, run_layers, Qwen2_5_VLConfig, Qwen2_5_VLRotaryEmbedding,
                    Qwen2_5_VisionTransformerPretrainedModel,Qwen2_5_VLForConditionalGeneration)
from protocol import send,receive

def extra_vision(cfg, stream_blocks=False):
    with init_empty_weights(include_buffers=False):
        visual=Qwen2_5_VisionTransformerPretrainedModel(cfg.vision_config)
    needed=set(visual.state_dict())
    streamed = {}
    for path in sorted(Path("camera_weights").glob("*.safetensors")):
        with safe_open(path,framework="pt") as file:
            for key in file.keys():
                name=key.removeprefix("visual.")
                needed.remove(name)
                if stream_blocks and name.startswith("blocks."):
                    _, index, parameter = name.split(".", 2)
                    streamed.setdefault(int(index), []).append((path, key, parameter))
                    continue
                set_module_tensor_to_device(visual,name,"cuda",value=file.get_tensor(key),dtype=torch.float16)
    assert not needed
    if stream_blocks:
        def load_weights(module, inputs):
            for path, key, parameter in module.checkpoint_parameters:
                with safe_open(path, framework="pt") as file:
                    set_module_tensor_to_device(module, parameter, "cuda", value=file.get_tensor(key), dtype=torch.float16)

        def release_weights(module, inputs, output):
            for _, _, parameter in module.checkpoint_parameters:
                set_module_tensor_to_device(module, parameter, "meta")

        for index, weights in streamed.items():
            block = visual.blocks[index]
            block.checkpoint_parameters = weights
            block.register_forward_pre_hook(load_weights)
            block.register_forward_hook(release_weights)
        for name, value in visual.named_buffers():
            set_module_tensor_to_device(visual, name, "cuda", value=value)
        return visual.eval()
    return visual.cuda().eval()

def encode(visual,image_processor,jpegs):
    images=[Image.open(io.BytesIO(jpeg)).convert("RGB") for jpeg in jpegs]
    inp=image_processor(images=images,return_tensors="pt").to("cuda")
    feat=visual(inp.pixel_values.half(),grid_thw=inp.image_grid_thw)
    return feat,inp.image_grid_thw.tolist()

def joint_input(proc, net, cfg, grids, feature, indices):
    content=[]
    for i in range(len(grids)):
        content.extend([{"type":"text","text":f"Robot {i+1} camera: "},{"type":"image"}])
    content.append({"type":"text","text":"For each robot in order, name one visible object and give one next observation task. Write one numbered line per robot."})
    chat=proc.apply_chat_template([dict(role="user",content=content)],add_generation_prompt=True,tokenize=False)
    parts=chat.split(proc.image_token)
    assert len(parts)==len(grids)+1
    lengths=[int(np.prod(g))//4 for g in grids]
    chat=parts[0]+''.join(proc.image_token*n+part for n,part in zip(lengths,parts[1:]))
    ids=proc.tokenizer(chat,return_tensors="pt").input_ids.cuda()
    pos,delta=Qwen2_5_VLForConditionalGeneration.get_rope_index(SimpleNamespace(config=cfg),ids,image_grid_thw=torch.tensor(grids,device="cuda"))
    mask=ids[0]==cfg.image_token_id
    slots=torch.where(mask)[0]
    keep=~mask
    offset=0
    for length,picks in zip(lengths,indices):
        keep[slots[offset+torch.tensor(picks,device="cuda")]]=True
        offset+=length
    assert offset==slots.numel()
    delta=int(delta.item())+ids.numel()-int(keep.sum().item())
    ids=ids[:,keep]
    x=net.model.embed_tokens(ids)
    x[ids==cfg.image_token_id]=feature
    return x,pos[:,:,keep],delta

def unpack(raw,sizes):
    out=[];offset=0
    for n in sizes:
        out.append(raw[offset:offset+n]);offset+=n
    assert offset==len(raw)
    return out

@torch.inference_mode()
def main(rank, shift=False, eagle_enabled=False, four=False, central_only=False, eagle2=False, one_view_per_board=False, draft_last=False, forward_one=False):
    torch.set_num_threads(2)
    cfg=Qwen2_5_VLConfig.from_pretrained("weights",local_files_only=True)
    cfg._attn_implementation=cfg.vision_config._attn_implementation="sdpa"
    net,manifest=build(rank,cfg,shift=shift,four=four,forward_one=forward_one)
    rope=Qwen2_5_VLRotaryEmbedding(cfg,device="cuda")
    if rank==0:
        visual=net.visual
        proc=AutoProcessor.from_pretrained("weights",min_pixels=28*28*32,max_pixels=28*28*128,use_fast=False)
        processor=proc.image_processor
    elif not central_only:
        visual=extra_vision(cfg, stream_blocks=four)
        processor=Qwen2VLImageProcessor.from_pretrained("camera_weights",min_pixels=28*28*32,max_pixels=28*28*128)
    paths=sorted(Path('../views').glob('*.jpg'))
    if one_view_per_board and not paths:
        # The controller supplies each camera's JPEG via set_views before inference.
        jpeg=b""
    else:
        jpeg=paths[3 if one_view_per_board and rank==4 else rank].read_bytes()
    camera_images = [jpeg]
    if four and rank==2 and not one_view_per_board:
        camera_images.append(paths[3].read_bytes())
    if eagle_enabled:
        from tree_worker import Eagle, compact, tree_mask
        if eagle2:
            from eagle2_worker import Eagle2
            eagle = Eagle2(rank, net, cfg, draft_last=draft_last)
        else:
            eagle = Eagle(rank, net, cfg)
    out=sys.stdout.buffer
    send(out,dict(rank=rank,layers=manifest["layers"],vision=(rank==0 or not central_only),
                  loaded_cuda_bytes=torch.cuda.memory_allocated(),shared_draft_embedding=getattr(eagle,"shared_embedding",None) if eagle_enabled else None))
    capture = None
    pipe_blocks = {}
    while True:
        try: msg,raw=receive(sys.stdin.buffer)
        except EOFError:return
        op=msg["op"]
        if op=="set_views":
            assert len(msg["sizes"]) == len(camera_images)
            camera_images = unpack(raw,msg["sizes"])
            jpeg = camera_images[0]
            send(out, dict(sha256=[hashlib.sha256(im).hexdigest() for im in camera_images]))
            continue
        if op=="jpeg_group":
            send(out,dict(sizes=[len(p) for p in camera_images]),b"".join(camera_images));continue
        if op=="memory_peak":
            send(out,dict(peak_cuda_bytes=torch.cuda.max_memory_allocated()));continue
        if op=="draft_prompt":
            send(out,{},eagle.prompt_x.contiguous().cpu().numpy().tobytes());continue
        if op in {"aux","logprobs","draft_init","draft_commit","draft_expand","draft_step","draft_argmax","draft_roll","draft_local_chain"}:
            meta, payload = eagle.dispatch(op,msg,raw)
            send(out,meta,payload);continue
        if op == "pipe_finish":
            # Every later in-flight block shares the prefix preceding this block.
            # Its chosen tree branch may differ, so restore the accepted slots.
            block_key = (msg["epoch"], msg["seq"])
            base, suffix, _ = pipe_blocks[block_key]
            path = msg["path"]
            if suffix is None:
                assert path == list(range(len(path)))
                cache.crop(base + len(path))
            else:
                cache.crop(base)
                for layer, (keys, values) in enumerate(suffix):
                    cache.update(keys[:,:,path,:], values[:,:,path,:], layer)
            assert cache.get_seq_length() == base + len(path)
            selected = b""
            if rank == 4:
                features = [pipe_blocks[(msg["epoch"], seq)][2][:,slots]
                            for seq,slots in msg["features"]]
                confirmed = torch.cat(features, dim=1)
                if draft_last:
                    eagle.aux = confirmed
                else:
                    selected = confirmed.contiguous().cpu().numpy().tobytes()
            pipe_blocks.clear()
            send(out, {}, selected);continue
        if op=="arm_capture":
            capture = {}
            output_dir = Path("e3bench")
            output_dir.mkdir(exist_ok=True)
            tap = {0: 1, 2: 13, 4: 24}.get(rank)
            if tap is not None:
                def record(layer, inputs, output):
                    capture["hidden"] = output[0].detach()
                hook = net.model.layers[str(tap)].register_forward_hook(record)
            send(out,{});continue
        if op=="crop":
            cache.crop(msg["length"])
            assert cache.get_seq_length()==msg["length"]
            send(out,{});continue
        if op=="jpeg":
            send(out,{},jpeg if rank else b"");continue
        if op=="encode":
            feat,grids=encode(visual,processor,[camera_images[msg.get("image_index",0)]])
            count=len(feat)
            # Systematic sampling over the original raster order, with original M-RoPE coordinates.
            inds=(np.arange(count) if not msg["keep"] else np.linspace(0,count-1,min(msg["keep"],count)).round().astype(int)).tolist()
            feat=feat[inds]
            torch.cuda.synchronize()
            send(out,dict(grid=grids[0],indices=inds),feat.cpu().numpy().tobytes() if rank else b"")
            continue
        if op=="assemble":
            if msg["mode"] in {"central", "central_serial"}:
                images = [jpeg] + unpack(raw, msg["sizes"])
                if msg["mode"] == "central_serial":
                    encoded = [encode(visual, processor, [image]) for image in images]
                    features = torch.cat([f for f, _ in encoded])
                    grids = [grid[0] for _, grid in encoded]
                else:
                    features, grids = encode(visual, processor, images)
                indices=[list(range(int(np.prod(g))//4)) for g in grids]
            else:
                grids=msg["grids"];indices=msg["indices"]
                incoming=torch.from_numpy(np.frombuffer(raw,dtype=np.float16).copy()).reshape(-1,cfg.hidden_size).cuda()
                features=torch.cat([feat,incoming])
            x,pos,delta=joint_input(proc,net,cfg,grids,features,indices)
            if eagle_enabled:
                eagle.prompt_x = x
            torch.cuda.synchronize()
            send(out,dict(context=x.shape[1],view_count=len(grids)));continue
        if op=="text":
            send(out,dict(text=proc.decode(msg["ids"],skip_special_tokens=True)));continue
        if op=="prefill":
            cache=DynamicCache()
            pipe_blocks.clear()
        mask = None
        if op=="block" and "base" in msg:
            cache.crop(msg["base"])
            assert cache.get_seq_length() == msg["base"]
        if op=="tree":
            if msg["previous_path"] is not None:
                compact(cache,msg["previous_base"],msg["previous_path"])
            assert cache.get_seq_length() == msg["base"]
            mask = tree_mask(msg["base"],msg["parents"],len(msg["parents"]))
        if rank:
            pos=torch.tensor(msg["pos"],device="cuda")
            x=torch.from_numpy(np.frombuffer(raw,dtype=np.float16).copy()).reshape(1,pos.shape[-1],cfg.hidden_size).cuda()
        elif op in {"decode","block","tree"}:
            token_ids = [msg["token"]] if op=="decode" else msg["tokens"]
            x=net.model.embed_tokens(torch.tensor([token_ids],device="cuda"))
            pos=(torch.arange(len(token_ids), device="cuda")+cache.get_seq_length()+delta).view(1,1,-1).expand(3,1,-1)
            if op=="tree":
                pos=(torch.tensor(msg["depths"],device="cuda")+cache.get_seq_length()+delta).view(1,1,-1).expand(3,1,-1)
        if eagle_enabled and rank==0:
            eagle.target_pos = pos
        if op=="prefill" and rank==0 and capture is not None:
            torch.save(dict(inputs=x.cpu(),positions=pos.cpu(),delta=delta),output_dir/"prompt.pt")
        torch.cuda.synchronize()
        begin=time.perf_counter()
        x=run_layers(net.model.layers.values(),rope,cache,x,pos,mask)
        pipe_key = (msg["epoch"],msg["seq"]) if "epoch" in msg else None
        if pipe_key is not None:
            base = msg["base"]
            suffix = None if op == "block" else [
                (key[:,:,base:,:].clone(), value[:,:,base:,:].clone())
                for key,value in zip(cache.key_cache,cache.value_cache)]
            pipe_blocks[pipe_key] = (base,suffix,None)
        if op=="prefill" and capture is not None:
            if tap is not None:
                hook.remove()
                torch.save(capture["hidden"].cpu(),output_dir/f"layer{tap}.pt")
            capture = None
        if rank==4:
            if eagle2:
                x = net.model.norm(x)
                eagle.aux = x
                if pipe_key is not None:
                    pipe_blocks[pipe_key] = (base,suffix,x)
            if op in {"block","tree"}:
                logits=net.lm_head(x if eagle2 else net.model.norm(x))
                assert torch.isfinite(logits).all()
                send(out,dict(tokens=logits.argmax(-1)[0].tolist(),compute=time.perf_counter()-begin))
                continue
            logits=net.lm_head(x[:,-1] if eagle2 else net.model.norm(x[:,-1]))
            assert torch.isfinite(logits).all()
            token=int(logits.argmax().item())
            send(out,dict(token=token,compute=time.perf_counter()-begin))
        else:
            torch.cuda.synchronize()
            meta = dict(msg) if op=="tree" or pipe_key is not None else {}
            if op=="block" and "base" in msg:
                meta["base"] = msg["base"]
            meta.update(op=op,pos=pos.tolist(),compute=time.perf_counter()-begin)
            send(out,meta,x.contiguous().cpu().numpy().tobytes())
if __name__=="__main__":main(int(sys.argv[1]), shift="--shift" in sys.argv[2:], eagle_enabled="--eagle" in sys.argv[2:],
                             four=bool({"--four","--four-distributed"}.intersection(sys.argv[2:])), central_only="--central-only" in sys.argv[2:] or "--four" in sys.argv[2:],
                             eagle2="--eagle2" in sys.argv[2:], one_view_per_board="--one-view-per-board" in sys.argv[2:],
                             draft_last="--draft-last" in sys.argv[2:], forward_one="--forward-one" in sys.argv[2:])
