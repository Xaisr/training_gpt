"""Export minigpt checkpoints from Modal volume -> HF-ready safetensors.

Run:  modal run hf/export_ckpt.py
Reads  /data/runs/<run>/best.pt, strips optimizer/RNG, remaps keys to HF
naming, writes model.safetensors + config.json + tokenizer files to
/data/hf_export/<tag>/ on the volume.
"""
import modal

app = modal.App("minigpt-hf-export")
vol = modal.Volume.from_name("gpt-data")
image = modal.Image.debian_slim().pip_install("torch", "safetensors", "numpy")

RUNS = {
    "minigpt-21m-base": "runs/C384_L10_H6_T512_B128_bf16_h100_20261222_084432/best.pt",
    "minigpt-21m-instruct": "runs/sft_C384_L10_H6_20261222_143518/best.pt",
}


@app.function(image=image, volumes={"/data": vol}, timeout=1800)
def export(tag: str, ckpt_path: str):
    import os, json, torch
    from safetensors.torch import save_file

    ck = torch.load("/data/" + ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]

    # remap our module state_dicts -> flat HF-style names
    sd = {}
    for k, v in ck["tok_emb"].items():
        sd[f"tok_emb.{k}"] = v
    for k, v in ck["pos_emb"].items():
        sd[f"pos_emb.{k}"] = v
    for k, v in ck["blocks"].items():
        sd[f"blocks.{k}"] = v
    for k, v in ck["ln_f"].items():
        sd[f"ln_f.{k}"] = v
    for k, v in ck["lm_head"].items():
        sd[f"lm_head.{k}"] = v

    # drop tied duplicate: lm_head.weight IS tok_emb.weight (same tensor)
    if sd.get("lm_head.weight") is sd.get("tok_emb.weight") or \
       torch.equal(sd["lm_head.weight"], sd["tok_emb.weight"]):
        del sd["lm_head.weight"]

    out = f"/data/hf_export/{tag}"
    os.makedirs(out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, out + "/model.safetensors")

    config = {
        "model_type": "minigpt",
        "vocab_size": cfg["vocab_size"],
        "n_embd": cfg["C"],
        "n_layer": cfg["n_layer"],
        "n_head": cfg["n_heads"],
        "n_positions": cfg["T"],
        "resid_drop": cfg["drop_p"],
        "attn_drop": cfg["drop_p"],
        "tie_word_embeddings": True,
        "architectures": ["MinigptForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_minigpt.MinigptConfig",
            "AutoModelForCausalLM": "modeling_minigpt.MinigptForCausalLM",
        },
    }
    json.dump(config, open(out + "/config.json", "w"), indent=2)

    # tokenizer: instruct ckpt has vocab 8002 -> use sft tokenizer
    tok_src = "/data/tokenizer_sft.json" if cfg["vocab_size"] == 8002 else "/data/tokenizer.json"
    import shutil
    shutil.copyfile(tok_src, out + "/tokenizer.json")

    meta = {
        "val_loss": ck.get("val_loss"), "best_val": ck.get("best_val"),
        "step": ck.get("step"), "config": cfg,
    }
    json.dump(meta, open(out + "/export_meta.json", "w"), indent=2)
    vol.commit()
    n = sum(v.numel() for v in sd.values())
    print(f"exported {tag}: {n/1e6:.2f}M params -> {out}", flush=True)
    return meta


@app.local_entrypoint()
def main():
    for tag, path in RUNS.items():
        print(export.remote(tag, path))
