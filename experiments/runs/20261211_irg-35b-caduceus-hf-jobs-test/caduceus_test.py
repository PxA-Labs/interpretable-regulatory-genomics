import subprocess, sys, time, json, torch
t0=time.time()
r=subprocess.run([sys.executable,"-m","pip","install","--no-build-isolation","mamba-ssm==1.2.0.post1","causal-conv1d==1.2.0.post2","transformers==4.44.2"],capture_output=True,text=True)
print("pip rc",r.returncode,"s",round(time.time()-t0)); print(r.stdout[-1500:]); print(r.stderr[-1500:])
out={"pip_rc":r.returncode,"torch":torch.__version__,"gpu":torch.cuda.get_device_name(0)}
if r.returncode==0:
    from transformers import AutoModel, AutoTokenizer
    rev="b0477522ac5d044ad03578aa724ec8e4bdbd405b"; name="kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16"
    tok=AutoTokenizer.from_pretrained(name,trust_remote_code=True,revision=rev)
    m=AutoModel.from_pretrained(name,trust_remote_code=True,revision=rev).cuda().eval()
    import random; random.seed(0)
    seqs=["".join(random.choice("ACGT") for _ in range(1000)) for _ in range(256)]
    t=time.time(); embs=[]
    with torch.no_grad():
        for i in range(0,256,32):
            x=tok(seqs[i:i+32],return_tensors="pt",padding=True)["input_ids"].cuda()
            h=m(x)[0]; embs.append(h.mean(1).float().cpu())
    e=torch.cat(embs); out.update(dim=e.shape[1],nan=int(torch.isnan(e).sum()),sec_per_window=(time.time()-t)/256,peak_gib=torch.cuda.max_memory_allocated()/2**30)
print("RESULT",json.dumps(out))
