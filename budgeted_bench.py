# import time
# import mlx.core as mx
# from mlx_lm import load,stream_generate
# from budgeted_kv import make_budgeted_cache

# model,tokenizer=load("mlx-community/Llama-3.2-3B-Instruct-4bit")

# l=[512,1024,2048,4096]
# for i in l:
#     t="The quick brown fox jumps over the lazy dog. "
#     long_text = t * (i // 5)
#     token=tokenizer.encode(long_text)
#     ptoken= token[:i]
#     prompt_text = tokenizer.decode(ptoken)
    
#     mx.reset_peak_memory()
#     caches=make_budgeted_cache(model,max_budget=1024,sink_size=4)
#     t_start=time.perf_counter()
#     t_first=None
#     token_count=0
#     for j in stream_generate(model,tokenizer,prompt=prompt_text,prompt_cache=caches,max_tokens=64):
#         token_count+=1
#         if t_first is None:
#             t_first=time.perf_counter()
#     t_end=time.perf_counter()
#     ttft=t_first-t_start
#     dectok=0.0
#     if token_count>1:
#         dectok=(token_count-1)/(t_end-t_first)
#     peak_gb=mx.get_peak_memory()/(1e9)

#     print(f"Length: {i} | TTFT: {ttft:.3f}s | Decode: {dectok:.2f} tok/s | Peak: {peak_gb:.2f} GB")

import time
import mlx.core as mx
from mlx_lm import load,stream_generate
from budgeted_kv import make_budgeted_cache

model,tokenizer=load("mlx-community/Llama-3.2-3B-Instruct-4bit")

l=[512,1024,2048,4096,8192]
for i in l:
    t="The quick brown fox jumps over the lazy dog. "
    long_text = t * (i // 5)
    token=tokenizer.encode(long_text)
    ptoken= token[:i]
    prompt_text = tokenizer.decode(ptoken)
    
    mx.reset_peak_memory()
    caches=make_budgeted_cache(model,max_budget=1024,sink_size=4)
    t_start=time.perf_counter()
    t_first=None
    token_count=0
    for j in stream_generate(model,tokenizer,prompt=prompt_text,prompt_cache=caches,max_tokens=64):
        token_count+=1
        if t_first is None:
            t_first=time.perf_counter()
    t_end=time.perf_counter()
    ttft=t_first-t_start
    dectok=0.0
    if token_count>1:
        dectok=(token_count-1)/(t_end-t_first)
    peak_gb=mx.get_peak_memory()/(1e9)

    print(f"Length: {i} | TTFT: {ttft:.3f}s | Decode: {dectok:.2f} tok/s | Peak: {peak_gb:.2f} GB")
