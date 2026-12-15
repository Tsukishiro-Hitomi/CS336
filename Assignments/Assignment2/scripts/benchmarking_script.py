import torch
import torch.nn as nn
import torch.nn.functional as F
import timeit
import statistics
import argparse

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW


def init_model(d_model: int,
               d_ff: int,
               num_layers: int,
               num_heads: int,
               vocab_size = 10000,
               context_length = 512) -> nn.Module:
    
    return BasicsTransformerLM(vocab_size, 
                               context_length, 
                               d_model,
                               num_layers,
                               num_heads, 
                               d_ff)

def random_generate_data(batch_size: int,
                         seq_len: int,
                         vocab_size: int = 10000,
                         device: torch.device | None=None):
    
    return torch.randint(low=0, 
                         high=vocab_size, 
                         size=(batch_size, seq_len), 
                         dtype=torch.long, 
                         device=device) 

def run(model: nn.Module,
        data: torch.Tensor,
        warmup_steps: int,
        execute_steps: int,
        using_backward: bool = False,
        using_optimization: bool = False):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    data = data.to(device)
    optimizer = AdamW(model.parameters()) if using_optimization else None
    # warm up
    for _ in range(warmup_steps):
        model.zero_grad()
        logits = model(data)
        if using_backward:
            targets = data
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1),)
            loss.backward()

        if using_optimization:
            optimizer.step()   

        if logits.is_cuda:
            torch.cuda.synchronize()        

    total_time_list = []
    total_forward_time_list = []
    total_backward_time_list = []
    total_optimize_time_list = []

    for i in range(execute_steps):
        model.zero_grad()

        forward_start = timeit.default_timer()
        logits = model(data)
        if logits.is_cuda:
            torch.cuda.synchronize()
        forward_end = timeit.default_timer()

        if using_backward:
            targets = data
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1),)
            backward_start = timeit.default_timer()
            loss.backward()
            
            # After each step, call torch.cuda.synchronize() to wait for all scheduled GPU kernels to complete,  
            # allowing us to get a more accurate measurement of CUDA kernel runtime.
            if logits.is_cuda:
                torch.cuda.synchronize()
            backward_end = timeit.default_timer()

        if optimizer:
            optimze_start = timeit.default_timer()
            optimizer.step()
            if logits.is_cuda:
                torch.cuda.synchronize()
            optimize_end = timeit.default_timer()

        step_end = timeit.default_timer()

        step_time = step_end - forward_start
        forward_time = forward_end - forward_start 
        backward_time = backward_end - backward_start if using_backward else .0
        optimize_time = optimize_end - optimze_start if using_optimization else .0

        print(f"step{i + 1}: \n \
              forward time={forward_time: .4f}, \n \
              backward time={backward_time: .4f}, \n \
              optimize time={optimize_time: .4f}, \n \
              step time={step_time: .4f}")

        total_time_list.append(step_time)
        total_forward_time_list.append(forward_time)
        total_backward_time_list.append(backward_time)
        total_optimize_time_list.append(optimize_time)

    print(f"FINAL RESULT: \n \
           device = {device}, \n \
           warm up steps = {warmup_steps},\n \
           execute steps = {execute_steps}, \n \
           using backward = {using_backward}, \n \
           using optimization = {using_optimization}, \n \
           total: {sum(total_time_list):.4f}, \n \
           forward: total = {sum(total_forward_time_list):.4f}, avg = {statistics.mean(total_forward_time_list):.4f}, std = {statistics.stdev(total_forward_time_list):.4f} \n \
           backward: total = {sum(total_backward_time_list):.4f}, avg = {statistics.mean(total_backward_time_list):.4f}, std = {statistics.stdev(total_backward_time_list):.4f} \n \
           optimize: total = {sum(total_optimize_time_list):.4f}, avg = {statistics.mean(total_optimize_time_list):.4f}, std = {statistics.stdev(total_optimize_time_list):.4f}")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--d_model", type=int)
    parser.add_argument("--d_ff", type=int)
    parser.add_argument("--num_layers", type=int)
    parser.add_argument("--num_heads", type=int)
    parser.add_argument("--warmup_steps", type=int)
    parser.add_argument("--execute_steps", type=int)
    parser.add_argument("--using_backward", type=bool)
    parser.add_argument("--using_optimization", type=bool)

    args = parser.parse_args()

    model = init_model(args.d_model, args.d_ff, args.num_layers, args.num_heads)
    data = random_generate_data(4, 512)
    run(model, data, warmup_steps=args.warmup_steps, execute_steps=args.execute_steps, using_backward=args.using_backward, using_optimization=args.using_optimization)

if __name__ == "__main__":
    main()