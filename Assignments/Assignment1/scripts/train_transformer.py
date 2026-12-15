from cs336_basics.transformer import TransformerLM
from cs336_basics.loss import cross_entropy
from cs336_basics.attention import RoPE
from cs336_basics.optimizer import AdamW
from cs336_basics.train import train
import numpy as np

data_path = "data/test.bin"
val_data_path = "data/val.bin"
data = np.memmap(data_path, dtype=np.uint16, mode="r")
val_data = np.memmap(val_data_path, dtype=np.uint16, mode="r")

vocab_size = 10000
batch_size = 2
context_length = 256
device = "cpu"
iteration = 10
d_model = 512
d_ff = 1344
theta = 10000

num_layers = 4
num_heads = 16

loss_function = cross_entropy

rope = RoPE(theta=theta, 
            d_k=d_model//num_heads, 
            max_seq_len=context_length, 
            device=device
            )

model = TransformerLM(d_model=d_model, 
                      num_heads=num_heads, 
                      d_ff=d_ff, 
                      rope=rope, 
                      vocab_size=vocab_size, 
                      num_layers=num_layers, 
                      device=device
                      )

optimizer = AdamW(model.parameters())

iteration_save = 5
iteration_evaluate = 2

train(data, val_data, batch_size, context_length, device, iteration, model, loss_function, optimizer, iteration_save, iteration_evaluate)