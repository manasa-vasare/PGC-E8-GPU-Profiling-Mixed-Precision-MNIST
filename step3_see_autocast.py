import torch

from lab_common import Net, IN_CH, train_x, device

# Create model
model = Net(IN_CH).to(device)

# Run forward pass using AMP
with torch.autocast("cuda", dtype=torch.float16):
    out = model(train_x[:8])

print("\nAutomatic Mixed Precision Demonstration")
print("-------------------------------------")

print("Model weights dtype :", next(model.parameters()).dtype)
print("Output dtype        :", out.dtype)
print("GPU                :", torch.cuda.get_device_name(0))