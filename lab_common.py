import csv
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


# ============================================================
# CONFIGURATION
# ============================================================

DATASET = "MNIST"

EPOCHS = 5

RESULTS_FILE = "results.csv"

FIELDS = [
    "mode",
    "batch_size",
    "epochs",
    "avg_epoch_s",
    "total_s",
    "final_acc",
    "peak_mem_mb"
]


# ============================================================
# GPU SETUP
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available!")

device = torch.device("cuda")

torch.backends.cudnn.benchmark = True

print("Using GPU:", torch.cuda.get_device_name(0))


# ============================================================
# DATASET CONFIGURATION
# ============================================================

IN_CH = 1 if DATASET == "MNIST" else 3


# ============================================================
# LOAD DATASET
# ============================================================

def load_data():

    print(f"Loading dataset: {DATASET}")

    if DATASET == "MNIST":

        ds_train = torchvision.datasets.MNIST(
            root="./data",
            train=True,
            download=True
        )

        ds_test = torchvision.datasets.MNIST(
            root="./data",
            train=False,
            download=True
        )

        # Convert images to floating point
        train_x = ds_train.data.unsqueeze(1).float() / 255.0
        train_y = ds_train.targets

        test_x = ds_test.data.unsqueeze(1).float() / 255.0
        test_y = ds_test.targets

        # Normalize MNIST
        train_x = (train_x - 0.1307) / 0.3081
        test_x = (test_x - 0.1307) / 0.3081

    else:

        transform = torchvision.transforms.ToTensor()

        ds_train = torchvision.datasets.CIFAR10(
            root="./data",
            train=True,
            download=True,
            transform=transform
        )

        ds_test = torchvision.datasets.CIFAR10(
            root="./data",
            train=False,
            download=True,
            transform=transform
        )

        train_x = torch.stack([x for x, _ in ds_train])
        train_y = torch.tensor([y for _, y in ds_train])

        test_x = torch.stack([x for x, _ in ds_test])
        test_y = torch.tensor([y for _, y in ds_test])

        # Convert to NHWC before normalization
        train_x = train_x.permute(0, 2, 3, 1).float()
        test_x = test_x.permute(0, 2, 3, 1).float()

        mean = torch.tensor([0.4914, 0.4822, 0.4465])
        std = torch.tensor([0.2470, 0.2435, 0.2616])

        train_x = (train_x - mean) / std
        test_x = (test_x - mean) / std

    # Move complete dataset to GPU
    train_x = train_x.to(device)
    train_y = train_y.to(device)

    test_x = test_x.to(device)
    test_y = test_y.to(device)

    print("Training images:", train_x.shape)
    print("Testing images :", test_x.shape)

    return train_x, train_y, test_x, test_y


# Load dataset once
train_x, train_y, test_x, test_y = load_data()


# ============================================================
# NEURAL NETWORK MODEL
# ============================================================

class Net(nn.Module):

    def __init__(self, in_ch=IN_CH):

        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)

        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv4 = nn.Conv2d(256, 256, 3, padding=1)

        self.pool = nn.MaxPool2d(2)

        self.fc = nn.Linear(256, 10)

    def forward(self, x):

        x = F.relu(self.conv1(x))
        x = self.pool(x)

        x = F.relu(self.conv2(x))
        x = self.pool(x)

        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))

        x = F.adaptive_avg_pool2d(x, 1)

        x = x.flatten(1)

        x = self.fc(x)

        return x


# ============================================================
# EVALUATION
# ============================================================

@torch.no_grad()
def evaluate(model, use_amp=False):

    model.eval()

    correct = 0
    total = 0

    for i in range(0, len(test_x), 512):

        xb = test_x[i:i + 512]
        yb = test_y[i:i + 512]

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):

            out = model(xb)

        pred = out.argmax(dim=1)

        correct += (pred == yb).sum().item()

        total += yb.size(0)

    accuracy = 100.0 * correct / total

    return accuracy


# ============================================================
# TRAINING EXPERIMENT
# ============================================================

def run_experiment(use_amp, batch_size):

    mode = "AMP" if use_amp else "FP32"

    print("\n" + "=" * 50)
    print(f"MODE       : {mode}")
    print(f"BATCH SIZE : {batch_size}")
    print(f"EPOCHS     : {EPOCHS}")
    print("=" * 50)

    model = Net(IN_CH).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    epoch_times = []

    torch.cuda.reset_peak_memory_stats()

    total_start = time.time()

    for epoch in range(EPOCHS):

        model.train()

        epoch_start = time.time()

        for i in range(0, len(train_x), batch_size):

            xb = train_x[i:i + batch_size]
            yb = train_y[i:i + batch_size]

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp
            ):

                out = model(xb)

                loss = F.cross_entropy(out, yb)

            scaler.scale(loss).backward()

            scaler.step(optimizer)

            scaler.update()

        torch.cuda.synchronize()

        epoch_time = time.time() - epoch_start

        epoch_times.append(epoch_time)

        accuracy = evaluate(model, use_amp)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Time: {epoch_time:.3f}s | "
            f"Accuracy: {accuracy:.2f}%"
        )

    total_time = time.time() - total_start

    # Ignore first epoch for average timing
    avg_epoch_time = sum(epoch_times[1:]) / len(epoch_times[1:])

    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
    )

    final_accuracy = evaluate(model, use_amp)

    result = {
        "mode": mode,
        "batch_size": batch_size,
        "epochs": EPOCHS,
        "avg_epoch_s": round(avg_epoch_time, 4),
        "total_s": round(total_time, 4),
        "final_acc": round(final_accuracy, 2),
        "peak_mem_mb": round(peak_memory, 2)
    }

    print("\nExperiment completed!")
    print(result)

    del model
    del optimizer
    del scaler

    torch.cuda.empty_cache()

    return result


# ============================================================
# SAVE RESULTS TO CSV
# ============================================================

def save_result(result):

    file_exists = os.path.exists(RESULTS_FILE)

    with open(
        RESULTS_FILE,
        "a",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS
        )

        if not file_exists:

            writer.writeheader()

        writer.writerow(result)

    print("Results saved to:", RESULTS_FILE)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\nMNIST GPU Training Experiment")

    print("Dataset:", DATASET)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Epochs:", EPOCHS)

    print("Input channels:", IN_CH)

    print("\nDataset loaded successfully!")