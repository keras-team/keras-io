"""
Title: Fine-tune an LLM on a Mac with LoRA and MLX
Author: [Marcos Ashton](https://github.com/MarcosAsh)
Date created: 2027/01/01
Last modified: 2027/01/01
Description: Fine-tune Qwen3 0.6B with LoRA on the GPU of an Apple silicon Mac.
Accelerator: None
"""

"""
## Introduction

We'll fine-tune Qwen3 0.6B to answer instructions in the style of the
[Dolly 15k dataset](https://huggingface.co/datasets/databricks/databricks-dolly-15k).
Training takes about 5 minutes on an M4 Mac mini with 16 GB of memory.
The first run also downloads the 2.2 GB model.

We use [MLX](https://github.com/ml-explore/mlx), Apple's array framework for
Apple silicon. The MLX backend lets you train Keras and KerasHub models on
your Mac's GPU.

[LoRA](https://arxiv.org/abs/2106.09685) freezes the model's weights and trains
a pair of small matrices for each selected weight. Here we train 0.46% of the
parameters. This gives us an 11 MB file.

## Setup

You'll need an Apple silicon Mac. KerasHub doesn't yet work with the latest
versions of `tokenizers` and NumPy, so we install older ones.
"""

"""shell
pip install -q -U keras keras-hub keras-mlx "tokenizers<1" "numpy<2.6"
"""

import json
import os
import random

# Keras picks its backend on import, so set this first.
os.environ["KERAS_BACKEND"] = "mlx"

import keras
import keras_hub

"""
## Load the data

Each Dolly row pairs an instruction with a response. To keep examples short,
we skip rows that also include a context passage.
"""

TEMPLATE = "Instruction:\n{instruction}\n\nResponse:\n{response}"

path = keras.utils.get_file(
    origin=(
        "https://huggingface.co/datasets/databricks/databricks-dolly-15k"
        "/resolve/main/databricks-dolly-15k.jsonl"
    ),
)
with open(path) as f:
    rows = [json.loads(line) for line in f]
data = [TEMPLATE.format(**row) for row in rows if not row["context"]]

"""
`fit()` leaves lists of strings in order, so we shuffle ours first.
We train on 1,000 examples and set aside 100.
"""

random.Random(0).shuffle(data)
train_data = data[:1000]
test_data = data[1000:1100]
print(train_data[0])

"""
## Load the model

Loading the weights in `bfloat16` uses half as much memory as `float32`.
Longer sequences need more memory, so we limit each example to 256 tokens.
"""

model = keras_hub.models.CausalLM.from_preset("qwen3_0.6b_en", dtype="bfloat16")
model.preprocessor.sequence_length = 256

"""
This is the model's answer before fine-tuning:
"""

prompt = TEMPLATE.format(
    instruction="Give me three ideas for a healthy breakfast.", response=""
)
model.compile(sampler="greedy")
print(model.generate(prompt, max_length=160))

"""
## Train with LoRA

`enable_lora()` freezes the backbone. In each attention layer, it adds trainable
matrices to the query and value projections. Higher `rank` means larger matrices.
"""

model.backbone.enable_lora(rank=4)
model.summary()

"""
We recompile with a loss and an optimizer, then measure the held-out loss before
and after training.
"""

model.compile(
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer=keras.optimizers.Adam(5e-4),
    weighted_metrics=[keras.metrics.SparseCategoricalAccuracy()],
    sampler="greedy",
)
model.evaluate(test_data, batch_size=4)
model.fit(train_data, batch_size=4, epochs=1)
model.evaluate(test_data, batch_size=4)

"""
In our run, held-out loss fell from 1.11 to 0.79. The model picked up
the short, plain style of Dolly's answers.
"""

print(model.generate(prompt, max_length=160))

"""
## Save and reload the LoRA weights

`save_lora_weights()` saves just the matrices we trained. To reuse them,
reload the original model and apply them.
"""

model.backbone.save_lora_weights("qwen3_dolly.lora.h5")

model = keras_hub.models.CausalLM.from_preset("qwen3_0.6b_en", dtype="bfloat16")
model.backbone.load_lora_weights("qwen3_dolly.lora.h5")
model.compile(sampler="greedy")
print(model.generate(prompt, max_length=160))

"""
With LoRA enabled, the layers add the LoRA weights to the original weights
for each token. On the same Mac mini, this slowed generation from
24.5 to 16 tokens per second.

## Larger models

Your Mac's GPU shares memory with the rest of the system. That limits how large
a model you can train. We ran these tests in `bfloat16` on the 16 GB Mac mini
with rank 4 and a sequence length of 256 tokens.

| Model | Batch size | Time per step | Peak MLX memory |
|---|---|---|---|
| Qwen3 0.6B | 1 | 0.3 s | 2.9 GB |
| Qwen3 0.6B | 4 | 1.1 s | 6.5 GB |
| Qwen3 1.7B | 1 | 0.7 s | 5.5 GB |
| Qwen3 1.7B | 4 | 2.5 s | 10.2 GB |
| Qwen3 4B | 1 | 1.6 s | 12.0 GB |

The 4B model barely fits, so close other apps first. If you run out of memory,
reduce the batch size or use shorter sequences.
"""
