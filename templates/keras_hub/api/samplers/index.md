# KerasHub Samplers

KerasHub samplers control *how* a generative model picks each new token when
generating text. At every step, the model outputs a score (logit) for every
token in the vocabulary; the sampler turns those scores into a probability
distribution and decides which token to append next. Different samplers trade
off quality, diversity, and speed differently.

## High-level usage: `CausalLM.compile()`

Most users never call a sampler directly. Instead, pass a sampler to
`compile()` on any `keras_hub.models.CausalLM`, then call `generate()`.
You can pass either a string name (default settings) or a sampler instance
(custom settings).

```python
causal_lm = keras_hub.models.GPT2CausalLM.from_preset("gpt2_base_en")

# Use a sampler by name, with default settings.
causal_lm.compile(sampler="top_k")
causal_lm.generate("Keras is a")

# Use a sampler instance, with custom settings.
causal_lm.compile(sampler=keras_hub.samplers.TopKSampler(k=10, temperature=0.7))
causal_lm.generate("Keras is a")
```

| Sampler | String name | How it picks the next token |
|---|---|---|
| `GreedySampler` | `"greedy"` | Always the single most probable token. Fast and deterministic, but tends to repeat itself. |
| `BeamSampler` | `"beam"` | Keeps the `num_beams` most probable sequences at each step and returns the best one. |
| `RandomSampler` | `"random"` | Samples from the full probability distribution. |
| `TopKSampler` | `"top_k"` | Samples from only the `k` most probable tokens. |
| `TopPSampler` | `"top_p"` | Samples from the smallest set of tokens whose cumulative probability exceeds `p`. |
| `ContrastiveSampler` | `"contrastive"` | Picks among the top `k` tokens while penalizing tokens whose hidden states are too similar to previous ones, reducing repetition. |

All samplers accept a `temperature` argument (default `1.0`). Logits are divided
by `temperature` before the softmax: values below `1.0` make the output more
focused and deterministic, values above `1.0` make it more diverse.

## Low-level usage: calling a sampler directly

If you are writing your own generation loop (for example, for a model trained
from scratch), you can call a sampler directly. A sampler is a callable that
repeatedly asks a function you provide, `next`, for the logits of the next
token, and writes the chosen token into a fixed-size `prompt` tensor:

```python
output_tokens = sampler(
    next=next,          # Your function: (prompt, cache, index) -> (logits, hidden_states, cache)
    prompt=prompt,      # int tensor, shape (batch_size, max_length), filled in place.
    cache=None,         # Optional state passed between calls to `next`.
    index=1,            # Position in `prompt` at which to start generating.
    mask=None,          # Optional bool tensor; positions that are True are never overwritten.
)
```

Each step of the generation loop works as follows:

1. Call `next(prompt, cache, index)`. It must return a tuple
   `(logits, hidden_states, cache)`:
    - `logits`: shape `(batch_size, vocab_size)`, the scores for the token at
      position `index`.
    - `hidden_states`: the model's final hidden representation of that token, or
      `None`. Only needed by `ContrastiveSampler`.
    - `cache`: the updated cache (or the cache you were given, unchanged). A cache
      lets you avoid recomputing attention over the whole prompt at every step.
2. Convert `logits` to probabilities (softmax, scaled by `temperature`).
3. Choose the next token according to the sampler's strategy
   (`get_next_token()`).
4. Write that token into `prompt[:, index]`, unless `mask[:, index]` is `True`
   (that position is part of the user's original input and is kept as-is).
5. Increment `index` and repeat until the end of `prompt` is reached, or until
   every sequence has produced one of the `stop_token_ids`, if provided.

`index` and `mask` matter when generating for a batch of prompts with
different lengths. For example, with `max_length=8`:

```python
token_ids    = [[1, 5, 2, 0, 0, 0, 0, 0],   # Prompt of length 3.
                [1, 5, 6, 4, 5, 2, 0, 0]]   # Prompt of length 6.
padding_mask = [[1, 1, 1, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 0, 0]]
```

Generation starts at `index=3` (the end of the shortest prompt), and passing
`mask=padding_mask` ensures the longer prompt's original tokens at positions
3–5 are not overwritten.

A minimal, model-free example:

```python
import keras
import keras_hub

vocab_size = 10
prompt = keras.ops.zeros((2, 8), dtype="int32")  # (batch_size, max_length)

def next(prompt, cache, index):
    # A real `next` would call your model here, e.g.
    # `logits = model(prompt)[:, index - 1, :]`.
    logits = keras.random.normal((2, vocab_size))
    return logits, None, cache

sampler = keras_hub.samplers.TopKSampler(k=3)
output_tokens = sampler(next=next, prompt=prompt, index=1)
```

For complete end-to-end examples, see:

- [GPT2 Text Generation with KerasHub](/examples/generative/gpt2_text_generation_with_keras_hub/):
  high-level usage with `compile(sampler=...)`.
- [Text generation with a miniature GPT](/examples/generative/text_generation_gpt/):
  low-level usage with a custom `next` function, for a model trained from scratch.

## Writing a custom sampler

To implement your own sampling strategy, subclass `keras_hub.samplers.Sampler`
and override `get_next_token(probabilities)`, which receives a
`(batch_size, vocab_size)` probability tensor and returns a `(batch_size,)`
tensor of token ids. See the `Sampler` base class page below for an example.

{{toc}}
