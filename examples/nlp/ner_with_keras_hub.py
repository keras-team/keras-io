"""
Title: Named Entity Recognition with KerasHub
Author: [Dev J. Shah](https://www.linkedin.com/in/busycaesar/)
Date created: 2026/11/26
Last modified: 2026/11/29
Description: Fine-tune a pretrained BERT backbone from KerasHub for named entity recognition on CoNLL 2003.
Accelerator: GPU
"""

"""
## Introduction

Named Entity Recognition (NER) is the task of finding and classifying the names
in a text, such as people, organizations and locations. It is a form of token
classification. NER is used in search, information extraction and document
processing.

In this example, we add a NER head on top of a pretrained Bidirectional Encoder
Representations from Transformers ([BERT](https://arxiv.org/abs/1810.04805))
model from [KerasHub](https://keras.io/keras_hub/) and fine-tune it on the
[CoNLL 2003](https://huggingface.co/datasets/eriktks/conll2003) dataset. We
measure the results with [`seqeval`](https://github.com/chakki-works/seqeval).
"""

"""
## Dependencies
"""

"""
### Install dependencies

- `keras-hub`: to load the pretrained BERT model and its tokenizer.
- `keras`: to build, train and evaluate the model.
- `datasets`: to load the CoNLL 2003 dataset from Hugging Face.
- `seqeval`: to compute the NER evaluation metrics.
"""

"""shell
!pip install -q --upgrade keras-hub keras datasets seqeval
"""

"""
### Import libraries
"""

import numpy as np
import keras
import keras_hub
import datasets
import seqeval.metrics

"""
## Load the backbone and tokenizer
"""

"""
- `backbone`: the pretrained BERT backbone that we fine-tune. A backbone is a
  pretrained model that turns each token into a contextual vector that describes
  the token's meaning in its sentence. It makes no predictions on its own.
- `tokenizer`: the tokenizer of the backbone. A tokenizer assigns every token a
  number that the model can read. Every model has its own tokenizer.
"""

backbone = keras_hub.models.BertBackbone.from_preset("bert_base_en")
tokenizer = keras_hub.models.BertTokenizer.from_preset("bert_base_en")

"""
## Dataset

We use the CoNLL 2003 dataset, a standard benchmark for NER. It contains English
news sentences in which every word is labeled with its entity type.
"""

conll_dataset = datasets.load_dataset(
    "eriktks/conll2003", revision="refs/convert/parquet"
)

"""
### Understand the dataset

Before building the model, we look at a sample and its labels to understand what
the model must learn.
"""

"""
CoNLL 2003 has three splits: training, validation and test. We fine-tune the
model using the training split. The validation split checks the progress while
the model is still being fine-tuned, whereas the test split checks the model
once fine-tuning is complete. We also score the model on the test split before
fine-tuning, which gives us before and after scores.
"""

print(conll_dataset)

"""
Each sample in the dataset has:

- `id`
- `tokens`: the list of words in the sentence.
- `ner_tags`: one label ID per word, explained below.
- `pos_tags` and `chunk_tags`: we do not use these.
"""

sample = conll_dataset["train"][0]

print(sample)

"""
Before going further, we look at the difference between a word and a token. A
word is a unit of text for humans, while a token is a unit of text for a model.

A word can be a single token or several tokens. For example, the BERT tokenizer
splits `lamb` into `la` and `##mb`. The `##` prefix marks a token that continues
the word before it.
"""

print("Words: ", sample["tokens"])

sample_tokens = [
    tokenizer.id_to_token(token_id)
    for pieces in tokenizer(sample["tokens"])
    for token_id in np.asarray(pieces).tolist()
]

print("Tokens:", sample_tokens)

"""
Here are the label names. Each ID in `ner_tags` is an index into this list, so
`3` means `B-ORG` and `0` means `O`.

The labels follow the BIO scheme:

- `B-` means the word begins an entity.
- `I-` means the word is inside an entity that started earlier.
- `O` means the word is outside any entity.

The entity types are `PER` (person), `ORG` (organization), `LOC` (location) and
`MISC` (miscellaneous, such as nationalities and events). For example,
`New York Times` is labeled `B-ORG I-ORG I-ORG`.
"""

label_names = conll_dataset["train"].features["ner_tags"].feature.names

print(label_names)

"""
### Align the dataset

The model needs every sentence in the dataset to have the same length. Shorter
sentences are padded with `[PAD]` tokens at the end, and longer ones are
truncated.

To decide the maximum length, we first find the length of the longest sentence
in the training split, and the length that 99% of the sentences within the split
(the 99th percentile).

We add 2 to each length for the two special tokens, `[CLS]` and `[SEP]`, that
the backbone expects in every sentence. We explain them in detail below.
"""

lengths = [
    sum(len(np.asarray(pieces)) for pieces in tokenizer(sentence["tokens"])) + 2
    for sentence in conll_dataset["train"]
]

print("Max:", max(lengths))
print("99th percentile:", np.percentile(lengths, 99))

"""
The longest sentence is 173 tokens long, while 99% of the sentences are at most
58 tokens long. So we can set the maximum length to 64 tokens.

This means less than 1% of the sentences are longer than 64 tokens and lose
their last tokens to truncation. This is acceptable because only a small
fraction of tokens is lost, while padding every sentence to 173 tokens would
make training about three times slower.

Our dataset has one label per word, but the model reads tokens. So we keep each
word's label only on its first token and give the word's other tokens the label
`-100`. For example, `lamb` has the label `0`, so `la` gets `0` and `##mb` gets
`-100`. During training, the model ignores the tokens with `-100`. So each word
is trained and scored only once.
"""

MAX_LEN = 64

IGNORE = -100

"""
The `align_labels()` function takes the `tokens` and `ner_tags` of a single
sample and returns 3 lists, each `MAX_LEN` (64) long. To see what happens
inside, we use the same sample:

```
{
    'id': '0',
    'tokens': ['EU', 'rejects', 'German', 'call', 'to', 'boycott', 'British', 'lamb', '.'],
    'ner_tags': [3, 0, 7, 0, 0, 0, 7, 0, 0]
}
```

The function:

1. Splits the words into tokens:

    ```
    'tokens': ['EU', 'rejects', 'German', 'call', 'to', 'boycott', 'British', 'la', '##mb', '.']
    ```

2. Adds `[CLS]` at the beginning and `[SEP]` at the end of the sentence, and
   fills the rest of the 64 positions with `[PAD]`. `[CLS]` and `[SEP]` are
   special tokens the backbone was pretrained with, so it expects them in every
   input. `[CLS]` marks the beginning of the sentence, whereas `[SEP]` marks the
   end.

    ```
    'tokens': [[CLS], 'EU', 'rejects', ..., 'la', '##mb', '.', [SEP], [PAD], [PAD], ...]
    ```

3. Creates the 3 lists it returns:

    - Token IDs: the ID of each token from the tokenizer.
    - Padding mask: `1` for a real token and `0` for padding, which tells the
      model which tokens to read.
    - Labels: the label of each token, with `-100` for every token the loss
      ignores.

    ```
    # Token IDs
    [101, 7270, 22961, 1528, 1840, 1106, 21423, 1418, 2495, 12913, 119, 102, 0, 0, 0, ...]

    # Padding mask
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, ...]

    # Labels
    [-100, 3, 0, 7, 0, 0, 0, 7, 0, -100, 0, -100, -100, -100, -100, ...]
    ```
"""


def align_labels(words, tags):
    token_ids = [tokenizer.cls_token_id]
    labels = [IGNORE]
    # Tokenize all words of the sentence in one call, which is much faster.
    pieces_per_word = [np.asarray(pieces).tolist() for pieces in tokenizer(words)]
    for pieces, tag in zip(pieces_per_word, tags):
        token_ids += pieces
        # Only the first piece of each word gets the word's label.
        labels += [tag] + [IGNORE] * (len(pieces) - 1)
    # Truncate, then add the [SEP] end token.
    token_ids = token_ids[: MAX_LEN - 1] + [tokenizer.sep_token_id]
    labels = labels[: MAX_LEN - 1] + [IGNORE]
    # Pad up to MAX_LEN.
    padding = MAX_LEN - len(token_ids)
    padding_mask = [1] * len(token_ids) + [0] * padding
    token_ids += [tokenizer.pad_token_id] * padding
    labels += [IGNORE] * padding
    return token_ids, padding_mask, labels


ids, mask, labels = align_labels(sample["tokens"], sample["ner_tags"])

print("Input to align_labels")
print("tokens", sample["tokens"])
print("labels (per word)", sample["ner_tags"])

print("\nOutput from align_labels")
print("token_ids", ids[:15])
print("padding_mask", mask[:15])
print("labels (per tokens)", labels[:15])

"""
`build_split()` prepares a whole split (training, validation or test) for the
model. The function:

1. Runs `align_labels()` on every sentence of the split.
2. Adds a third array, `segment_ids`, set to all zeros.
3. Returns the inputs (`token_ids`, `padding_mask` and `segment_ids`) and the
   labels.

`segment_ids` tells the backbone which tokens belong to the same sentence. For
example, with two sentences in one input:

```
tokens:      [CLS] Where is Paris ? [SEP] In France . [SEP]
segment_ids:   0     0    0    0  0   0    1    1   1   1
```

However, each sample in our dataset is a single sentence, so `segment_ids` is
always 0. We still need to pass it because the backbone expects it.
"""


def build_split(split):
    token_ids, padding_masks, labels = [], [], []
    for sentence in split:
        ids, mask, sentence_labels = align_labels(
            sentence["tokens"], sentence["ner_tags"]
        )
        token_ids.append(ids)
        padding_masks.append(mask)
        labels.append(sentence_labels)
    token_ids = np.array(token_ids, dtype="int32")
    features = {
        "token_ids": token_ids,
        "padding_mask": np.array(padding_masks, dtype="int32"),
        "segment_ids": np.zeros_like(token_ids),
    }
    return features, np.array(labels, dtype="int32")


x_train, y_train = build_split(conll_dataset["train"])
x_val, y_val = build_split(conll_dataset["validation"])
x_test, y_test = build_split(conll_dataset["test"])

print("train:", x_train["token_ids"].shape, y_train.shape)
print("validation:", x_val["token_ids"].shape, y_val.shape)
print("test:", x_test["token_ids"].shape, y_test.shape)

"""
With this, the data is aligned and ready for fine-tuning.

`x_train`, `x_val` and `x_test` are the inputs for the model. Each one holds
three arrays: `token_ids`, `padding_mask` and `segment_ids`.

`y_train`, `y_val` and `y_test` are the labels the model learns to predict.

A shape like `(14041, 64)` means 14041 sentences, each with 64 tokens. So the
training split has 14041 sentences, the validation split has 3250 and the test
split has 3453.
"""

"""
## Configure the model
"""

"""
We start by defining the model's inputs. The model takes the same three inputs
that `build_split()` creates: `token_ids`, `padding_mask` and `segment_ids`.
"""

inputs = {
    "token_ids": keras.Input(shape=(MAX_LEN,), dtype="int32", name="token_ids"),
    "padding_mask": keras.Input(shape=(MAX_LEN,), dtype="int32", name="padding_mask"),
    "segment_ids": keras.Input(shape=(MAX_LEN,), dtype="int32", name="segment_ids"),
}

"""
The backbone turns each token into a contextual vector. In our case, it turns
each of the 64 tokens in a sentence into a vector of 768 numbers.

`sequence_output` is the backbone's output that holds these vectors, one per
token.

No data runs through the model yet. We pass the input placeholders to the
backbone and keep a reference to `sequence_output`, because we add two more
layers on top of it.
"""

backbone_outputs = backbone(inputs)

sequence_output = backbone_outputs["sequence_output"]

"""
We first add a dropout layer after `sequence_output`, with a dropout rate of
`0.1`.

During fine-tuning, dropout randomly sets about 10% of the numbers in each token
vector to 0, roughly 77 of the 768. This pushes the model not to rely on any
single number to predict the correct label, and to learn the actual patterns
instead. Dropout is only active during training. It is a standard practice in
machine learning.
"""

DROPOUT_RATE = 0.1

dropout_layer = keras.layers.Dropout(DROPOUT_RATE)

dropout_output = dropout_layer(sequence_output)

"""
Then we create a head that sits on top of the backbone. This head turns each
token vector from the backbone into one score per label.

For example, for the token `EU` the head might output the following scores:

```
O: -1.2
B-PER: 0.3
I-PER: -2.1
B-ORG: 4.8
I-ORG: -0.5
B-LOC: 1.1
I-LOC: -1.9
B-MISC: 0.7
I-MISC: -1.4
```

Since `B-ORG` has the highest score, the predicted label for `EU` is `B-ORG`.
"""

# There are 9 labels: O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC, B-MISC and I-MISC.
NUM_LABELS = len(label_names)

ner_head = keras.layers.Dense(NUM_LABELS, name="ner_head")

"""
We attach the head to the dropout output, so `logits` holds one score per label
for every token.

We then create the model from `inputs` and `logits`. The model contains the
backbone, with the dropout layer and `ner_head` on top.
"""

logits = ner_head(dropout_output)

model = keras.Model(inputs, logits)

"""
Now we compile the model by setting its loss and optimizer.

The loss measures how wrong the model's predictions are. `ignore_class=IGNORE`
tells it to skip every token labeled `-100`, which in our case are `[CLS]`,
`[SEP]`, `[PAD]` and the extra tokens of a word.

The model learns by adjusting its weights, the numbers inside its layers.
`AdamW` is the optimizer, the algorithm that updates the weights to reduce the
loss. It updates them after each batch, a small group of sentences that go
through the model together. It is a common choice for fine-tuning models like
BERT.

The learning rate sets how much each weight changes in each update. We use a
small value, `3e-5`, so fine-tuning adjusts the backbone gently without erasing
what it already knows.
"""

LEARNING_RATE = 3e-5

model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=LEARNING_RATE),
    loss=keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, ignore_class=IGNORE
    ),
)

model.summary()

"""
## Evaluation before fine-tuning
"""

"""
`evaluate_model()` scores the model on the test split, which it is never trained
on. It uses `seqeval` to measure the output using metrics like F1. The function:

1. Predicts 9 scores for every token in the test split and picks the label with
   the highest score for each token.
2. Converts the IDs into names using `label_names`, because `seqeval` needs
   label names like `B-PER` instead of IDs like `1`.
3. Uses `seqeval` to compare each predicted label with the true label from the
   test split, one per word.
4. Prints how many words of the test split were lost because of truncation.
5. Prints the F1 score and a report for each entity type.

F1 is the standard metric for NER. It is a score between 0 and 1 that is high
only when the model finds most of the entities and is right about them. An
entity counts as correct only if all its words and its type are predicted
correctly.
"""


def evaluate_model():
    test_logits = model.predict(x_test)

    predicted_ids = np.argmax(test_logits, axis=-1)

    true_tags, predicted_tags = [], []

    for sentence_true, sentence_predicted in zip(y_test, predicted_ids):
        # Keep only each word's first token; skip [CLS], [SEP], padding and extra pieces.
        word_positions = sentence_true != IGNORE
        true_tags.append(
            [label_names[label_id] for label_id in sentence_true[word_positions]]
        )
        predicted_tags.append(
            [label_names[label_id] for label_id in sentence_predicted[word_positions]]
        )

    total_words = sum(len(sentence["tokens"]) for sentence in conll_dataset["test"])
    scored_words = sum(len(tags) for tags in true_tags)
    print(f"Words lost to truncation: {total_words - scored_words} of {total_words}")

    print(f"Entity-level F1: {seqeval.metrics.f1_score(true_tags, predicted_tags):.4f}")
    print(seqeval.metrics.classification_report(true_tags, predicted_tags))


evaluate_model()

"""
## Fine-tuning
"""

"""
Finally, we fine-tune the model with `model.fit()`. It feeds the training split
through the model, measures the loss and updates the weights to reduce it.

We pass the training data in batches of 32 sentences.

We train for 3 epochs, which means the model goes through the whole training
split 3 times.

We also pass the validation split. After each epoch, the model is scored on it
to check how well it does on sentences it is never trained on.
"""

EPOCHS = 3
BATCH_SIZE = 32

history = model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
)

"""
After each epoch, Keras prints two numbers:

- `loss`: how wrong the model is on the training split.
- `val_loss`: how wrong the model is on the validation split.

Lower is better for both. If both go down, the model is learning. If `loss`
keeps going down but `val_loss` stops going down or starts going up, the model
is memorizing the training data instead of learning patterns that work on new
sentences.
"""

"""
## Evaluation after fine-tuning
"""

evaluate_model()

"""
Compare the F1 score with the one from before fine-tuning. The untrained head
predicts labels at random, so the fine-tuned model should score much higher.

The report also shows how the model does on each entity type. Typically:

- `PER` is the easiest, since names of people are usually capitalized and
  distinctive.
- `LOC` is also strong.
- `ORG` is harder, because organizations are often confused with locations, for
  example `Manchester United` and `Manchester`.
- `MISC` is the hardest, because it mixes many kinds of entities, such as
  nationalities, events and products.

The number of words lost to truncation should be a small fraction of the test
split, which shows that `MAX_LEN = 64` costs very little.
"""

"""
## Manual check
"""

"""
`predict_tags()` is a function which runs the fine-tuned model on a new sentence
and returns each word with its predicted label. This lets us check the model by
hand, on a sentence that is not in the dataset.

The model cannot read a sentence directly. The function:

1. Splits the sentence into words.
2. Prepares the words with `align_labels()`, the same way as the training data.
   A new sentence has no labels, so we pass placeholder labels.
3. Passes `token_ids`, `padding_mask` and `segment_ids` to the model, which
   returns 9 scores for every token.
4. Picks the label with the highest score for each token.
5. Converts the IDs into names using `label_names`.
"""


def predict_tags(sentence):
    words = sentence.split()

    token_ids, padding_mask, labels = align_labels(
        words,
        # This is a placeholder because `align_labels()` needs it.
        [0] * len(words),
    )

    model_input = {
        "token_ids": np.array([token_ids], dtype="int32"),
        "padding_mask": np.array([padding_mask], dtype="int32"),
        "segment_ids": np.zeros((1, MAX_LEN), dtype="int32"),
    }

    predicted = np.argmax(model.predict(model_input, verbose=0)[0], axis=-1)

    first_tokens = np.array(labels) != IGNORE

    predicted_labels = [label_names[label_id] for label_id in predicted[first_tokens]]

    return list(zip(words, predicted_labels))


predicted_tags = predict_tags(
    "Sundar Pichai announced that Google will open a new office in Toronto next year."
)

for word, tag in predicted_tags:
    print(f"{word:<12}{tag}")

"""
The fine-tuned model should tag `Sundar Pichai` as a person (`B-PER I-PER`),
`Google` as an organization (`B-ORG`) and `Toronto` as a location (`B-LOC`), and
every other word as `O`. Try a few sentences of your own, especially tricky ones
such as names that are also common words, to see where the model struggles.
"""

"""
## Conclusion

In this example, we fine-tuned a pretrained BERT backbone from KerasHub for NER
on the CoNLL 2003 dataset. By adding only a `Dense` head on top of the backbone,
the model goes from random predictions to a strong entity-level F1 score in just
a few epochs.

To improve the results further, you can try a larger backbone from KerasHub,
such as `bert_large_en`, or a different model, such as DeBERTa.
"""
