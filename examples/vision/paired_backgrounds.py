"""
Title: Audit a visual shortcut with paired backgrounds
Author: Poyesh Software
Date created: 2026/12/28
Last modified: 2026/12/28
Description: Measure how often an image classifier changes its answer when only the background changes.
Accelerator: None
"""

"""
## Can the table read the die?

Imagine that an inspection camera photographs a die on one of six colored
tables. By accident, a die showing one usually sits on a red table. We train a
classifier and get a high score on another batch from the same setup. Will it
still work when someone rearranges the tables?

This example makes the shortcut measurable. Each test scene has two views.
We keep every pixel inside the die fixed, change the table, and count which
answers change. We also train a classifier that sees only the table and
another that sees only the die. The controls distinguish information present
in the data from information used by a particular model.

See [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780)
by Geirhos et al. for a broader discussion. We generate the images here with
NumPy, so there is no download. Use Keras 3 with a configured backend,
NumPy and Matplotlib. The small networks run on a CPU.
"""

import keras
from keras import layers
import matplotlib.pyplot as plt
import numpy as np

keras.utils.set_random_seed(42)

"""
## Build the foreground before choosing a table

The class index runs from zero to five and the face value is one larger.
We use six fixed patterns of dots on a 14 by 14 tile. Each tile has a small
translation and its own intensity noise. We give each scene an identifier
and allocate disjoint ranges to training and evaluation. Multiple versions
of one scene always stay together. The underlying dot templates are shared,
so this experiment does not test recognition of unfamiliar dice designs.
"""

palette = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]],
    dtype="float32",
)
patterns = [[4], [0, 8], [0, 4, 8], [0, 2, 6, 8], [0, 2, 4, 6, 8], [0, 2, 3, 5, 6, 8]]


def make_tiles(scene_ids):
    labels = (scene_ids % 6).astype("int32")
    tiles = np.empty((len(labels), 14, 14, 1), dtype="float32")
    for index, scene_id in enumerate(scene_ids):
        generator = np.random.default_rng(int(scene_id))
        tile = generator.uniform(0.82, 1, size=(14, 14))
        top, left = generator.integers(1, 4, size=2)
        for dot in patterns[labels[index]]:
            row = top + 4 * (dot // 3)
            column = left + 4 * (dot % 3)
            tile[row : row + 2, column : column + 2] = 0.05
        tiles[index, :, :, 0] = tile
    return tiles, labels


def place_tiles(tiles, colors):
    images = np.empty((len(colors), 24, 24, 3), dtype="float32")
    images[:] = palette[colors, None, None, :]
    images[:, 5:19, 5:19] = tiles
    return images


train_ids = np.arange(1200)
validation_ids = np.arange(1500, 1800)
test_ids = np.arange(1200, 1500)
assert not np.intersect1d(validation_ids, np.union1d(train_ids, test_ids)).size
validation_tiles, validation_labels = make_tiles(validation_ids)
assert not np.intersect1d(train_ids, test_ids).size
train_tiles, train_labels = make_tiles(train_ids)
test_tiles, test_labels = make_tiles(test_ids)

"""
## Construct a shortcut and an intervention

Within each class, 180 training images use the matching color. The other
20 use the five alternative colors four times each. A model that uses the
matching color as its answer gets exactly 90% on the training set.

For validation we draw 300 other tiles using the same 90% association.
This split monitors the original setting. It would miss the table change.

The two test views represent deliberate extremes. View A always uses the
matching color. View B advances every color by one. Both contain the same
number of images of each class and each color. View A is an easier condition
than the training mixture. Neither test view is an unbiased sample of a
particular real camera.
"""

offsets = np.repeat(np.arange(6), [180, 4, 4, 4, 4, 4])
train_colors = (train_labels + np.repeat(offsets, 6)) % 6
train_images = place_tiles(train_tiles, train_colors)
validation_offsets = np.repeat(np.arange(6), [45, 1, 1, 1, 1, 1])
validation_colors = (validation_labels + np.repeat(validation_offsets, 6)) % 6
validation_images = place_tiles(validation_tiles, validation_colors)
assert np.count_nonzero(validation_colors == validation_labels) == 270
matching = place_tiles(test_tiles, test_labels)
shifted = place_tiles(test_tiles, (test_labels + 1) % 6)
assert np.array_equal(matching[:, 5:19, 5:19], shifted[:, 5:19, 5:19])
assert np.all(np.any(matching[:, 0, 0] != shifted[:, 0, 0], axis=1))
assert np.count_nonzero(train_colors == train_labels) == 1080

figure, axes = plt.subplots(2, 6, figsize=(9, 3))
for row, images in enumerate([matching, shifted]):
    for column in range(6):
        axes[row, column].imshow(images[column], interpolation="nearest")
        axes[row, column].axis("off")
        axes[row, column].set_title(f"{'AB'[row]} · face {column + 1}")
plt.tight_layout()
plt.show()

"""
## Use the same input signature for three different views

A [Cropping2D layer](https://keras.io/api/layers/reshaping_layers/cropping2d/)
can hide parts of an image inside the model. The table control keeps only
the upper four rows. The die control removes five pixels on each side.
Both masks are fixed before training. Each model sees the same examples,
labels and number of epochs. Their flattened inputs have different lengths,
so their parameter counts differ. We do not interpret an accuracy difference
between models as the effect of cropping alone.

Here a dense layer is useful because dot positions are approximately aligned.
We leave the test pairs out of training and use a fixed training schedule.
"""


def train_reader(view):
    inputs = keras.Input(shape=(24, 24, 3))
    visible = inputs
    if view == "table":
        visible = layers.Cropping2D(((0, 20), (0, 0)))(inputs)
    elif view == "die":
        visible = layers.Cropping2D(5)(inputs)
    features = layers.Flatten()(visible)
    features = layers.Dense(48, activation="relu")(features)
    outputs = layers.Dense(6, activation="softmax")(features)
    model = keras.Model(inputs, outputs, name=view)
    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    history = model.fit(
        train_images,
        train_labels,
        validation_data=(validation_images, validation_labels),
        epochs=12,
        batch_size=48,
        verbose=0,
    )
    print(view, "validation accuracy", f"{history.history['val_accuracy'][-1]:.1%}")
    return model


readers = {view: train_reader(view) for view in ["table", "full", "die"]}

"""
## Count transitions for the same scenes

Count a loss when a correct answer becomes wrong and a gain for the reverse.
Subtracting the loss count from the gain count recovers the change in the
number correct. A flip can also be wrong in both views. The two accuracy
numbers alone do not tell us how often predictions changed.

For example, consider two scenes with true labels 1 and 2. Answers [1, 1]
become [2, 2]. The accuracy stays at one half, yet both predictions change.
"""


def compare(expected, before, after):
    correct_before = before == expected
    correct_after = after == expected
    losses = np.count_nonzero(correct_before & ~correct_after)
    gains = np.count_nonzero(~correct_before & correct_after)
    flips = np.count_nonzero(before != after)
    assert correct_after.sum() - correct_before.sum() == gains - losses
    assert flips >= gains + losses
    return int(correct_before.sum()), int(correct_after.sum()), losses, gains, flips


assert compare(np.array([1, 2]), np.array([1, 1]), np.array([2, 2])) == (1, 1, 1, 1, 2)
print("Counts out of", len(test_labels), "paired scenes")
print("Reader     A right   B right   losses     gains     flips")
results = {}
for name, reader in readers.items():
    paired_images = np.concatenate([matching, shifted])
    predictions = reader.predict(paired_images, verbose=0).argmax(axis=1)
    before, after = np.split(predictions, 2)
    results[name] = (before, after)
    counts = compare(test_labels, before, after)
    print(f"{name:8}" + "".join(f"{count:10d}" for count in counts))

assert np.array_equal(*results["die"])

"""
## Inspect a changed prediction

The table-only model is a positive control for a learnable shortcut. The
die-only model must give equal answers because its input after cropping is
identical. It could still be wrong twice. Inspect the full model separately.
Training results can vary across backends and hardware.
"""

before, after = results["full"]
changed = np.flatnonzero(before != after)
if changed.size:
    index = changed[0]
    print("Scene", test_ids[index], "shows", test_labels[index] + 1)
    print("The full model reads", before[index] + 1, "and then", after[index] + 1)
else:
    print("No label flips for this intervention. Scores may still change.")

"""
## What to try next

A flip tells us that changing only the background affected a decision in
this experiment. It does not show that the classifier ignores every dot.
A stable prediction alone does not establish accuracy either.

In a CPU run with the JAX backend the full model reached 90.3% validation
accuracy. All 300 answers were correct on A and all 300 changed to wrong
answers on B. The table control also changed all 300 answers. The cropped
die reader got both views right in every pair. These counts describe one
trained set of models on deliberately extreme synthetic inputs.

To compare training schedules, keep the same first 900 training scenes
and the original test pairs for both runs. For every 150 examples per class
use offset counts [135, 3, 3, 3, 3, 3] in one run and [25, 25, 25, 25, 25, 25]
in the other. Replace the training count check with 810 and 150 matches,
respectively. Keep the validation condition fixed, reset the seed and fit
fresh models for each run. Verify all 36 class and color counts. Does the
full model still flip? For a harder test, compare each tile on all six tables.
Report the fraction of scenes with at least one flip, using scenes rather
than individual images as the unit of analysis.
"""
