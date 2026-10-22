# Phase 3: Classification Error and Hierarchy Analysis

## ResNet-18 seed 0

The original ResNet-18 achieved 75.48% fine-class accuracy and 84.59% superclass accuracy on the clean CIFAR-100 test set.

Of 2,452 fine-class errors:

- 911 (37.15%) remained within the correct CIFAR-100 superclass.
- 1,541 (62.85%) crossed into a different superclass.

Frequent directed confusions included:

- oak_tree -> maple_tree: 19
- maple_tree -> oak_tree: 17
- willow_tree -> maple_tree: 15
- boy -> girl: 14
- boy -> man: 14
- baby -> boy: 13

These results show that many of the largest individual error clusters involve semantically similar classes, particularly trees and people, although most errors overall cross superclass boundaries.

## Flat vs. hierarchical classifier heads

Using the same frozen ResNet-18 features:

| Method | Fine accuracy | Superclass accuracy |
| --- | ---: | ---: |
| Original ResNet-18 | 75.48% | 84.59% |
| Flat linear head | 75.28% | 84.41% |
| Coarse-to-fine head | 72.92% | 82.78% |

The flat linear classifier reproduced the original ResNet performance closely.

The coarse-to-fine classifier performed worse than the matched flat linear head, losing 2.36 percentage points of fine-class accuracy and 1.63 percentage points of superclass accuracy. Cross-superclass errors also increased from 1,559 for the flat head to 1,722 for the hierarchical head.

For seed 0, explicitly imposing the CIFAR-100 hierarchy therefore did not improve classification.

## ConvNeXt error patterns

The executed ConvNeXt notebook preserved seed 1 per-class diagnostics and its top directed confusion pairs. The original full 100x100 ConvNeXt confusion matrix artifact was not available locally and was not reconstructed from incomplete information.

ConvNeXt seed 1's most frequent directed errors included:

- oak_tree -> maple_tree: 22
- maple_tree -> oak_tree: 16
- baby -> boy: 10
- boy -> man: 10
- girl -> woman: 10
- pine_tree -> oak_tree: 9
- girl -> boy: 8

Several prominent errors were shared between ResNet and ConvNeXt, including:

- oak_tree -> maple_tree
- maple_tree -> oak_tree
- boy -> man
- baby -> boy
- girl -> woman
- boy -> baby
- worm -> snake
- willow_tree -> maple_tree

Although ConvNeXt has much higher overall CIFAR-100 accuracy, semantically similar classes such as tree species and human age/gender categories remain persistent confusion clusters.

## Limitations

The detailed ResNet analysis reported here uses seed 0, while the recovered ConvNeXt class-error table is from seed 1. Their confusion counts are therefore descriptive and should not be interpreted as a controlled seed-to-seed statistical comparison.

The complete ConvNeXt confusion matrix could not be recovered from the available artifacts, so only preserved class-level and directed-confusion results are reported.
