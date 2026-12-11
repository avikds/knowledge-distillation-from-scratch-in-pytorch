# Knowledge Distillation from Scratch in PyTorch

Distilling the Knowledge in a Neural Network (Hinton, Vinyals and Dean, 2015), rebuilt in PyTorch on MNIST. You write the softmax with a temperature, the soft targets of a single model and of an ensemble, the cross-entropy against soft targets and its gradient, and the paper's combined loss: soft targets at a high temperature, scaled by T squared, plus a small weight on the true labels. You check that in the high-temperature limit distillation becomes matching logits. Then you train a large teacher regularized with dropout, max-norm weight constraints and images jittered by up to two pixels, and a small student twice: once on the hard labels and once on the teacher's soft targets. The distilled student makes far fewer test errors, and the gap grows when the student sees only 3% of the data. Last, you remove every 3 from the transfer set, find that the student can still recognize 3s once the bias of the 3 output is raised, and repeat the test with a transfer set that holds only 7s and 8s.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** softmax_with_temperature
- [x] **2.** ensemble_soft_targets
- [x] **3.** soft_cross_entropy
- [x] **4.** distillation_loss
- [x] **5.** logit_matching_gradients
- [x] **6.** jitter_images
- [x] **7.** MLP
- [x] **8.** train_hard
- [x] **9.** train_distilled
- [x] **10.** errors_by_class
- [x] **11.** best_bias_shift

## Results

```
MNIST: 10000 training images, 2000 validation, 10000 test

[1] teacher 784-400-400-10 with dropout, max-norm and jitter: 316 test errors

[2] student 784-100-100-10, no regularization (89,610 parameters)
    trained on the hard labels:          475 test errors
    distilled at T = 1    (hard weight 0.1): 452 test errors
    distilled at T = 20   (hard weight 0.1): 430 test errors

[3] distance between the exact soft gradient and the logit-matching gradient (relative):
    T = 1: 6.910, T = 5: 0.845, T = 20: 0.399, T = 100: 0.087

[4] only 300 images (3%), teacher still trained on all 10,000:
    hard labels 2031 test errors, soft targets 1327 test errors

[5] transfer set without a single 3 (8968 images)
    732 test errors, 400 of them on the 1010 test 3s
    3-bias raised by 2.0 (chosen on validation): 522 test errors, 130 on 3s, so 87.1% of the 3s are right

[6] transfer set of 7s and 8s only (2014 images): 42.9% test errors
    biases of 7 and 8 shifted by -4.0 (chosen on validation): 23.2% test errors
```
