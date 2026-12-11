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

---

Built on Deep-ML.
