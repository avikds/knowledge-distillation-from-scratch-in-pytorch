# Results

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
