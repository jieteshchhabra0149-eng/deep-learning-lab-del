# Design and viva worksheet

Use this worksheet to prepare your **own** design and explain the code rather than merely submit a repository. The code and example choices are AI-assisted reference implementations; personal design decisions and interpretation are for the student to make. No specific teacher AI policy was available in the screenshot.

| Exercise | What to explain in the viva |
|---|---|
| 1 | Artificial neuron equation, why derivatives matter and why saturating activations make gradients small |
| 2 | Why XOR is not linearly separable, hidden layer, chain rule, numerical gradient check, effect of initialization |
| 3 | Batch/SGD/mini-batch gradient updates; momentum and adaptivity, why validation matters, early stopping and residual skip connections |
| 4 | Kernel/stride/padding output-size formula, convolution vs pooling, classification logits, dataset and model cards |
| 5 | Identity shortcut, normalization, augmentation, frozen vs unfrozen layers, how Grad-CAM uses gradients |
| 6 | Word tokenizer learned only from the training data, local n-grams, global pooling, ablations under spelling corruption |
| 7 | Recurrent hidden state, BPTT across timesteps, finite differences, MFCC and why disjoint speakers matter |
| 8 | LSTM/GRU gates, vanishing/exploding gradients, clipping and packed sequences |
| 9 | GRU patch sequence, learned attention weights sum to one, why patch order can change what a model sees |
| 10 | Q/K/V and scaled dot-product equation, masking of padding, sinusoidal positions, head concatenation, feed-forward/residual block, macro-F1 and GPU memory |

## Your design (fill this out after experimenting)

Repeat for 6, 9, and 10. The optional reference examples can help you compare ideas, but are not evidence that you designed them independently.

1. What problem in the baseline did you notice?
2. What change did you personally choose to make, and why?
3. What metric do you predict will change? Why?
4. Which independent variable changes while the dataset split, seed and training conditions stay constant?
5. What did your actual run show? Include the baseline and extension values; no need to claim improvement if the extension did worse.
6. What would you change next? How would you test the idea more rigorously?
