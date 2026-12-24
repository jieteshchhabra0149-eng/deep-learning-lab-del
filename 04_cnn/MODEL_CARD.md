# Model card: BasicCNN (educational)
- **Task:** classify 32×32 RGB images into the ten CIFAR-10 classes.
- **Model:** three 3×3 convolution/ReLU/2×2 max-pooling stages, one fully connected classifier.
- **Training:** stratified seed-controlled subset of CIFAR-10 training split; Adam with cross-entropy and fixed [-1,1] normalization; disjoint validation split.
- **Evaluation:** balanced held-out subset of official test split; measured accuracy, loss, sample counts and parameters in [results/metrics.json](results/metrics.json).
- **Intended use:** educational illustration, not consequential decisions.
- **Limitations:** small sample count, brief training, low-resolution images, one seed. Distribution and label limitations affect generalization. Do not infer performance beyond the evaluation subset.
- **Artifacts:** code and measured results only; raw dataset and weights not redistributed.
