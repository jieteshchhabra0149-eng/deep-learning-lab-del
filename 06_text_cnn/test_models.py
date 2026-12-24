"""Quick tests for model shape, padding, and differentiability."""
import torch
from experiment import MeanPool, MultiKernelCNN, make_vocab, tensorize

def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    train = [(0, "hello there"), (1, "hello world")]
    vocab = make_vocab(train, 10)
    assert "validation" not in vocab
    x, y = tensorize([(0, ""), (1, "hello world")], vocab, 8).tensors
    assert x.shape == (2, 8) and y.tolist() == [0, 1]
    assert x[0,0].item() == 1
    short = torch.tensor([[2,3,4,0]])
    long = torch.tensor([[2,3,4,0,0,0,0,0]])
    for model in (MeanPool(8, 16, 4), MultiKernelCNN(8, 16, 4, 4),
                  MultiKernelCNN(8, 16, 4, 4, gated=True)):
        model.eval()
        a,b = model(short), model(long)
        assert a.shape == (1,4) and torch.allclose(a,b,atol=1e-6)
        model.train()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print("PASS: vocabulary isolation, empty text handling, padding invariance, logits shape, and finite gradients for all three models.")

if __name__ == "__main__":
    main()
