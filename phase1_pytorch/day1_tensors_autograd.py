import torch

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)

# Tensors
a = torch.tensor([[1., 2.], [3., 4.]])
b = torch.ones(2, 2) * 2
print("a + b:\n", a + b)
print("matmul:\n", a @ b)
print("broadcast row:\n", a + torch.tensor([10., 20.]))

# Manual gradient descent: fit y = 3x + 1
torch.manual_seed(0)
x = torch.linspace(-1, 1, 100)
y = 3 * x + 1 + 0.1 * torch.randn(100)

w = torch.zeros(1, requires_grad=True)
bias = torch.zeros(1, requires_grad=True)
lr = 0.1

for step in range(200):
    pred = w * x + bias
    loss = ((pred - y) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        bias -= lr * bias.grad
    w.grad.zero_()
    bias.grad.zero_()
    if step % 40 == 0:
        print(f"step {step:3d} loss {loss.item():.4f} w {w.item():.3f} b {bias.item():.3f}")

print("final w, b:", w.item(), bias.item())
