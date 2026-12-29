import torch
import torch.nn as nn

torch.manual_seed(0)
x = torch.linspace(-1, 1, 100).unsqueeze(1)
y = 3 * x + 1 + 0.1 * torch.randn_like(x)

model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
opt = torch.optim.SGD(model.parameters(), lr=0.1)

for step in range(200):
    pred = model(x)
    loss = loss_fn(pred, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 40 == 0:
        print(f"step {step:3d} loss {loss.item():.4f}")

print("w:", model.weight.item(), "b:", model.bias.item())

# Part 2: logistic regression on a 2D toy classification problem
torch.manual_seed(1)
n = 200
x0 = torch.randn(n, 2) + torch.tensor([-1.5, -1.5])
x1 = torch.randn(n, 2) + torch.tensor([1.5, 1.5])
X = torch.cat([x0, x1])
Y = torch.cat([torch.zeros(n), torch.ones(n)]).unsqueeze(1)

clf = nn.Linear(2, 1)
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(clf.parameters(), lr=0.05)

for epoch in range(100):
    logits = clf(X)
    loss = loss_fn(logits, Y)
    opt.zero_grad()
    loss.backward()
    opt.step()

acc = ((clf(X) > 0).float() == Y).float().mean().item()
print(f"logistic loss {loss.item():.4f} accuracy {acc:.3f}")
