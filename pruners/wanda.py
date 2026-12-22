import torch


class Wanda:
    def __init__(self, layer):
        self.layer = layer
        self.scaler_row = torch.zeros(layer.in_features, device=layer.weight.device)
        self.nsamples = 0

    def add_batch(self, inp):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        inp = inp.t()

        self.scaler_row *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp

        inp = inp.type(torch.float32)
        self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2 / self.nsamples

    def prune(self, sparsity):
        weight = self.layer.weight
        W = weight.detach().abs().float()
        X = self.scaler_row.reshape(1, -1).float()
        W_metric = W * torch.sqrt(X)
        num_prune = int(W_metric.shape[1] * sparsity)
        _, indices = torch.topk(W_metric, k=num_prune, dim=-1, largest=False)
        weight.scatter_(1, indices, 0)
