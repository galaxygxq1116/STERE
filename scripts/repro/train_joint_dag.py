import torch


class Batches:
    def __init__(self, values, config, device):
        self.values = torch.as_tensor(values, dtype=torch.float32, device=device)
        self.lookback = torch.arange(-config.seq_len, 0, device=device)
        self.leads = torch.arange(config.pred_len, device=device)
        self.device = device

    def tensors(self, origins):
        origins = torch.as_tensor(origins, device=self.device)[:, None]
        history = self.values[origins + self.lookback]
        future = self.values[origins + self.leads]
        return history, future[:, :, 1:].contiguous(), future[:, :, 0]
