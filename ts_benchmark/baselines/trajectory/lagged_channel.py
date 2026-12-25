"""Target-conditioned cross-channel response with explicit lag and reliability."""

import torch
from torch import nn
from torch.nn import functional as F

from ts_benchmark.baselines.dag.layers.TC_EncDec import TemporalCausalityEncoder


LAGS = (0, 1, 2, 4, 8)
MODES = ("sync", "lag", "reliable")


def sparsemax(logits):
    logits = logits - logits.max(dim=-1, keepdim=True).values
    ordered = logits.sort(dim=-1, descending=True).values
    ranks = torch.arange(1, logits.shape[-1] + 1, device=logits.device, dtype=logits.dtype)
    sums = ordered.cumsum(dim=-1) - 1
    size = (ordered * ranks > sums).sum(dim=-1, keepdim=True)
    boundary = sums.gather(-1, size - 1) / size
    return (logits - boundary).clamp_min(0)


def shift_history(values, lag):
    if lag == 0:
        return values
    return F.pad(values, (0, 0, lag, 0))[:, : values.shape[1]]


def rolling_mean(values, width):
    y = F.pad(values.transpose(1, 2), (width // 2, width // 2), mode="replicate")
    return F.avg_pool1d(y, width, stride=1).transpose(1, 2)


def history_state(history):
    mean = history.mean(dim=1)
    scale = history.std(dim=1, unbiased=False).clamp_min(0.05)
    relative = ((history - mean[:, None]) / scale[:, None]).clamp(-10, 10)
    tail = [relative[:, -span:].mean(dim=1) for span in (1, 3, 6, 12, 24)]
    slope = relative[:, -1] - relative[:, -7]
    return torch.cat((mean, scale.log(), *tail, slope), dim=-1).clamp(-10, 10)


def repair_covariates(future, reference, peer_weights, off_diagonal, gate, channel_bias):
    residual = future - reference
    peer = reference + residual.clamp(-10, 10) @ (peer_weights.tanh() * off_diagonal)
    reference_error = residual.clamp(-12, 12)
    peer_error = (future - peer).clamp(-12, 12)
    short, long = (rolling_mean(reference_error, k) for k in (3, 7))
    alone = (reference_error - short).abs()
    other = (reference_error.abs().sum(dim=2, keepdim=True) - reference_error.abs()) / max(
        future.shape[-1] - 1, 1
    )
    features = torch.stack(
        (
            reference_error,
            reference_error.abs(),
            peer_error,
            peer_error.abs(),
            short,
            long,
            short.abs(),
            alone,
            other,
            future.clamp(-12, 12),
        ),
        dim=-1,
    )
    logit = gate(features).squeeze(-1) + channel_bias
    return peer + logit.sigmoid() * (future - peer), logit, peer


class ChannelResponse(nn.Module):
    def __init__(self, config, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown response mode {mode}")
        channels = config.enc_in - 1
        self.mode = mode
        self.channels = channels
        self.horizon = config.pred_len
        self.context = nn.Sequential(
            nn.Linear(8 * config.enc_in, 64), nn.GELU(), nn.Linear(64, 40), nn.LayerNorm(40)
        )
        self.response = nn.Sequential(
            nn.Linear(40 + 4 * channels + 4, 64),
            nn.GELU(),
            nn.Linear(64, 40),
            nn.GELU(),
            nn.Linear(40, 1),
        )
        self.level = nn.Linear(40, 1)
        self.local_skip = nn.Linear(2 * channels, 1, bias=False)
        self.lag_router = nn.Linear(40, channels * len(LAGS))
        if mode == "reliable":
            self.peer_weights = nn.Parameter(torch.zeros(channels, channels))
            self.register_buffer("off_diagonal", 1 - torch.eye(channels), persistent=False)
            self.gate = nn.Sequential(nn.Linear(10, 32), nn.GELU(), nn.Linear(32, 1))
            self.channel_bias = nn.Parameter(torch.zeros(channels))
            nn.init.constant_(self.gate[-1].bias, 2.5)
        lead = torch.linspace(0, 1, config.pred_len)
        self.register_buffer(
            "lead",
            torch.stack((lead, (2 * torch.pi * lead).sin(), (2 * torch.pi * lead).cos()), -1),
            persistent=False,
        )
        with torch.no_grad():
            self.lag_router.weight.mul_(0.05)
            self.lag_router.bias.zero_()
            self.lag_router.bias[:: len(LAGS)] = 0.55
            self.response[-1].weight.mul_(0.1)
            self.level.bias.zero_()
            self.local_skip.weight.zero_()

    def repair(self, future, reference):
        return repair_covariates(
            future, reference, self.peer_weights, self.off_diagonal, self.gate, self.channel_bias
        )

    def forward(self, state, temporal, reference, future):
        context = self.context(state)
        logits = peer = None
        if self.mode == "reliable":
            future, logits, peer = self.repair(future, reference)
        residual = (future - reference).clamp(-12, 12)
        weights = None
        if self.mode == "sync":
            lagged = residual
        else:
            weights = sparsemax(
                self.lag_router(context).reshape(len(state), self.channels, len(LAGS))
            )
            shifted = torch.stack([shift_history(residual, lag) for lag in LAGS], dim=-1)
            lagged = (weights[:, None] * shifted).sum(dim=-1)
        features = torch.cat(
            (
                context[:, None].expand(-1, self.horizon, -1),
                temporal.unsqueeze(-1),
                self.lead.expand(len(state), -1, -1),
                future,
                reference,
                residual,
                lagged,
            ),
            dim=-1,
        )
        linear = self.local_skip(torch.cat((future, lagged), dim=-1)).squeeze(-1)
        forecast = (
            temporal
            + self.level(context)
            + linear
            + self.response(features.clamp(-12, 12)).squeeze(-1)
        )
        return forecast, logits, peer, weights


class LaggedChannelModel(nn.Module):
    def __init__(self, config, mode):
        super().__init__()
        keys = (
            "enc_in",
            "seq_len",
            "pred_len",
            "series_dim",
            "patch_len",
            "stride",
            "d_model",
            "d_ff",
            "n_heads",
            "e_layers",
            "dropout",
            "factor",
            "activation",
            "criterion",
        )
        self.temporal_encoder = TemporalCausalityEncoder(
            **{name: getattr(config, name) for name in keys},
            correlation_fusion=getattr(config, "correlation_fusion", "legacy"),
        )
        self.use_t_exog = config.use_t_exog
        self.response = ChannelResponse(config, mode)

    def forward(self, history, future):
        temporal, reference, _ = self.temporal_encoder(history, None, self.use_t_exog)
        point, logits, peer, weights = self.response(
            history_state(history), temporal[:, :, 0], reference.clamp(-12, 12), future
        )
        return point.unsqueeze(-1), logits, peer, weights
