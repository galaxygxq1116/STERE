"""Roll a latent trajectory with a separate model for exogenous observations."""

import torch
from torch import nn
from torch.nn import functional as F

from ts_benchmark.baselines.trajectory.lagged_channel import history_state


MODES = ("latent_raw", "latent_filtered")


def causal_average(values, width):
    previous = F.pad(values.transpose(1, 2), (width, 0))[:, :, :-1]
    return F.avg_pool1d(previous, width, stride=1).transpose(1, 2)


def latent_rollout(drive, decay):
    """Solve state[t] = decay * state[t-1] + drive[t] from a zero initial state."""
    horizon = drive.shape[1]
    fft_size = 1 << (2 * horizon - 2).bit_length()
    lags = torch.arange(horizon, device=drive.device, dtype=drive.dtype)
    kernel = decay[:, None, :].pow(lags[None, :, None])
    transformed = torch.fft.rfft(drive.transpose(1, 2).contiguous(), n=fft_size)
    response = torch.fft.rfft(kernel.transpose(1, 2).contiguous(), n=fft_size)
    return torch.fft.irfft(transformed * response, n=fft_size)[..., :horizon].transpose(1, 2)


class LatentWorldModel(nn.Module):
    def __init__(self, history, horizon, series, period, mode):
        super().__init__()
        if mode not in MODES or not 1 <= period <= history:
            raise ValueError(f"Invalid mode or season length: {mode}, {period}")
        self.mode = mode
        self.period = period
        self.horizon = horizon
        channels = series - 1
        self.history_projection = nn.Linear(history, 24)
        self.encoder = nn.Sequential(
            nn.Linear(32 * series, 96), nn.LayerNorm(96), nn.GELU(), nn.Linear(96, 64), nn.GELU()
        )
        self.lead_embedding = nn.Parameter(torch.randn(horizon, 12) * 0.10)
        self.prior = nn.Sequential(
            nn.Linear(64 + 3 * series + 12, 72), nn.GELU(), nn.Linear(72, 40)
        )
        self.level = nn.Linear(64, 1)
        self.season_target = nn.Linear(64, 3)
        self.exog_prior = nn.Linear(40, channels)
        self.peer_weights = nn.Parameter(torch.zeros(channels, channels))
        self.register_buffer("off_diagonal", 1 - torch.eye(channels), persistent=False)
        self.sensor = nn.Sequential(nn.Linear(9, 32), nn.GELU(), nn.Linear(32, 1))
        self.channel_bias = nn.Parameter(torch.full((channels,), 2.0))
        self.impulse = nn.Sequential(nn.Linear(40 + 3 * channels, 64), nn.GELU(), nn.Linear(64, 40))
        self.persistence = nn.Linear(64, 40)
        self.decoder = nn.Sequential(nn.Linear(40, 48), nn.GELU(), nn.Linear(48, 1))
        with torch.no_grad():
            self.persistence.weight.mul_(0.1)
            self.persistence.bias.copy_(torch.linspace(-3.8, 4.5, 40))
            self.exog_prior.weight.mul_(0.1)
            self.exog_prior.bias.zero_()
            self.level.weight.mul_(0.1)
            self.level.bias.zero_()
            self.decoder[-1].weight.mul_(0.1)
            self.decoder[-1].bias.zero_()

    def initialize(self, history):
        initial, _, _ = self.initialize_components(history)
        return initial

    def initialize_components(self, history, *, horizon=None, normalization=None):
        history_length = history.shape[1]
        max_history = self.history_projection.in_features
        length = self.horizon if horizon is None else horizon
        if not self.period <= history_length <= max_history or not 1 <= length <= self.horizon:
            raise ValueError("Initial history or forecast length is outside the model capacity")
        if normalization is None:
            mean = history.mean(1, keepdim=True)
            scale = history.std(1, unbiased=False, keepdim=True).clamp_min(0.15)
        else:
            mean, scale = normalization
            if mean.shape != history[:, :1].shape or scale.shape != mean.shape:
                raise ValueError("Expected one location and scale per window and channel")
            scale = scale.clamp_min(0.15)
        normalized = ((history - mean) / scale).clamp(-12, 12)
        projection = normalized.transpose(1, 2)
        if history_length < max_history:
            projection = F.pad(projection, (max_history - history_length, 0))
        return self._assemble(
            history,
            mean,
            scale,
            projection,
            history_state(history),
            self._phases(normalized, length),
            length,
        )

    def _phases(self, normalized, length):
        history = normalized
        leads = torch.arange(length, device=history.device)
        period = self.period
        last = normalized[:, -period:][:, leads % period]
        cycles = min(history.shape[1] // period, 7)
        seasonal = (
            normalized[:, -cycles * period :]
            .reshape(len(history), cycles, period, -1)
            .mean(1)[:, leads % period]
        )
        longer = period * cycles
        lagged = normalized[:, -longer:][:, leads % longer]
        phases = torch.stack((last, seasonal, lagged), dim=-1)
        return phases

    def _assemble(self, history, mean, scale, projection, summary, phases, length):
        embedded = self.history_projection(projection).flatten(1)
        context = self.encoder(torch.cat((embedded, summary), dim=-1))
        last, seasonal = phases[..., 0], phases[..., 1]
        prior = self.prior(
            torch.cat(
                (
                    context[:, None].expand(-1, length, -1),
                    phases.flatten(2),
                    self.lead_embedding[None, :length].expand(len(history), -1, -1),
                ),
                dim=-1,
            )
        )
        season = (phases[:, :, 0] * self.season_target(context).softmax(-1)[:, None]).sum(-1)
        target_level = self.level(context) + season
        reference = 0.5 * (last[:, :, 1:] + seasonal[:, :, 1:]) + self.exog_prior(prior)
        decay = 0.01 + 0.985 * self.persistence(context).sigmoid()
        return (mean, scale, prior, target_level, reference, decay), context, season

    def observe(self, initialized, future):
        mean, scale, _, _, reference, _ = initialized
        observation = (future - mean[:, :, 1:]) / scale[:, :, 1:]
        error = (observation - reference).clamp(-24, 24)
        short, long = (causal_average(error, span) for span in (3, 7))
        peer = error @ (self.peer_weights.tanh() * self.off_diagonal)
        peer = peer.clamp(-12, 12)
        expected = reference + 0.50 * short + 0.20 * long + peer
        disagreement = (observation - expected).clamp(-24, 24)
        features = torch.stack(
            (
                error,
                error.abs(),
                disagreement,
                disagreement.abs(),
                short,
                long,
                peer,
                (short - long).abs(),
                reference,
            ),
            dim=-1,
        )
        logits = self.sensor(features.clamp(-12, 12)).squeeze(-1) + self.channel_bias
        trust = logits.sigmoid()
        repaired = expected + trust * (observation - expected)
        return observation, repaired, logits

    def forced_state(self, initialized, effective, logits):
        _, _, prior, _, reference, decay = initialized
        trust = logits.sigmoid()
        drive = self.impulse(
            torch.cat(
                (prior, (effective - reference).clamp(-12, 12), effective.clamp(-12, 12), trust),
                dim=-1,
            )
        ).tanh()
        return prior + latent_rollout(drive * (1 - decay[:, None]).sqrt(), decay)

    def forecast(self, initialized, future):
        mean, scale, _, target_level, reference, _ = initialized
        observation, repaired, logits = self.observe(initialized, future)
        effective = repaired if self.mode == "latent_filtered" else observation
        state = self.forced_state(initialized, effective, logits)
        forecast = (target_level + self.decoder(state).squeeze(-1)) * scale[:, :, 0] + mean[:, :, 0]
        repaired = repaired * scale[:, :, 1:] + mean[:, :, 1:]
        reference = reference * scale[:, :, 1:] + mean[:, :, 1:]
        return forecast[:, :, None], logits, repaired, reference, state

    def forward(self, history, future):
        return self.forecast(self.initialize(history), future)
