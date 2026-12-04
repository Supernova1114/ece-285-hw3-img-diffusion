import copy
import torch
import torch.nn.functional as F


class Diffusion:
    """Gaussian diffusion with a linear beta schedule (DDPM, Ho et al. 2020).

    Training uses the simplified eps-prediction objective. Sampling supports
    full ancestral DDPM sampling and deterministic DDIM sampling (Song et al. 2021)
    on a subsequence of timesteps.
    """

    def __init__(self, timesteps, beta_start, beta_end, device):
        self.timesteps = timesteps
        self.device = device

        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])
        posterior_var = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)

        def to(x):
            return x.float().to(device)

        self.betas = to(betas)
        self.alpha_bar = to(alpha_bar)
        self.sqrt_alpha_bar = to(torch.sqrt(alpha_bar))
        self.sqrt_one_minus_alpha_bar = to(torch.sqrt(1.0 - alpha_bar))
        self.sqrt_recip_alpha_bar = to(torch.sqrt(1.0 / alpha_bar))
        self.sqrt_recipm1_alpha_bar = to(torch.sqrt(1.0 / alpha_bar - 1.0))
        self.posterior_log_var = to(torch.log(torch.cat([posterior_var[1:2], posterior_var[1:]])))
        self.posterior_coef1 = to(betas * torch.sqrt(alpha_bar_prev) / (1.0 - alpha_bar))
        self.posterior_coef2 = to((1.0 - alpha_bar_prev) * torch.sqrt(alphas) / (1.0 - alpha_bar))

    def extract(self, a, t):
        return a[t][:, None, None, None]

    def q_sample(self, x0, t, noise):
        return self.extract(self.sqrt_alpha_bar, t) * x0 + self.extract(self.sqrt_one_minus_alpha_bar, t) * noise

    def loss(self, model, x0):
        t = torch.randint(0, self.timesteps, (x0.size(0),), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        pred = model(xt, t)
        return F.mse_loss(pred.float(), noise)

    def predict_eps(self, model, x, t):
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.device.type == "cuda"):
            eps = model(x, t)
        return eps.float()

    @torch.no_grad()
    def ddpm_sample(self, model, noise, save_every=None):
        x = noise
        traj = []
        for i in reversed(range(self.timesteps)):
            t = torch.full((x.size(0),), i, device=x.device, dtype=torch.long)
            eps = self.predict_eps(model, x, t)
            x0 = self.extract(self.sqrt_recip_alpha_bar, t) * x - self.extract(self.sqrt_recipm1_alpha_bar, t) * eps
            x0 = x0.clamp(-1.0, 1.0)
            mean = self.extract(self.posterior_coef1, t) * x0 + self.extract(self.posterior_coef2, t) * x
            if i > 0:
                x = mean + torch.exp(0.5 * self.extract(self.posterior_log_var, t)) * torch.randn_like(x)
            else:
                x = mean
            if save_every is not None and (i % save_every == 0):
                traj.append(x.clone())
        return x, traj

    @torch.no_grad()
    def ddim_sample(self, model, noise, steps, eta=0.0, save_every=None):
        seq = torch.linspace(0, self.timesteps - 1, steps).round().long().tolist()
        x = noise
        traj = []
        for j in reversed(range(len(seq))):
            i = seq[j]
            t = torch.full((x.size(0),), i, device=x.device, dtype=torch.long)
            ab = self.alpha_bar[i]
            ab_prev = self.alpha_bar[seq[j - 1]] if j > 0 else torch.tensor(1.0, device=x.device)
            eps = self.predict_eps(model, x, t)
            x0 = (x - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(ab)
            x0 = x0.clamp(-1.0, 1.0)
            eps = (x - torch.sqrt(ab) * x0) / torch.sqrt(1.0 - ab)
            sigma = eta * torch.sqrt((1.0 - ab_prev) / (1.0 - ab) * (1.0 - ab / ab_prev))
            x = torch.sqrt(ab_prev) * x0 + torch.sqrt(1.0 - ab_prev - sigma ** 2) * eps
            if eta > 0 and j > 0:
                x = x + sigma * torch.randn_like(x)
            if save_every is not None and (j % save_every == 0):
                traj.append(x.clone())
        return x, traj

    @torch.no_grad()
    def sample(self, model, noise, steps=None, save_every=None):
        was_training = model.training
        model.eval()
        if steps is None or steps >= self.timesteps:
            x, traj = self.ddpm_sample(model, noise, save_every)
        else:
            x, traj = self.ddim_sample(model, noise, steps, save_every=save_every)
        if was_training:
            model.train()
        return x.clamp(-1.0, 1.0), traj


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1.0 - self.decay)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)
