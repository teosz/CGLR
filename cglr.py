"""CGLR: a Consistency-Gated Learning-Rate controller wrapped around Adam.

CGLR maintains a single global scale L (initialized to L0)
and takes ordinary Adam steps of size

    eta_t = L * s_t,

where s_t is an optional external schedule multiplier (the param group's
``lr``, 1.0 by default, so any torch scheduler composes as usual).

Over a trailing window of m steps it computes, from the realized parameter
updates delta_1..delta_m and the window-mean training loss:

    r      = || x_end - x_anchor ||          net displacement
    S      = sum_t || delta_t ||^2           step energy
    d_hat  = (r^2 - S) / (2 r)               distance estimate
    P      = sqrt(m S)                       path-length scale

and declares the window *consistent* when d_hat >= tau * P.  At each
window boundary the gate updates the scale:

    consistent and loss descended  ->  L <- min(2 L, eta_max)
    inconsistent or loss ascended  ->  L <- L / 2
    otherwise                      ->  hold

Loss descent/ascent is judged against the previous window's mean with a
small hysteresis band: descended if mean < (1 - eps_down) * prev, ascended
if mean > (1 + eps_up) * prev.

Controller constants (single set, used unchanged across all benchmark
tasks of the paper):  m = 32, tau = (8 m)^{-1/2} = 1/16, L0 = 1e-4,
eta_max = 3e-3, eps_down = 1e-3, eps_up = 2 * eps_down.

Usage:
    opt = CGLR(model.parameters())
    ...
    loss = criterion(model(x), y)
    loss.backward()
    opt.step(loss=loss.item())
    opt.zero_grad()
"""
import math

import torch


class CGLR(torch.optim.Optimizer):
    def __init__(self, params, L0=1e-4, eta_max=3e-3, m=32, tau=None,
                 betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 eps_down=1e-3, eps_up=None):
        if tau is None:
            tau = 1.0 / math.sqrt(8 * m)
        if eps_up is None:
            eps_up = 2.0 * eps_down
        defaults = dict(lr=1.0,
                        betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        g0 = self.param_groups[0]
        g0.update(L=L0, L_min=L0 * 1e-6, eta_max=eta_max, m=m, tau=tau,
                  eps_down=eps_down, eps_up=eps_up)
        # window accumulators
        self._t = 0            # global step count (Adam bias correction)
        self._win_i = 0        # steps taken in the current window
        self._S = 0.0          # sum of realized squared step norms
        self._loss_sum = 0.0
        self._loss_n = 0
        self._prev_mean_loss = None

    @property
    def scale(self):
        """Current global scale L (the controlled quantity)."""
        return self.param_groups[0]['L']

    @torch.no_grad()
    def step(self, closure=None, loss=None):
        """One Adam step at eta = L * s_t; closes the window every m steps.

        Pass the current minibatch loss (a float) so the gate can read the
        window trend; with ``closure`` the returned loss is used instead.
        """
        if closure is not None:
            with torch.enable_grad():
                loss = float(closure())
        if loss is not None:
            self._loss_sum += float(loss)
            self._loss_n += 1

        g0 = self.param_groups[0]
        self._t += 1
        b1, b2 = g0['betas']
        bc1 = 1.0 - b1 ** self._t
        bc2 = 1.0 - b2 ** self._t

        step_sq = 0.0
        for group in self.param_groups:
            eta = g0['L'] * group['lr']
            wd = group['weight_decay']
            eps = group['eps']
            for p in group['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                if 'anchor' not in st:
                    st['anchor'] = p.detach().clone()
                    st['exp_avg'] = torch.zeros_like(p)
                    st['exp_avg_sq'] = torch.zeros_like(p)
                g = p.grad
                st['exp_avg'].mul_(b1).add_(g, alpha=1 - b1)
                st['exp_avg_sq'].mul_(b2).addcmul_(g, g, value=1 - b2)
                upd = (st['exp_avg'] / bc1) / ((st['exp_avg_sq'] / bc2).sqrt() + eps)
                if wd > 0.0:
                    upd = upd + wd * p.detach()   # decoupled weight decay
                p.add_(upd, alpha=-eta)
                step_sq += float(upd.pow(2).sum()) * eta * eta
        self._S += step_sq

        self._win_i += 1
        if self._win_i >= g0['m']:
            self._close_window()
        return loss

    @torch.no_grad()
    def _close_window(self):
        g0 = self.param_groups[0]

        # window geometry on the realized trajectory
        r_sq = 0.0
        for group in self.param_groups:
            for p in group['params']:
                st = self.state.get(p)
                if st and 'anchor' in st:
                    r_sq += float((st['anchor'] - p.detach()).pow(2).sum())
        r = math.sqrt(r_sq)
        d_hat = (r_sq - self._S) / (2.0 * r) if r > 0.0 else -1.0
        P = math.sqrt(g0['m'] * self._S) if self._S > 0.0 else 0.0
        consistent = d_hat >= g0['tau'] * P

        # window loss trend with hysteresis
        mean_loss = self._loss_sum / max(self._loss_n, 1)
        prev = self._prev_mean_loss
        if prev is None:
            trend = 0
        elif mean_loss < prev * (1.0 - g0['eps_down']):
            trend = 1        # descended
        elif mean_loss > prev * (1.0 + g0['eps_up']):
            trend = -1       # ascended
        else:
            trend = 0        # hold band

        # the gate
        if consistent and trend > 0:
            g0['L'] = min(2.0 * g0['L'], g0['eta_max'])
        elif (not consistent) or trend < 0:
            g0['L'] = max(0.5 * g0['L'], g0['L_min'])

        # reset the window
        self._prev_mean_loss = mean_loss
        self._loss_sum = 0.0
        self._loss_n = 0
        self._S = 0.0
        self._win_i = 0
        for group in self.param_groups:
            for p in group['params']:
                st = self.state.get(p)
                if st and 'anchor' in st:
                    st['anchor'].copy_(p.detach())
