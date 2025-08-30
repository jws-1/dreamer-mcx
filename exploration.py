import torch
import numpy as np
from torch import nn
from torch import distributions as torchd
import math

import models
import networks
import tools


class Random(nn.Module):
    def __init__(self, config, act_space):
        super(Random, self).__init__()
        self._config = config
        self._act_space = act_space

    def actor(self, feat):
        if self._config.actor["dist"] == "onehot":
            return tools.OneHotDist(
                torch.zeros(
                    self._config.num_actions, device=self._config.device
                ).repeat(self._config.envs, 1)
            )
        else:
            return torchd.independent.Independent(
                torchd.uniform.Uniform(
                    torch.tensor(
                        self._act_space.low, device=self._config.device
                    ).repeat(self._config.envs, 1),
                    torch.tensor(
                        self._act_space.high, device=self._config.device
                    ).repeat(self._config.envs, 1),
                ),
                1,
            )

    def train(self, start, context, data):
        return None, {}


class Plan2Explore(nn.Module):
    def __init__(self, config, world_model, reward):
        super(Plan2Explore, self).__init__()
        self._config = config
        self._use_amp = True if config.precision == 16 else False
        self._reward = reward
        self._behavior = models.ImagBehavior(config, world_model)
        self.actor = self._behavior.actor
        if config.dyn_discrete:
            feat_size = config.dyn_stoch * config.dyn_discrete + config.dyn_deter
            stoch = config.dyn_stoch * config.dyn_discrete
        else:
            feat_size = config.dyn_stoch + config.dyn_deter
            stoch = config.dyn_stoch
        size = {
            "embed": world_model.embed_size,
            "stoch": stoch,
            "deter": config.dyn_deter,
            "feat": config.dyn_stoch + config.dyn_deter,
        }[self._config.disag_target]
        kw = dict(
            inp_dim=feat_size
            + (
                config.num_actions if config.disag_action_cond else 0
            ),  # pytorch version
            shape=size,
            layers=config.disag_layers,
            units=config.disag_units,
            act=config.act,
        )
        self._networks = nn.ModuleList(
            [networks.MLP(**kw) for _ in range(config.disag_models)]
        )
        kw = dict(wd=config.weight_decay, opt=config.opt, use_amp=self._use_amp)
        self._expl_opt = tools.Optimizer(
            "explorer",
            self._networks.parameters(),
            config.model_lr,
            config.opt_eps,
            config.grad_clip,
            **kw,
        )

    def train(self, start, context, data):
        with tools.RequiresGrad(self._networks):
            metrics = {}
            stoch = start["stoch"]
            if self._config.dyn_discrete:
                stoch = torch.reshape(
                    stoch, (stoch.shape[:-2] + ((stoch.shape[-2] * stoch.shape[-1]),))
                )
            target = {
                "embed": context["embed"],
                "stoch": stoch,
                "deter": start["deter"],
                "feat": context["feat"],
            }[self._config.disag_target]
            inputs = context["feat"]
            if self._config.disag_action_cond:
                inputs = torch.concat(
                    [inputs, torch.tensor(data["action"], device=self._config.device)],
                    -1,
                )
            metrics.update(self._train_ensemble(inputs, target))
        metrics.update(self._behavior._train(start, self._intrinsic_reward)[-1])
        return None, metrics

    def _intrinsic_reward(self, feat, state, action):
        inputs = feat
        if self._config.disag_action_cond:
            inputs = torch.concat([inputs, action], -1)
        preds = torch.cat(
            [head(inputs, torch.float32).mode()[None] for head in self._networks], 0
        )
        disag = torch.mean(torch.std(preds, 0), -1)[..., None]
        if self._config.disag_log:
            disag = torch.log(disag)
        reward = self._config.expl_intr_scale * disag
        if self._config.expl_extr_scale:
            reward += self._config.expl_extr_scale * self._reward(feat, state, action)
        return reward

    def _train_ensemble(self, inputs, targets):
        with torch.amp.autocast(self._config.device, enabled=self._use_amp):
            if self._config.disag_offset:
                targets = targets[:, self._config.disag_offset :]
                inputs = inputs[:, : -self._config.disag_offset]
            targets = targets.detach()
            inputs = inputs.detach()
            preds = [head(inputs) for head in self._networks]
            likes = torch.cat(
                [torch.mean(pred.log_prob(targets))[None] for pred in preds], 0
            )
            loss = -torch.mean(likes)
        metrics = self._expl_opt(loss, self._networks.parameters())
        return metrics


class Correction(nn.Module):
    def __init__(self, config, world_model, imag_behavior):
        super(Correction, self).__init__()
        self._config = config
        self._world_model = world_model
        self._imag_behavior = imag_behavior
        self._use_amp = True if config.precision == 16 else False
        if config.dyn_discrete:
            feat_size = config.dyn_stoch * config.dyn_discrete + config.dyn_deter
            stoch = config.dyn_stoch * config.dyn_discrete
        else:
            feat_size = config.dyn_stoch + config.dyn_deter
            stoch = config.dyn_stoch
        deter = config.dyn_deter

        deter_layers = []
        deter_layers.append(
            nn.Linear(feat_size + config.num_actions, config.dyn_hidden, bias=False)
        )
        if config.norm:
            deter_layers.append(nn.LayerNorm(config.dyn_hidden, eps=1e-03))
        deter_layers.append(getattr(nn, config.act)())
        deter_layers.append(nn.Linear(config.dyn_hidden, deter))
        self._deter_layers = nn.Sequential(*deter_layers)
        self._deter_layers.apply(tools.weight_init)

        stoch_layers = []
        stoch_layers.append(
            nn.Linear(feat_size + config.num_actions, config.dyn_hidden, bias=False)
        )
        if config.norm:
            stoch_layers.append(nn.LayerNorm(config.dyn_hidden, eps=1e-03))
        stoch_layers.append(getattr(nn, config.act)())
        self._stoch_layers = nn.Sequential(*stoch_layers)
        self._stoch_layers.apply(tools.weight_init)

        if config.dyn_discrete:
            obs_layer = nn.Linear(config.dyn_hidden, stoch)
            obs_layer.apply(tools.uniform_weight_init(1.0))
            self._stoch_layers.append(obs_layer)
        else:
            obs_layer = nn.Linear(config.dyn_hidden, 2 * stoch)
            obs_layer.apply(tools.uniform_weight_init(1.0))
            self._stoch_layers.append(obs_layer)

        self._models = nn.ModuleList([self._deter_layers, self._stoch_layers])

        kw = dict(
            wd=config.weight_decay,
            opt=config.opt,
            use_amp=self._use_amp,
            clip=config.grad_clip,
            eps=config.opt_eps,
        )
        self._correction_opt = tools.Optimizer(
            "correction",
            self._models.parameters(),
            config.correction_lr,
            **kw,
        )
        print(
            f"Optimizer correction_opt has {sum(param.numel() for param in self._models.parameters())} variables."
        )

        self._num_updates = 0

    def _compute_stoch_loss(self, inputs, stoch_targets):
        stoch_logits = self._stoch_layers(inputs)
        dist = self.get_dist(stoch_logits)

        if self._config.correction_use_kl:
            target_dist = self.get_dist(stoch_targets)
            kl_loss = torch.distributions.kl.kl_divergence(target_dist, dist)
            return torch.clip(kl_loss, self._config.kl_free)

        return -dist.log_prob(stoch_targets)

    def _compute_deter_loss(self, inputs, deter_targets):
        deter = self._deter_layers(inputs)
        return nn.functional.mse_loss(deter, deter_targets)

    def _update_metrics(
        self,
        metrics,
        ratio,
        metric_mean,
        metric_min,
        metric_max,
        stoch_loss,
        deter_loss,
    ):
        metrics["incorrect_ratio"] = ratio
        metrics[f"mean_{self._config.correct_pred_method}"] = metric_mean
        metrics[f"min_{self._config.correct_pred_method}"] = metric_min
        metrics[f"max_{self._config.correct_pred_method}"] = metric_max
        if stoch_loss is not None:
            metrics["stoch_loss"] = stoch_loss.item()
        if deter_loss is not None:
            metrics["deter_loss"] = deter_loss.item()

    def train(self, start, context, data):
        with tools.RequiresGrad(self._models):
            (
                inputs,
                stoch_targets,
                deter_targets,
                ratio,
                metric_mean,
                metric_min,
                metric_max,
            ) = self.get_inputs_and_targets(start, context, data)
            metrics = {}

            if inputs.numel() == 0:
                stoch_loss = None
                deter_loss = None
            else:
                with torch.amp.autocast(self._config.device, enabled=self._use_amp):
                    stoch_loss = self._compute_stoch_loss(inputs, stoch_targets)
                    deter_loss = self._compute_deter_loss(inputs, deter_targets)
                    loss = stoch_loss + deter_loss
                metrics = self._correction_opt(loss, self._models.parameters())
                self._num_updates += 1

            self._update_metrics(
                metrics,
                ratio,
                metric_mean,
                metric_min,
                metric_max,
                stoch_loss,
                deter_loss,
            )
            return None, metrics

    def _get_stoch_targets(self, start, context):
        if self._config.correction_use_kl:
            stoch_targets = context["post_dist"].base_dist.logits
        else:
            stoch_targets = start["stoch"]

        if self._config.dyn_discrete:
            stoch_targets = torch.reshape(
                stoch_targets,
                (
                    stoch_targets.shape[:-2]
                    + ((stoch_targets.shape[-2] * stoch_targets.shape[-1]),)
                ),
            )

        return stoch_targets

    def _construct_inputs(self, context, data):
        actions = torch.tensor(data["action"], device=self._config.device)
        return torch.cat([context["feat"], actions], dim=-1)

    def get_inputs_and_targets(self, start, context, data):
        stoch_targets = self._get_stoch_targets(start, context)
        deter_targets = start["deter"]
        inputs = self._construct_inputs(context, data)
        inputs = inputs[:, :-1, ...]
        stoch_targets = stoch_targets[:, 1:, ...]
        deter_targets = deter_targets[:, 1:, ...]

        k = int(self._config.correct_pred_threshold)
        kl = context["kl"]
        kl = kl[:, 1:, ...]
        flat_kl = kl.reshape(-1)
        topk_vals, topk_indices = torch.topk(flat_kl, k)
        mask = torch.zeros_like(flat_kl, dtype=torch.bool)
        mask[topk_indices] = True
        mask = mask.view(kl.shape)

        inputs = inputs[mask]
        stoch_targets = stoch_targets[mask]
        deter_targets = deter_targets[mask]
        ratio = (mask.sum() / mask.numel()).item()

        return (
            inputs.detach(),
            stoch_targets.detach(),
            deter_targets.detach(),
            ratio,
            topk_vals.mean().item(),
            topk_vals.min().item(),
            topk_vals.max().item(),
        )

    def get_dist(self, x):
        if self._config.dyn_discrete:
            return torchd.independent.Independent(
                tools.OneHotDist(x, unimix_ratio=self._config.unimix_ratio), 1
            )
        else:
            mean, std = torch.split(x, [self._config.dyn_stoch] * 2, -1)
            mean = {
                "none": lambda: mean,
                "tanh5": lambda: 5.0 * torch.tanh(mean / 5.0),
            }[self._config.dyn_mean_act]()
            std = {
                "softplus": lambda: torch.softplus(std),
                "abs": lambda: torch.abs(std + 1),
                "sigmoid": lambda: torch.sigmoid(std),
                "sigmoid2": lambda: 2 * torch.sigmoid(std / 2),
            }[self._config.dyn_std_act]()
            return tools.ContDist(
                torchd.independent.Independent(torchd.normal.Normal(mean, std), 1)
            )

    def step(self, feat, action):
        x = torch.concat([feat, action], dim=-1)
        stoch = self._stoch_layers(x)
        deter = self._deter_layers(x)
        stoch_dist = self.get_dist(stoch)

        return stoch_dist, deter

    def expected_value(self, stoch_dist, deter):
        S = self._config.exp_value_num_samples
        B = deter.shape[0]

        stoch_samples = stoch_dist.sample((S,))  # (S, B, ...)

        if self._config.dyn_discrete and list(stoch_samples.shape[-2:]) == [
            self._config.dyn_stoch,
            self._config.dyn_discrete,
        ]:
            stoch_samples = stoch_samples.reshape(
                *stoch_samples.shape[:-2],
                self._config.dyn_stoch * self._config.dyn_discrete,
            )  # (S, B, flat_stoch)

        deter = deter.unsqueeze(0).expand(S, B, -1)  # (S, B, deter_dim)
        samples = torch.cat([stoch_samples, deter], dim=-1)  # (S, B, latent_dim)

        value_input = samples.reshape(S * B, -1)  # (S*B, latent_dim)
        value_out = self._imag_behavior.value(value_input).mode()  # (S*B,)
        value_out = value_out.reshape(S, B)  # (S, B)

        return value_out.mean(dim=0)  # (B,)

    def _get_non_greedy_actions(self, greedy):
        greedy_action = torch.argmax(greedy).item()
        return [
            torch.nn.functional.one_hot(
                torch.tensor(a, dtype=int), self._config.num_actions
            )
            .unsqueeze(0)
            .to(self._config.device)
            .float()
            for a in range(self._config.num_actions)
            if a != greedy_action
        ]

    def _evaluate_expected_value_discrete(self, feat, actions):
        with torch.no_grad():
            priors = [self.step(feat, action) for action in actions]
            values = [
                self.expected_value(stoch_dist, deter) for stoch_dist, deter in priors
            ]
        best_idx = torch.tensor(values).argmax().item()
        return actions[best_idx], *priors[best_idx], values[best_idx], None

    def _evaluate_angelic_discrete(self, feat, actions):
        threshold = self._config.angelic_threshold
        device = self._config.device
        num_samples = self._config.exp_value_num_samples

        def filter_valid_samples(actions, priors, samples):
            filtered = [
                (a, p, s) for a, p, s in zip(actions, priors, samples) if s.numel() > 0
            ]
            return zip(*filtered) if filtered else ([], [], [])

        with torch.no_grad():
            priors = [
                self.step(feat, torch.tensor(action, device=device))
                for action in actions
            ]

        # Sample from priors and apply threshold masks
        stoch_samples = [stoch.sample((num_samples,)) for stoch, _ in priors]
        masks = [
            stoch.log_prob(sample).exp() >= threshold
            for (stoch, _), sample in zip(priors, stoch_samples)
        ]
        filtered_samples = [sample[mask] for sample, mask in zip(stoch_samples, masks)]

        # Combine stochastic + deterministic for each sample
        samples = [
            torch.cat([stoch, deter.expand(stoch.shape[0], 1, -1)], dim=-1)
            for stoch, (_, deter) in zip(filtered_samples, priors)
        ]

        # Filter out any that ended up empty
        actions, priors, samples = filter_valid_samples(actions, priors, samples)

        if not actions:
            return None, None, None, None

        V = lambda x: self._imag_behavior.value(x).mode()

        prior_samples = [
            torch.cat([samples, deter.unsqueeze(0).expand(sample.shape[0], 1, -1)])
            for sample, (_, deter) in zip(prior_samples, priors)
        ]
        values = [V(ps).squeeze() for ps in prior_samples]

        best_sample_idx = [torch.argmax(v) for v in values]
        selected_values = [values[i][idx] for i, idx in enumerate(best_sample_idx)]

        best_idx = torch.tensor(selected_values).argmax().item()
        best_feat = prior_samples[best_idx][best_sample_idx[best_idx]]
        best_action = actions[best_idx]
        best_dist, best_deter = priors[best_idx]

        return best_action, best_dist, best_deter, selected_values[best_idx], best_feat

    def _evaluate_expected_value_cont(self, feat, greedy):
        """
        feat: (N, feat_dim)
        greedy: (N, action_dim)
        """

        def objective(a):  # a: (N, action_dim)
            stoch_dist, deter = self.step(feat, a)
            v = self.expected_value(stoch_dist, deter)  # returns (N,)
            return v, {"dist": stoch_dist, "deter": deter}

        best_action, best_value, info = tools.maximize_action(
            objective,
            greedy,
            self._config.correction_optim_action_steps,
            self._config.correction_optim_action_lr,
        )
        return best_action, info["dist"], info["deter"], None, best_value

    def _evaluate_angelic_cont(self, feat, greedy):
        def objective(a):
            stoch_dist, deter = self.step(feat, a.to(self._config.device).unsqueeze(0))
            stoch_samples = stoch_dist.sample((self._config.exp_value_num_samples,))
            mask = (
                stoch_dist.log_prob(stoch_samples).exp()
                >= self._config.angelic_threshold
            )
            stoch_samples = stoch_samples[mask]
            samples = torch.cat(
                [stoch_samples, deter.expand(stoch_samples.shape[0], 1, -1)], dim=-1
            )
            if samples.numel() == 0:
                return None, {"infeasible": True}
            values = self._imag_behavior.value(samples).mode()
            best_sample_idx = torch.argmax(values)
            best_value = values[best_sample_idx]
            best_feat = samples[best_sample_idx]
            return best_value, {"dist": stoch_dist, "deter": deter, "feat": best_feat}

        best_action, best_value, info = tools.maximize_action(
            objective,
            greedy,
            self._config.correction_optim_action_steps,
            self._config.correction_optim_action_lr,
        )

        return best_action, info["dist"], info["deter"], info["feat"], best_value

    def actor(self, feat):
        with torch.no_grad():
            greedy = self._imag_behavior.actor(feat).mode()

        info = {}
        N = feat.shape[0]

        explore = (torch.rand(N, device=feat.device) < self._config.expl_rate) & (
            self._num_updates > 0
        )

        best_action = greedy.clone()

        with torch.no_grad():
            state = self._world_model.dynamics.get_state(feat)
            prior = self._world_model.dynamics.img_step(state, greedy)
            prior_dist = self._world_model.dynamics.get_dist(prior)
            values = self.expected_value(prior_dist, prior["deter"])

        if self._config.actor["dist"] == "onehot":
            raise NotImplementedError

        if self._config.correction_method == "expectation":
            if explore.any():
                feat_explore = feat[explore]
                greedy_explore = greedy[explore]

                best_a, _, _, _, best_val = self._evaluate_expected_value_cont(
                    feat_explore, greedy_explore
                )

                values_explore = values[explore]
                improved = best_val > values_explore

                updated_actions = best_a[improved]
                indices = explore.nonzero(as_tuple=True)[0][improved]

                best_action[indices] = updated_actions

        elif self._config.correction_method == "angelic":
            raise NotImplementedError

        return tools.Deterministic(best_action), info


class OMBRL(nn.Module):

    def __init__(self, config, world_model, reward):
        super(OMBRL, self).__init__()
        self._config = config
        self._use_amp = True if config.precision == 16 else False
        self._reward = reward
        self._world_model = world_model
        self._behavior = models.ImagBehavior(config, world_model)
        self.actor = self._behavior.actor

        assert config.dyn_discrete

        feat_size = config.dyn_stoch * config.dyn_discrete + config.dyn_deter

        kw = dict(
            inp_dim=feat_size + config.num_actions,
            shape=feat_size,
            layers=config.disag_layers,
            units=config.disag_units,
            act=config.act,
        )
        self._networks = nn.ModuleList(
            [networks.MLP(**kw) for _ in range(config.disag_models)]
        )
        kw = dict(wd=config.weight_decay, opt=config.opt, use_amp=self._use_amp)
        self._expl_opt = tools.Optimizer(
            "explorer",
            self._networks.parameters(),
            config.model_lr,
            config.opt_eps,
            config.grad_clip,
            **kw,
        )

    def train(self, start, context, data):

        data = self._world_model.preprocess(data)
        embed = self._world_model.encoder(data)
        post, _ = self._world_model.dynamics.observe(
            embed, data["action"], data["is_first"], sample=False
        )
        feat = self._world_model.dynamics.get_feat(post)

        with tools.RequiresGrad(self._networks):
            metrics = {}
            inputs = torch.concat([feat, data["action"]], -1)
            target = feat
            metrics.update(self._train_ensemble(inputs, target))
        metrics.update(self._behavior._train(post, self._intrinsic_reward)[-1])
        return None, metrics

    def _train_ensemble(self, inputs, targets):
        with torch.amp.autocast(self._config.device, enabled=self._use_amp):
            if self._config.disag_offset:
                targets = targets[:, self._config.disag_offset :]
                inputs = inputs[:, : -self._config.disag_offset]
            targets = targets.detach()
            inputs = inputs.detach()
            preds = [head(inputs) for head in self._networks]
            likes = torch.cat(
                [torch.mean(pred.log_prob(targets))[None] for pred in preds], 0
            )
            loss = -torch.mean(likes)
        metrics = self._expl_opt(loss, self._networks.parameters())
        return metrics

    def _intrinsic_reward(self, feat, state, action):
        inputs = torch.concat([feat, action], -1)
        preds = torch.cat(
            [head(inputs, torch.float32).mode()[None] for head in self._networks], 0
        )
        disag = torch.mean(torch.std(preds, 0), -1)[..., None]
        if self._config.disag_log:
            disag = torch.log(disag)
        reward = self._reward(feat, state, action) + (
            self._config.expl_intr_scale * disag
        )
        return reward
