import torch
import torch.nn as nn
from attack.utils import *
from attack.base import Attack
import torch.nn.functional as F
import numpy as np


class TEM(Attack):
    def __init__(self, model, epsilon=16/255, epoch=10, alpha=2/255, decay=1., xi=3, num_neighbor = 20, Lambda = 0,
                 targeted=False, random_start=False, norm='lf', device=None, method='tem', ensemble=False, **kwargs):
        super().__init__(method, model, epsilon, targeted, random_start, norm, device)
        self.epoch = epoch if epoch is not None else 10
        self.decay = decay
        self.num_neighbor = num_neighbor
        self.Lambda = Lambda
        if alpha is not None:
            self.alpha = alpha
        self.xi = xi * self.epsilon
        self.ensemble = ensemble


    def _calculate_multi_model_gradient(self, data, delta, label):
        average_gradient = torch.zeros_like(delta).to(self.device)
        # var_gradient = torch.zeros_like(delta).to(self.device)
        for _ in range(self.num_neighbor):
            # randomly sampling form neighborhood
            adv_near = data + delta + torch.zeros_like(delta).uniform_(-self.xi, self.xi).to(self.device)
            cur_logits = []
            backward_logits = []
            forward_logits = []
            for k in range(self.model.len):
                # Calculate the gradient of the adv_near
                _cur_logits = self.model.models[k](adv_near)
                cur_logits.append(_cur_logits)
                loss = self.get_ce_loss(_cur_logits, label)

                _cur_gradient = self.get_grad(loss, delta, retain_graph=True)
                # cur_gradients.append(_cur_gradient)
                # Calculate the worst-case perturbations
                backward_point = self.transform(adv_near + self.alpha * (-_cur_gradient / (torch.abs(_cur_gradient).mean(dim=(1, 2, 3), keepdim=True))))
                _backward_logits = self.model(backward_point)
                backward_logits.append(_backward_logits)

                # Calculate the best-case perturbations
                forward_point = self.transform(adv_near + self.alpha * (_cur_gradient / (torch.abs(_cur_gradient).mean(dim=(1, 2, 3), keepdim=True))))
                _forward_logits = self.model(forward_point)
                forward_logits.append(_forward_logits)

            ens_logits = torch.stack(cur_logits, dim=0).mean(0)
            ens_loss = self.get_ce_loss(ens_logits, label)

            # ens_gradient = self.get_grad(ens_loss, delta, retain_graph=True)

            dis_backward_logits = torch.stack(backward_logits, dim=0).mean(0)
            dis_backward_loss = self.get_ce_loss(dis_backward_logits, label)

            dis_forward_logits = torch.stack(forward_logits, dim=0).mean(0)
            dis_forward_loss = self.get_ce_loss(dis_forward_logits, label)

            dis_loss = dis_backward_loss + dis_forward_loss

            loss = ens_loss + self.Lambda * dis_loss
            average_gradient += self.get_grad(loss, delta)

            # var_gradient += torch.stack(cur_gradients, dim=0).mean(0) - ens_gradient

        return average_gradient /self.num_neighbor


    def _calculate_single_model_gradient(self, data, delta, label):
        average_gradient = torch.zeros_like(delta).to(self.device)
        # var_gradient = torch.zeros_like(delta).to(self.device)
        for _ in range(self.num_neighbor):
            # randomly sampling form neighborhood
            adv_near = data + delta + torch.zeros_like(delta).uniform_(-self.xi, self.xi).to(self.device)

            cur_logits = self.model(adv_near)
            loss = self.get_ce_loss(cur_logits, label)
            cur_gradient = self.get_grad(loss, delta, retain_graph=True)

            # backward_point = self.transform(adv_near + self.alpha * (
            #             -cur_gradient / (torch.abs(cur_gradient).mean(dim=(1, 2, 3), keepdim=True))))
            # backward_logits = self.model(backward_point)
            #
            # forward_point = self.transform(adv_near + self.alpha * (
            #             cur_gradient / (torch.abs(cur_gradient).mean(dim=(1, 2, 3), keepdim=True))))
            # forward_logits = self.model(forward_point)
            #
            # ensemble_logits = torch.stack([cur_logits, self.Lambda *backward_logits, self.Lambda *forward_logits],
            #                               dim=0).mean(0)
            # loss = self.get_ce_loss(ensemble_logits, label)
            # average_gradient += self.get_grad(loss, delta)

            average_gradient += cur_gradient

        return average_gradient / self.num_neighbor


    def forward(self, data, label, **kwargs):
        data = data.clone().detach().to(self.device)
        label = label.clone().detach().to(self.device)

        # Initialize adversarial perturbation
        momentum, pre_var_gradient = 0., 0.
        delta = self.init_delta(data)

        for _ in range(self.epoch):
            # averaged_gradient, cur_var_gradient = self._calculate_gradient(data, delta, label)
            #
            # # Calculate the momentum
            # momentum = self.get_momentum(averaged_gradient + pre_var_gradient, momentum)
            #
            # pre_var_gradient = cur_var_gradient
            if self.ensemble:
                averaged_gradient = self._calculate_multi_model_gradient(data, delta, label)

            else:
                averaged_gradient = self._calculate_single_model_gradient(data, delta, label)
            #
            momentum = self.get_momentum(averaged_gradient, momentum)
            # Update adversarial perturbation
            delta = self.update_delta(delta, data, momentum, self.alpha)

        return delta.detach()


    def get_logits_by_model_k(self, x, k):
        """
        The inference stage, which should be overridden when the attack need to change the models (e.g., ensemble-model attack, ghost, etc.) or the input (e.g. DIM, SIM, etc.)
        """
        return self.model.models[k](x)



