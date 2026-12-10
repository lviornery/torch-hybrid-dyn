import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as TF
from torch import nn

if TYPE_CHECKING:
    from typing import Literal

    from .sindy_library import SINDYFunctionDict


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 0,
        hidden_depth: int = 0,
        act=nn.LeakyReLU,
    ):
        super().__init__()
        if input_dim == 0:
            self.constant = True
            self.param = nn.Parameter(torch.rand(output_dim) - 0.5)
        else:
            self.constant = False
            if hidden_depth == 0:
                mods = [nn.Linear(input_dim, output_dim)]
            else:
                mods = [nn.Linear(input_dim, hidden_dim), act()]
                for _ in range(hidden_depth - 1):
                    mods.append(nn.Linear(hidden_dim, hidden_dim))
                    if act is not None:
                        mods.append(act())
                mods.append(nn.Linear(hidden_dim, output_dim))
            self.net = nn.Sequential(*mods)
        self.weightVecList = [
            l.weight.view(-1) for l in self.net if isinstance(l, nn.Linear)
        ]

    def zero_last_layer(self):
        if not self.constant:
            with torch.no_grad():
                *_, last_module = self.net
                last_module.weight.data = torch.zeros_like(last_module.weight.data)

    def forward(self, tensor_input) -> torch.Tensor:
        if self.constant:
            return self.param
        else:
            return self.net(tensor_input)

    def evaluate_complexity(self) -> torch.Tensor:
        return torch.mean(torch.abs(torch.cat(self.weightVecList)))


class SLLMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dims: list[int],
        hidden_dim: int = 0,
        hidden_depth: int = 0,
        divergence_depth: int = -1,
        act=nn.LeakyReLU,
    ):
        super().__init__()

        # no point having multiple layers of net if there's no input, so just learn each output as a constant in that case
        if input_dim == 0:
            self.constant = True
            self.params = nn.ParameterList(
                [
                    torch.rand(output_dim) - 0.5 if output_dim > 0 else None
                    for output_dim in output_dims
                ]
            )
        else:
            self.constant = False
            # if there are no hidden layers, just wire each output up to the appropriate number of inputs
            if hidden_dim == 0:
                self.nets = nn.ModuleList(
                    [
                        nn.Linear(input_dim, output_dim) if output_dim > 0 else None
                        for output_dim in output_dims
                    ]
                )
            else:
                # divergence depth can be between 0 and the number of hidden layers
                divergence_depth = max(divergence_depth, hidden_depth)
                if divergence_depth < 0:
                    divergence_depth = max(hidden_depth - divergence_depth, 0)
                # if divergence is supposed to be immediate and there are hidden layers, skip the preliminary stuff and
                # initialize the divergence list with an input map to the hidden layer size
                if divergence_depth == 0:
                    base = []
                    for _ in output_dims:
                        if act is None:
                            extensions = [
                                [nn.Linear(input_dim, hidden_dim)] for _ in output_dims
                            ]
                        else:
                            extensions = [
                                [nn.Linear(input_dim, hidden_dim), act()]
                                for _ in output_dims
                            ]
                else:
                    base = [nn.Linear(input_dim, hidden_dim)]
                    if act is not None:
                        base.append(act())
                    # if we have exactly one layer of hidden network that diverges on output wiring, special-case that
                    if hidden_depth == 1:
                        extensions = [
                            [nn.Linear(hidden_dim, output_dim)]
                            for output_dim in output_dims
                        ]
                    else:
                        # make converged layers up to the divergence depth
                        for _ in range(divergence_depth - 1):
                            base.append(nn.Linear(hidden_dim, hidden_dim))
                            if act is not None:
                                base.append(act())
                        # calculate remaining hidden layers and populate them for each output
                        remaining_hidden_layers = hidden_depth - divergence_depth
                        extensions = []
                        for output_dim in output_dims:
                            if output_dim > 0:
                                i_ext = []
                                for _ in range(remaining_hidden_layers):
                                    i_ext.append(nn.Linear(hidden_dim, hidden_dim))
                                    if act is not None:
                                        i_ext.append(act())
                                i_ext.append(nn.Linear(hidden_dim, output_dim))
                            else:
                                i_ext = None
                            extensions.append(i_ext)
                self.nets = nn.ModuleList(
                    [
                        nn.Sequential(*(base + i_ext)) if i_ext is not None else None
                        for i_ext in extensions
                    ]
                )
        self.netWeightVecList = [
            [l.weight.view(-1) for l in net if isinstance(l, nn.Linear)]
            for net in self.nets
        ]

    def zero_last_layer(self):
        if not self.constant:
            with torch.no_grad():
                for net in self.nets:
                    if net is not None:
                        *_, last_module = net
                        last_module.weight.data = torch.zeros_like(
                            last_module.weight.data
                        )

    def forward(self, tensor_input: torch.Tensor, index: int) -> torch.Tensor:
        if self.constant:
            return self.params[index]
        else:
            if self.nets[index] is None:
                return None
            else:
                return self.nets[index](tensor_input)

    def evaluate_complexity(self, index=None) -> torch.Tensor:
        if index is None:
            return torch.mean(
                torch.stack(
                    [
                        torch.mean(torch.abs(torch.cat(netWeightVec)))
                        for netWeightVec in self.netWeightVecList
                    ]
                )
            )
        else:
            return torch.mean(torch.abs(torch.cat(self.netWeightVecList[index])))


class SINDyFunctionEvaluator(nn.Module):
    def __init__(
        self,
        dict,
        complexity_parameter_type: Literal["overall", "functional"]
        | None = "functional",
        cull_thresh: float = 0.01,
    ):
        super().__init__()
        self.output_dim = dict.out_dim
        self.dict_fn = dict.dictionary_function
        # function eval scheme is each output, then each function
        self.param = nn.Parameter(torch.rand(dict.param_size) - 0.5)

        self.weights = nn.Parameter(torch.rand(self.output_dim, dict.output_size) - 0.5)
        self.overallComplexityWeight = (
            nn.Parameter(torch.ones(1))
            if complexity_parameter_type == "overall"
            else None
        )
        self.functionComplexityWeights = (
            nn.Parameter(torch.ones_like(self.weights))
            if complexity_parameter_type == "functional"
            else None
        )
        self.cull_thresh = cull_thresh

    def forward(self, tensor_input: torch.Tensor):
        return torch.sum(
            torch.mul(self.dict_fn(tensor_input, self.param), self.weights), -1
        )

    def cull_weights(self, cull_thresh=None):
        if cull_thresh is None:
            if self.cull_thresh is None:
                return
            cull_thresh = self.cull_thresh
        self.weights[torch.abs(self.weights) < cull_thresh] = 0.0

    def evaluate_complexity(self) -> torch.Tensor:
        if self.overallComplexityWeight is not None:
            return torch.nn.functional.softplus(self.overallComplexityWeight) * torch.mean(
                torch.abs(self.weights)
            )
        elif self.functionComplexityWeights is not None:
            return torch.mean(
                torch.nn.functional.softplus(self.functionComplexityWeights) * torch.abs(self.weights)
            )
        else:
            return torch.mean(torch.abs(self.weights))


class SINDyWithResidualEstimator(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        sindy_dict: SINDYFunctionDict,
        sindy_complexity_parameter_type: Literal["overall", "functional"]
        | None = "functional",
        sindy_cull_thresh: float = 0.01,
        residual_hidden_dim: int = 0,
        residual_hidden_depth: int = 0,
        residual_act=nn.LeakyReLU,
    ):
        super().__init__()

        self.sindy_net = SINDyFunctionEvaluator(
            sindy_dict,
            complexity_parameter_type=sindy_complexity_parameter_type,
            cull_thresh=sindy_cull_thresh,
        )
        self.res_net = MLP(
            input_dim,
            output_dim,
            residual_hidden_dim,
            residual_hidden_depth,
            residual_act,
        )

    def forward(self, tensor_input: torch.Tensor):
        return self.sindy_net(tensor_input) + self.res_net(tensor_input)

    def evaluate_complexity(self) -> torch.Tensor:
        return self.sindy_net.evaluate_complexity() + self.res_net.evaluate_complexity()

    def cull_weights(self):
        self.sindy_net.cull_weights()

    def zero_last_layer(self):
        self.res_net.zero_last_layer()


class ParallelSINDyWithResidualEstimators(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dims: list[int],
        sindy_dicts: list[SINDYFunctionDict],
        use_sll: bool,
        sindy_complexity_parameter_type: Literal["overall", "functional"]
        | None = "functional",
        sindy_cull_thresh: float = 0.01,
        residual_hidden_dim: int = 0,
        residual_hidden_depth: int = 0,
        residual_divergence_depth: int = -1,
        residual_act=nn.LeakyReLU,
    ):
        super().__init__()

        self.sindy_nets = nn.ModuleList(
            [
                SINDyFunctionEvaluator(
                    sindy_dict,
                    complexity_parameter_type=sindy_complexity_parameter_type,
                    cull_thresh=sindy_cull_thresh,
                )
                for sindy_dict in sindy_dicts
            ]
        )

        self.sll = use_sll

        if self.sll:
            self.res_net = SLLMLP(
                input_dim,
                output_dims,
                hidden_dim=residual_hidden_dim,
                hidden_depth=residual_hidden_depth,
                divergence_depth=residual_divergence_depth,
                act=residual_act,
            )
        else:
            self.res_nets = nn.ModuleList(
                [
                    MLP(
                        input_dim,
                        output_dim,
                        hidden_dim=residual_hidden_dim,
                        hidden_depth=residual_hidden_depth,
                        act=residual_act,
                    )
                    for output_dim in output_dims
                ]
            )

    def forward(self, tensor_input: torch.Tensor, index: int):
        if self.sll:
            return self.sindy_nets[index](tensor_input) + self.res_net(
                tensor_input, index
            )
        else:
            return self.sindy_nets[index](tensor_input) + self.res_nets[index](
                tensor_input
            )

    def evaluate_complexity(self, index=None) -> torch.Tensor:
        if index is None:
            sindy_complexity = torch.mean(
                torch.stack(
                    [sindy_net.evaluate_complexity() for sindy_net in self.sindy_nets]
                )
            )
            if self.sll:
                res_complexity = self.res_net.evaluate_complexity()
            else:
                res_complexity = torch.mean(
                    torch.stack(
                        [res_net.evaluate_complexity() for res_net in self.res_nets]
                    )
                )
        else:
            sindy_complexity = self.sindy_nets[index].evaluate_complexity()
            if self.sll:
                res_complexity = self.res_net.evaluate_complexity(index)
            else:
                res_complexity = self.res_nets[index].evaluate_complexity()
        return sindy_complexity + res_complexity

    def cull_weights(self):
        for sindy_net in self.sindy_nets:
            sindy_net.cull_weights()

    def zero_last_layer(self):
        if self.sll:
            self.res_net.zero_last_layer()
        else:
            for res_net in self.res_nets:
                res_net.zero_last_layer()


class FunctionalMLP(nn.Module):
    def __init__(
        self, input_dim: int, output_dim: int, hidden_dim=0, hidden_depth=0, act=nn.ReLU
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.hidden_depth = hidden_depth
        if act is not None:
            self.act = act()
        else:
            self.act = None
        # layer_tuples consists of a list whose entries are 3-tuples (a,b,c)
        # a is a 2-tuple whose entries are the start and end indices of the layer's weights
        # b is a 2-tuple whose entries are the start and end indices of the layer's biases
        # c is a 2-tuple holding the shape of the weight tensor
        if self.hidden_depth == 0:
            self.layer_tuples = [
                (
                    (0, self.output_dim * self.input_dim),
                    (self.output_dim * self.input_dim, -1),
                    (self.output_dim, self.input_dim),
                )
            ]
        else:
            self.layer_tuples = (
                [
                    (
                        (0, self.hidden_dim * self.input_dim),
                        (
                            self.hidden_dim * self.input_dim,
                            self.hidden_dim * (self.input_dim + 1),
                        ),
                        (self.hidden_dim, self.input_dim),
                    )
                ]
                + [
                    (
                        (
                            self.hidden_dim * (self.input_dim + 1)
                            + (self.hidden_dim * (self.hidden_dim + 1)) * (i - 1),
                            self.hidden_dim * (self.input_dim + 1)
                            + (self.hidden_dim * self.hidden_dim) * i
                            + self.hidden_dim * (i - 1),
                        ),
                        (
                            self.hidden_dim * (self.input_dim + 1)
                            + (self.hidden_dim * self.hidden_dim) * i
                            + self.hidden_dim * (i - 1),
                            self.hidden_dim * (self.input_dim + 1)
                            + (self.hidden_dim * (self.hidden_dim + 1)) * i,
                        ),
                        (self.hidden_dim, self.hidden_dim),
                    )
                    for i in range(1, self.hidden_depth)
                ]
                + [
                    (
                        (
                            self.hidden_dim * (self.input_dim + 1)
                            + (self.hidden_dim * (self.hidden_dim + 1))
                            * (self.hidden_depth - 1),
                            self.hidden_dim * (self.input_dim + 1)
                            + (self.hidden_dim * (self.hidden_dim + 1))
                            * (self.hidden_depth - 1)
                            + self.output_dim * self.hidden_dim,
                        ),
                        (
                            self.hidden_dim * (self.input_dim + 1)
                            + (self.hidden_dim * (self.hidden_dim + 1))
                            * (self.hidden_depth - 1)
                            + self.output_dim * self.hidden_dim,
                            -1,
                        ),
                        (self.output_dim, self.hidden_dim),
                    )
                ]
            )
        self.weight_indices = [t[0] for t in self.layer_tuples]

    def forward(
        self, tensor_input: torch.Tensor, model_params: torch.Tensor
    ) -> torch.Tensor:
        net_result = tensor_input
        for layer_tuple in self.layer_tuples:
            net_result = TF.linear(
                net_result,
                torch.reshape(
                    model_params[layer_tuple[0][0] : layer_tuple[0][1]], layer_tuple[2]
                ),
                model_params[layer_tuple[1][0] : layer_tuple[1][1]],
            )
        return net_result

    def export_init_params(self) -> torch.Tensor:
        with torch.no_grad():
            param_list = []
            for layer_tuple in self.layer_tuples:
                input_size_sqrt = 2 * math.sqrt(layer_tuple[2][1])
                weight = torch.rand(layer_tuple[2][0] * layer_tuple[2][1]) - 0.5
                bias = (
                    torch.rand(layer_tuple[2][0]) * input_size_sqrt
                    - input_size_sqrt / 2
                )
                param_list.extend([weight, bias])
            params = torch.cat(param_list)
            self.n_params = params.size(dim=0)
        params.requires_grad_()
        return params

    def evaluate_complexity(self, model_params: torch.Tensor) -> torch.Tensor:
        return torch.mean(
            torch.abs(
                torch.cat([model_params[it[0] : it[1]] for it in self.weight_indices])
            )
        )


class FunctionalSINDyFunctionEvaluator(nn.Module):
    def __init__(
        self,
        dict,
        complexity_parameter_type: Literal["overall", "functional"]
        | None = "functional",
        cull_thresh=0.01,
    ):
        super().__init__()
        self.output_dim = dict.out_dim
        self.dict_fn = dict.dictionary_function
        # function eval scheme is each output, then each function
        self.function_param_size = dict.param_size

        self.weight_size = (self.output_dim, dict.output_size)
        self.weight_reduced_size = self.weight_size[0] * self.weight_size[1]
        self.overallComplexityWeight = (
            nn.Parameter(torch.ones(1))
            if complexity_parameter_type == "overall"
            else None
        )
        self.functionComplexityWeights = (
            nn.Parameter(torch.ones(self.weight_size))
            if complexity_parameter_type == "functional"
            else None
        )
        self.cull_thresh = cull_thresh

    def forward(self, tensor_input: torch.Tensor, model_params: torch.Tensor):
        weights = model_params[: self.weight_reduced_size].reshape(self.weight_size)
        params = model_params[self.weight_reduced_size :]
        return torch.sum(torch.mul(self.dict_fn(tensor_input, params), weights), -1)

    def export_init_params(self) -> torch.Tensor:
        with torch.no_grad():
            params = (
                torch.rand(
                    self.weight_reduced_size + self.function_param_size,
                    requires_grad=True,
                )
                - 0.5
            )
            self.n_params = params.size(dim=0)
        params.requires_grad_()
        return params

    def cull_weights(
        self, model_params: torch.Tensor, cull_thresh=None
    ) -> torch.Tensor:
        weights = model_params[: self.weight_reduced_size].reshape(self.weight_size)
        if cull_thresh is None:
            if self.cull_thresh is None:
                return
            cull_thresh = self.cull_thresh
        weights[torch.abs(weights) < cull_thresh] = 0.0
        model_params[: self.weight_reduced_size] = weights.reshape(-1)
        return model_params

    def evaluate_complexity(self, model_params: torch.Tensor) -> torch.Tensor:
        weights = model_params[: self.weight_reduced_size].reshape(self.weight_size)
        if self.overallComplexityWeight is not None:
            return torch.nn.functional.softplus(self.overallComplexityWeight) * torch.mean(
                torch.abs(weights)
            )
        elif self.functionComplexityWeights is not None:
            return torch.mean(
                torch.nn.functional.softplus(self.functionComplexityWeights) * torch.abs(weights)
            )
        else:
            return torch.mean(torch.abs(weights))


class FunctionalSINDyWithResidualEstimator(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        sindy_dict: SINDYFunctionDict,
        sindy_complexity_parameter_type: Literal["overall", "functional"]
        | None = "functional",
        sindy_cull_thresh=0.01,
        residual_hidden_dim=0,
        residual_hidden_depth=0,
        residual_act=nn.LeakyReLU,
    ):
        super().__init__()

        self.sindy_net = FunctionalSINDyFunctionEvaluator(
            sindy_dict,
            complexity_parameter_type=sindy_complexity_parameter_type,
            cull_thresh=sindy_cull_thresh,
        )
        self.res_net = FunctionalMLP(
            input_dim,
            output_dim,
            residual_hidden_dim,
            residual_hidden_depth,
            residual_act,
        )

    def forward(self, tensor_input: torch.Tensor, model_params: torch.Tensor):
        sindy_params = model_params[: self.sindy_net.n_params]
        res_net_params = model_params[self.sindy_net.n_params :]
        return self.sindy_net(tensor_input, sindy_params) + self.res_net(
            tensor_input, res_net_params
        )

    def export_init_params(self) -> torch.Tensor:
        with torch.no_grad():
            sindy_params = self.sindy_net.export_init_params()
            res_net_params = self.res_net.export_init_params()
            all_params = torch.cat((sindy_params, res_net_params))
        all_params.requires_grad_()
        return all_params

    def evaluate_complexity(self, model_params: torch.Tensor) -> torch.Tensor:
        sindy_params = model_params[: self.sindy_net.n_params]
        res_net_params = model_params[self.sindy_net.n_params :]
        return self.sindy_net.evaluate_complexity(
            sindy_params
        ) + self.res_net.evaluate_complexity(res_net_params)

    def cull_weights(self, model_params):
        return self.sindy_net.cull_weights(model_params)
