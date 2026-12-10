import math

import torch


# Functions should be defined for a single output but able to acommodate batched inputs
def get_function_data(function_id):
    if function_id.startswith("poly"):
        polyspec = function_id.removeprefix("poly_")
        n_deg = int(polyspec[0])
        inter = polyspec[2:] == "inter"
        return PolyFunctionData(n_deg, inter)
    match function_id:
        case "sin":
            return FunctionData(
                lambda x, p: torch.sin(x * p[0] + p[1]),
                2,
                ouputs_by_input_multiple=1,
            )
        case "log":
            return FunctionData(
                lambda x, p: torch.log(torch.nn.functional.softplus(x + p[0])),
                1,
                ouputs_by_input_multiple=1,
            )
        case "exp":
            return FunctionData(
                lambda x, p: torch.exp(x * p[0]),
                1,
                ouputs_by_input_multiple=1,
            )


class SINDYFunctionDict:
    def __init__(self, func_specs: list[str], in_dim: int, out_dim: int):

        self.func_list = []
        self.in_dim = in_dim
        self.out_dim = out_dim
        for f in func_specs:
            fdata = get_function_data(f)
            fdata.make_callable(self.in_dim, self.out_dim)
            self.func_list.append(fdata)
        self.assign_p_selectors()
        self.get_per_output_vector_size()
        self.get_full_param_size()

        def f(x, p):
            # hstack for the function dict, normal-stack for each output
            return torch.cat([f.callable_fun(x, p) for f in self.func_list], -1)

        self.dictionary_function = f

    def assign_p_selectors(self):
        # track an offset in the p-vector to select from
        offset = 0
        for f in self.func_list:
            # polynomials and None entries don't have parameters, skip em
            if isinstance(f, PolyFunctionData):
                continue
            f.make_p_selector(offset, self.in_dim)
            offset += f.n_p * self.out_dim * self.in_dim

    def get_per_output_vector_size(self):
        self.output_size = 0
        for f in self.func_list:
            self.output_size += f.get_vector_length(self.in_dim)

    def get_full_param_size(self):
        self.param_size = 0
        for f in self.func_list:
            self.param_size += f.n_p
        self.param_size = self.param_size * self.in_dim * self.out_dim


class FunctionData:
    def __init__(
        self,
        fn: callable,
        n_parameters: int,
        ouputs_by_input_multiple: int | None = None,
        outputs_by_abs_val: int | None = None,
    ) -> None:
        self.fn = fn
        self.n_p = n_parameters
        self.outputs_by_input_multiple = ouputs_by_input_multiple
        self.output_number = outputs_by_abs_val

    def make_p_selector(self, offset: int, in_dim: int):
        # returns a function that selects a segment of the p-vector starting at offset o and going for l length
        def f(p: torch.Tensor, output_idx):
            return torch.reshape(
                p.narrow(
                    -1, offset + output_idx * in_dim * self.n_p, in_dim * self.n_p
                ),
                (self.n_p, in_dim),
            )

        self.p_selector = f

    def make_callable(self, in_dim: int, out_dim: int):

        def f(x, p):
            return torch.stack(
                [
                    self.fn(x, self.p_selector(p, output_idx))
                    for output_idx in range(out_dim)
                ],
                dim=x.dim() - 1,
            )

        self.callable_fun = f

    # vector length per output, not total
    def get_vector_length(self, in_dim):
        if self.outputs_by_input_multiple:
            return self.outputs_by_input_multiple * in_dim
        elif self.output_number:
            return self.output_number
        else:
            return 0


class PolyFunctionData:
    def __init__(self, deg: int, inter: bool) -> None:
        self.deg = deg
        self.inter = inter
        self.n_p = 0

    def make_callable(self, in_dim: int, out_dim: int):
        fns = [self.make_polynomial_fun(deg, in_dim) for deg in range(self.deg + 1)]

        def f(x, p):
            return torch.stack(
                [torch.hstack([f_i(x, p) for f_i in fns]) for _ in range(out_dim)],
                dim=x.dim() - 1,
            )

        self.callable_fun = f

    # vector length per output, not total
    def get_vector_length(self, in_dim):
        if self.inter:
            return math.comb(in_dim + self.deg, self.deg)
        else:
            return in_dim * self.deg + 1

    def make_polynomial_fun(self, degree, in_dim):
        if degree == 0:

            def f(x, _):
                if x.dim() > 1:
                    return torch.ones(x.shape[0], 1, device=x.device)
                else:
                    return torch.ones(1, device=x.device)
        elif degree == 1:

            def f(x: torch.Tensor, _):
                return x
        elif self.inter:
            index_combos = torch.combinations(
                torch.arange(in_dim), r=degree, with_replacement=True
            )

            def f(x: torch.Tensor, _):
                return torch.prod(x[..., index_combos], -1)
        else:

            def f(x: torch.Tensor, _):
                return x**degree

        return f
