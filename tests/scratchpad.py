import random

import matplotlib.pyplot as mp
import numpy
import torch

import torch_hybrid_dyn as thd

complexity_lambda = 0.1
in_dim = 3
out_dim = 2

funcs = ["poly_3", "sin"]
sindy_dict = thd.SINDYFunctionDict(funcs,in_dim,out_dim)

input = torch.randn(1000,3)

output = torch.stack([
    input[:,0] * 5 + input[:,1]*input[:,2]+torch.sqrt(torch.abs(input[:,1]+input[:,2])),
    input[:,2]**2 + 8*torch.cos(3*input[:,0])
]).transpose(0,1)

model = thd.FunctionalSINDyWithResidualEstimator(3,2,sindy_dict,residual_hidden_dim=10,residual_hidden_depth=3)

params = model.export_init_params()

eval_all_input_map = torch.vmap(model)
opt = torch.optim.Adam(list(model.parameters()) + [params],lr=0.001)
err_fn = torch.nn.MSELoss()

def plot_err():
    mp.figure()
    x = numpy.linspace(0,1,num=len(output))
    mp.plot(x,output.detach().numpy()[:,0],x,eval_all_input_map(input).detach().numpy()[:,0])
    mp.legend(['ground truth','model'])

for i in range(1000000):
    sample_idx = random.randint(0,900)
    opt.zero_grad()
    loss = err_fn(model(input[sample_idx:sample_idx+100],params),output[sample_idx:sample_idx+100]) + complexity_lambda*model.evaluate_complexity(params)
    if torch.isnan(loss):
        print("problem")
    loss.backward()
    opt.step()
    if i > 10000 and i%1000 == 0:
        with torch.no_grad():
            params = model.cull_weights(params)
    print((i,loss))