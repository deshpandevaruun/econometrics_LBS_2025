# -*- coding: utf-8 -*-
"""
Created on Tue Oct 14 10:45:16 2025

@author: vdeshpande
"""

import numpy as np
from scipy.optimize import least_squares
import warnings
from scipy.optimize import fsolve
import scipy.optimize as opt
from scipy.optimize import minimize
import matplotlib.pyplot as plt
def y_function(x):
    
    x = np.asarray(x)
    eps = np.random.normal(size=x.shape)
    f = np.where(x >= 0, x, 0.0)
    return f + x * eps
    
def generate_data(nn = 1000):
    
    x_values = np.random.normal(0, 1, nn)
    
    y_values = y_function(x_values)
    
    return x_values, y_values

def objective_function(params, x, y):
    
    a, b, x_0 = params
    
    left_condition = x <= x_0
    right_condition = x > x_0
    
    objective = np.sum( (y[left_condition] - a)**2 ) + np.sum( (y[right_condition] - b )**2 )
    
    return objective

a_values = []
b_values = []
x_0_values = []
mse_values = []
for ii in range(800):
    if ii % 50 ==0:
        print(f'ii = {ii}')
    nn = 10_000
    x_values, y_values = generate_data(nn)
    mse_min = 1e10
    a_min = 0
    b_min = 0
    x_0_min = 0
    for jj in range(100):
        # sensible inits: use y-means on each side and x0 near 0
        a_start = np.mean(y_values[x_values <= 0]) + np.random.normal()
        b_start = np.mean(y_values[x_values > 0]) + np.random.normal()
        x0_start = np.mean(x_values) + np.random.normal()
        
        res = minimize(
            objective_function,
            x0=(a_start, b_start, x0_start),
            args=(x_values, y_values)
            
        )
        
        a, b, x_0 = res.x
        
        mse = res.fun/nn
        if mse < mse_min:
            mse_min = mse
            a_min = a
            b_min = b
            x_0_min = x_0
    a_values.append(a_min)
    b_values.append(b_min)
    x_0_values.append(x_0_min)
    mse_values.append(mse_min)

a_values = np.array(a_values)
b_values = np.array(b_values)
x_0_values = np.array(x_0_values)
mse_values = np.array(mse_values)

params = {
    'a': a_values,
    'b': b_values,
    'x0': x_0_values,
    'MSE': mse_values
}
# --- print summary statistics ---
print("Summary of parameter estimates across 1000 simulations:")
print("-------------------------------------------------------")
for name, values in params.items():
    mean_val = np.mean(values)
    std_val = np.std(values)
    print(f"{name:>3} : mean = {mean_val: .4f},  std = {std_val: .4f}")
    
    
plt.figure(figsize=(10, 6))

for i, (name, values) in enumerate(params.items(), start=1):
    plt.subplot(2, 2, i)
    mean = values.mean()
    std = values.std()
    n = len(values)
    
    # all values as points
    plt.scatter(np.arange(n), values, color='steelblue', alpha=0.4, s=10, label='Simulations')
    
    # mean line
    plt.axhline(mean, color='red', lw=2, label=f"Mean = {mean:.3f}")
    
    # ±1 std error band
    plt.fill_between(np.arange(n),
                     mean - std,
                     mean + std,
                     color='red', alpha=0.2, label=f"±1 Std = {std:.3f}")
    
    plt.title(f"{name} estimates across simulations")
    plt.xlabel("Simulation index")
    plt.ylabel(name)
    plt.legend()
    plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()