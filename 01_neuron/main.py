"""Artificial neuron and activation functions: runnable reference implementation."""
import argparse
from pathlib import Path
import numpy as np
from scipy.special import erf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return np.exp(-np.logaddexp(0.0, -z))


def d_sigmoid(z):
    # Stable even when sigmoid(z) rounds to 1.
    return sigmoid(z) * sigmoid(-z)


def relu(z):
    return np.maximum(z, 0)


def d_relu(z):
    return (np.asarray(z) > 0).astype(float)


def leaky_relu(z):
    return np.where(np.asarray(z) >= 0, z, 0.01 * np.asarray(z))


def d_leaky_relu(z):
    return np.where(np.asarray(z) >= 0, 1.0, 0.01)


def gelu(z):
    return 0.5 * z * (1 + erf(z / np.sqrt(2.0)))


def d_gelu(z):
    return 0.5 * (1 + erf(z / np.sqrt(2.0))) + z * np.exp(-z**2 / 2) / np.sqrt(2*np.pi)


def silu(z):
    return z * sigmoid(z)


def d_silu(z):
    return sigmoid(z) + z * d_sigmoid(z)


ACTIVATIONS = {
    'sigmoid': (sigmoid, d_sigmoid),
    'tanh': (np.tanh, lambda z: 1 - np.tanh(z)**2),
    'relu': (relu, d_relu),
    'leaky_relu': (leaky_relu, d_leaky_relu),
    'gelu': (gelu, d_gelu),
    'silu': (silu, d_silu),
}


def neuron(inputs, weights, bias=0.0, activation='relu'):
    """A single neuron: z = w dot x + b, y = f(z)."""
    x, w = np.asarray(inputs, dtype=float), np.asarray(weights, dtype=float)
    if x.ndim != 1 or x.shape != w.shape:
        raise ValueError('inputs and weights must be equal-length vectors')
    z = np.dot(x, w) + bias
    f, df = ACTIVATIONS[activation]
    return float(z), float(f(z)), df(z) * w


def chain_gradients(activation, x, weight=1.1, depth=12):
    """Return |dy_l/dx| over a scalar nonlinear chain of L layers."""
    f, df = ACTIVATIONS[activation]
    grad = 1.0
    values = [abs(grad)]
    for _ in range(depth):
        z = weight * x
        grad *= weight * df(z)
        x = float(f(z))
        values.append(abs(grad))
    return np.asarray(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', type=float, default=[1., -2., .5])
    parser.add_argument('--weights', nargs='+', type=float, default=[.4, -.3, .2])
    parser.add_argument('--bias', type=float, default=-.2)
    parser.add_argument('--activation', choices=ACTIVATIONS, default='relu')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent/'outputs')
    args=parser.parse_args()
    out=args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    z, y, grad = neuron(args.inputs, args.weights, args.bias, args.activation)
    lines=[f'Input: {args.inputs}; weights: {args.weights}; bias: {args.bias}',
           f'{args.activation}: preactivation z={z:.6f}; output y={y:.6f}; dy/dx={grad}',
           '\nActivation comparison at z=1, and centered finite-difference derivative checks:']
    # Avoid the non-differentiable ReLU / Leaky ReLU points.
    check=np.linspace(-4, 4, 80)
    eps=1e-5
    grid=np.linspace(-6,6,400)
    fig, ax=plt.subplots(2,3,figsize=(11,6.5),sharex=True)
    for (name,(f,df)), axis in zip(ACTIVATIONS.items(),ax.ravel()):
        err=float(np.max(np.abs((f(check+eps)-f(check-eps))/(2*eps)-df(check))))
        lines.append(f'{name:12}: f(1)={float(f(1.0)): .6f}, f\'(1)={float(df(1.0)): .6f}, max_abs_derivative_error={err:.3e}')
        assert err < 1e-7, (name, err)
        axis.plot(grid,f(grid),label='activation',lw=2)
        axis.plot(grid,df(grid),label='derivative',linestyle='--')
        axis.set_title(name); axis.axhline(0,color='gray',lw=.5); axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    fig.suptitle('Six activation functions and their analytic derivatives')
    fig.tight_layout(); fig.savefig(out/'activations.png',dpi=110); plt.close(fig)
    fig, ax=plt.subplots(1,2,figsize=(10,4),sharey=True)
    lines += ['\nGradient flow in 12 scalar layers with fixed weight 1.1, bias 0:']
    for x0,axis in zip([-2.,2.],ax):
        lines.append(f'initial input x={x0}:')
        for name in ACTIVATIONS:
            g=chain_gradients(name,x0)
            lines.append(f'  {name:12}: |dy_12/dx|={g[-1]:.6e}')
            # Clamp only for log plotting; printed values preserve exact zeros.
            axis.semilogy(range(len(g)),np.where(g==0,1e-30,g),marker='.',label=name)
        axis.set_title(f'Initial x = {x0:g}'); axis.set_xlabel('Layers')
        axis.grid(alpha=.2); axis.legend(fontsize=8)
    ax[0].set_ylabel('|output gradient wrt input| (log scale)')
    fig.tight_layout(); fig.savefig(out/'gradient_flow.png',dpi=110); plt.close(fig)
    text='\n'.join(lines)+'\n'
    print(text,end=''); (out/'output.txt').write_text(text)
    print('Saved plots and output to',out)


if __name__ == '__main__':
    main()
