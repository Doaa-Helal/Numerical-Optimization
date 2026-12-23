# Gradient Descent and Optimization Algorithms Lab

This repository contains a series of ITI optimization labs that implement and compare optimization algorithms for linear regression using NumPy. The labs progress from basic batch gradient descent to stochastic, momentum-based, and adaptive optimization methods.

## Implemented Topics

| Lab | Implementation | Algorithms and concepts |
|---|---|---|
| Lab 1 | [`lab 1/lab1.py`](lab%201/lab1.py) | Univariate and multivariate linear regression, loop-based and NumPy-vectorized gradient descent, feature standardization, MSE cost, prediction |
| Lab 2 | [`lab 2/lab2.py`](lab%202/lab2.py) | Batch gradient descent with convergence reports, stochastic gradient descent (SGD), and mini-batch gradient descent |
| Lab 3 | [`lab 3/lab3.py`](lab%203/lab3.py) | Classical momentum and Nesterov Accelerated Gradient (NAG) |
| Lab 4 | [`Lab4/lab4.py`](Lab4/lab4.py) | Adagrad, RMSProp, and Adam adaptive optimizers |

Each lab also includes Jupyter notebooks containing experiments, visualizations, parameter comparisons, and executed outputs.


## Implemented Linear Regression Functions

The scripts provide the following reusable functions:

### Lab 1

- `gradient_descent_loop(...)`: A non-vectorized univariate implementation.
- `gradient_descent_matrix(...)`: Vectorized univariate gradient descent with feature standardization.
- `predict(...)`: Predicts univariate target values using the training mean and standard deviation.
- `gradient_descent_vec(...)`: Multivariate implementation with three features.
- `gradient_descent_matrix(X, y, ...)`: General vectorized multivariate implementation for any number of columns.
- `predict(X, theta, mu, sigma)`: Predicts multivariate target values.

### Lab 2

- `gradient_descent(...)`: Batch gradient descent for one input feature.
- `St_GD_LR_1var(...)`: Stochastic gradient descent that updates parameters after one shuffled sample.
- `mini_batch(...)`: Mini-batch gradient descent that updates parameters using configurable batch sizes.

### Lab 3

- `Momentum_Gradient_Descent(...)`: Adds a velocity term that accelerates updates in a consistent direction.
- `NAG_Gradient_Descent(...)`: Evaluates the gradient at a Nesterov look-ahead position before updating parameters.

### Lab 4

- `Adagrad_gradient_descent(...)`: Uses accumulated squared gradients to adapt each parameter's learning rate.
- `RMSProp_gradient_descent(...)`: Uses an exponentially decaying average of squared gradients.
- `Adam_gradient_descent(...)`: Combines momentum and RMSProp-style adaptive learning rates with bias correction.

## Cost and Convergence

The implementations use a mean squared error objective:

$$
J(\theta) = \frac{1}{2m} \sum_{i=1}^{m} \left(h_\theta(x^{(i)}) - y^{(i)}\right)^2
$$

The scripts support gradient-norm and cost-change convergence checks where applicable. They also print:

- predictions or error vectors;
- current cost;
- gradient values and gradient norm;
- updated parameters;
- the final optimized parameters and cost.

Training history and loss values are returned so that experiments can visualize the optimization process in notebooks.

## Requirements

- Python 3
- NumPy
- Jupyter Notebook or JupyterLab
- pandas
- Matplotlib

No dependency file is currently included. Install the required packages with:

```powershell
python -m pip install numpy pandas matplotlib jupyter
```

