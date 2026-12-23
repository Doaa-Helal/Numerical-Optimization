# univarient GD nonvectorized
import numpy as np

def get_ans(x,theta_0, theta_1):
    y=theta_0+theta_1*x
    return y

def get_cost_mse(x, y, theta_0, theta_1):
    m = len(x)
    total = 0
    for i in range(m):
        pred = get_ans(x[i], theta_0, theta_1)
        total += (y[i] - pred) ** 2
    return total / (2 * m)

def get_gradient(x, y, theta_0, theta_1):
    m = len(x)
    dj_d0 = 0
    dj_d1 = 0
    for i in range(m):
        err = get_ans(x[i], theta_0, theta_1) - y[i]
        dj_d0 += err
        dj_d1 += err * x[i]
    return dj_d0 / m, dj_d1 / m


def gradient_descent_loop(x, y, alpha=0.01, iters=500):
    theta_0, theta_1 = 0.0, 0.0
    loss = []
    for _ in range(iters):
        dj_d0, dj_d1 = get_gradient(x, y, theta_0, theta_1)
        theta_0 -= alpha * dj_d0
        theta_1 -= alpha * dj_d1
        loss.append(get_cost_mse(x, y, theta_0, theta_1))
    return theta_0, theta_1, loss



# univarient GD vectorized

def get_ans(X_b, theta):
    return X_b @ theta

def get_cost_mse(predicted, actual):
    return np.sum((actual - predicted) ** 2) / (2 * len(actual))

def get_gradient(X_b, y, theta):
    m = len(y)
    err = X_b @ theta - y
    return X_b.T @ err / m                 

def gradient_descent_matrix(x, y, alpha=0.1, iters=1000, tol=1e-6):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mu, sigma = x.mean(), x.std()
    xs = (x - mu) / sigma

    X_b = np.c_[np.ones(len(xs)), xs]      
    theta = np.zeros(2)                    
    loss = []

    for i in range(1, iters + 1):
        theta -= alpha * get_gradient(X_b, y, theta)

        cost = get_cost_mse(get_ans(X_b, theta), y)
        loss.append(cost)

        if i % 10 == 0:
            print(f"Iteration {i:5d} | loss = {cost:.6f}")

     
        if len(loss) > 1 and abs(loss[-2] - loss[-1]) < tol * loss[-2]:
            print(f"Converged at iteration {i} | loss = {cost:.6f}")
            break

    return theta, loss, mu, sigma

def predict(x, theta, mu, sigma):
    xs = (np.asarray(x, dtype=float) - mu) / sigma
    return theta[0] + theta[1] * xs


# multivarient GD nonvectorized
def get_ans(x1, x2, x3, theta_0, theta_1, theta_2, theta_3):
    return theta_0 + theta_1 * x1 + theta_2 * x2 + theta_3 * x3

def get_cost_mse(predicted, actual):
    return np.sum((actual - predicted) ** 2) / (2 * len(predicted))

def get_gradient(x1, x2, x3, y, theta_0, theta_1, theta_2, theta_3):
    m = len(x1)
    err = get_ans(x1, x2, x3, theta_0, theta_1, theta_2, theta_3) - y
    return (np.sum(err) / m,
            np.sum(err * x1) / m,
            np.sum(err * x2) / m,
            np.sum(err * x3) / m)

def gradient_descent_vec(x1, x2, x3, y, alpha=0.01, iters=100):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    x3 = np.asarray(x3, dtype=float)
    y = np.asarray(y, dtype=float)

    x1 = (x1 - x1.mean()) / x1.std()
    x2 = (x2 - x2.mean()) / x2.std()
    x3 = (x3 - x3.mean()) / x3.std()

    theta_0 = theta_1 = theta_2 = theta_3 = 0.0
    loss = []

    for i in range(iters):
        dj_d0, dj_d1, dj_d2, dj_d3 = get_gradient(
            x1, x2, x3, y, theta_0, theta_1, theta_2, theta_3)

        theta_0 -= alpha * dj_d0
        theta_1 -= alpha * dj_d1
        theta_2 -= alpha * dj_d2
        theta_3 -= alpha * dj_d3

        predicted = get_ans(x1, x2, x3, theta_0, theta_1, theta_2, theta_3)
        loss.append(get_cost_mse(predicted, y))

        if i % 10 == 0:
            print(f"Iteration {i:5d} | loss = {loss[-1]:.6f}")

        if len(loss) > 1 and abs(loss[-2] - loss[-1]) < 1e-3:
            print(f"Converged at iteration {i} | loss = {loss[-1]:.6f}")
            break

    return theta_0, theta_1, theta_2, theta_3, loss

# multivarient GD vectorized
def get_ans(X_b, theta):
    return X_b @ theta                      

def get_cost_mse(predicted, actual):
    return np.sum((actual - predicted) ** 2) / (2 * len(actual))

def get_gradient(X_b, y, theta):
    m = len(y)
    err = X_b @ theta - y
    return X_b.T @ err / m                 

def gradient_descent_matrix(X, y, alpha=0.1, iters=1000, tol=1e-6):
    X = np.asarray(X, dtype=float)         
    y = np.asarray(y, dtype=float)

    mu, sigma = X.mean(axis=0), X.std(axis=0)
    Xs = (X - mu) / sigma

    X_b = np.c_[np.ones(len(Xs)), Xs]       
    theta = np.zeros(X_b.shape[1])         
    loss = []

    for i in range(1, iters + 1):
        theta -= alpha * get_gradient(X_b, y, theta)

        cost = get_cost_mse(get_ans(X_b, theta), y)
        loss.append(cost)

        if i % 10 == 0:
            print(f"Iteration {i:5d} | loss = {cost:.6f}")


        if len(loss) > 1 and abs(loss[-2] - loss[-1]) < tol:
            print(f"Converged at iteration {i} | loss = {cost:.6f}")
            break

    return theta, loss, mu, sigma

def predict(X, theta, mu, sigma):
    Xs = (np.asarray(X, dtype=float) - mu) / sigma      
    X_b = np.c_[np.ones(len(Xs)), Xs]
    return X_b @ theta




