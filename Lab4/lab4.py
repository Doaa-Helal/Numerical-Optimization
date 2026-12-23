import numpy as np

def Adagrad_gradient_descent(X, y, alpha, max_iter, grad_tol=0.001, cost_tol=0.001, eps=0.00005):
    X = np.asarray(X, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = len(y)

    X_b = np.column_stack((np.ones(m), X))
    G = np.zeros((2, 1))                     
    theta = np.zeros((2, 1))
    theta0_all, theta1_all = [theta[0, 0]], [theta[1, 0]]
    losses, h_all = [], []
    stopped_iter = max_iter

    for i in range(max_iter):
        print(f"****************** Iteration {i} ********************\n")

        h = (X_b @ theta).ravel()
        h_all.append(h)
        print("h(x):\n", h, "\n")

        error = h - y
        print("Error Vector:\n", error, "\n")

        j = float(error @ error) / (2 * m)
        losses.append(j)
        print("j =", j, "\n")

        grad = (X_b.T @ error.reshape(-1, 1)) / m
        print("Gradient Vector:\n", grad, "\n")

        grad_norm = float(np.linalg.norm(grad))
        print("Gradient Vector Norm:\n", grad_norm, "\n")

        if grad_norm < grad_tol:
            print("Stopping: gradient norm below threshold.")
            stopped_iter = i + 1
            break

        if i > 0 and abs(losses[-2] - losses[-1]) < cost_tol:
            print("Converged: change in cost below threshold.")
            stopped_iter = i + 1
            break

        G += grad**2
        theta = theta - alpha * grad / (np.sqrt(G) + eps)
        theta0_all.append(theta[0, 0])
        theta1_all.append(theta[1, 0])

        print("theta_0_new :", theta[0, 0])
        print("theta_1_new :", theta[1, 0], "\n")

    print("****************** Training Report ********************")
    print(f"Gradient Descent converged after {stopped_iter} epochs\n")
    print(f"theta_0_Opt : {theta[0, 0]}")
    print(f"theta_1_Opt : {theta[1, 0]} \n")

    h = (X_b @ theta).ravel()
    error = h - y
    print("Error Vector:\n", error, "\n")
    print(f" cost = {float(error @ error) / (2 * m)}\n")
    print("h(x) = y_predict:\n", h, "\n")
    print("y_actual:\n", y, "\n")

    return theta0_all, theta1_all, losses, h_all, (theta[0, 0], theta[1, 0])



def RMSProp_gradient_descent(X, y, alpha,beta, max_iter, grad_tol=0.001, cost_tol=0.001, eps=0.00005):
    X = np.asarray(X, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = len(y)

    X_b = np.column_stack((np.ones(m), X))
    v=[]
    v.append(np.zeros((2, 1)))                     
    theta = np.zeros((2, 1))
    theta0_all, theta1_all = [theta[0, 0]], [theta[1, 0]]
    losses, h_all = [], []
    stopped_iter = max_iter

    for i in range(max_iter):
        print(f"****************** Iteration {i} ********************\n")

        h = (X_b @ theta).ravel()
        h_all.append(h)
        print("h(x):\n", h, "\n")

        error = h - y
        print("Error Vector:\n", error, "\n")

        j = float(error @ error) / (2 * m)
        losses.append(j)
        print("j =", j, "\n")

        grad = (X_b.T @ error.reshape(-1, 1)) / m
        print("Gradient Vector:\n", grad, "\n")

        grad_norm = float(np.linalg.norm(grad))
        print("Gradient Vector Norm:\n", grad_norm, "\n")

        if grad_norm < grad_tol:
            print("Stopping: gradient norm below threshold.")
            stopped_iter = i + 1
            break

        if i > 0 and abs(losses[-2] - losses[-1]) < cost_tol:
            print("Converged: change in cost below threshold.")
            stopped_iter = i + 1
            break

        v.append( beta*v[-1]+(1-beta)*grad**2)
        theta = theta - alpha * grad / (np.sqrt(v[-1]) + eps)
        theta0_all.append(theta[0, 0])
        theta1_all.append(theta[1, 0])

        print("theta_0_new :", theta[0, 0])
        print("theta_1_new :", theta[1, 0], "\n")

    print("****************** Training Report ********************")
    print(f"Gradient Descent converged after {stopped_iter} epochs\n")
    print(f"theta_0_Opt : {theta[0, 0]}")
    print(f"theta_1_Opt : {theta[1, 0]} \n")

    h = (X_b @ theta).ravel()
    error = h - y
    print("Error Vector:\n", error, "\n")
    print(f" cost = {float(error @ error) / (2 * m)}\n")
    print("h(x) = y_predict:\n", h, "\n")
    print("y_actual:\n", y, "\n")

    return theta0_all, theta1_all, losses, h_all, (theta[0, 0], theta[1, 0])




def Adam_gradient_descent(X, y, alpha, beta1, beta2, max_iter, grad_tol=0.001, cost_tol=0.001, eps=0.00005):
    X = np.asarray(X, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = len(y)                                

    X_b = np.column_stack((np.ones(m), X))
    m_t = np.zeros((2, 1))                    
    v_t = np.zeros((2, 1))                   
    theta = np.zeros((2, 1))
    theta0_all, theta1_all = [theta[0, 0]], [theta[1, 0]]
    losses, h_all = [], []
    stopped_iter = max_iter

    for i in range(max_iter):
        t = i + 1
        print(f"****************** Iteration {i} ********************\n")

        h = (X_b @ theta).ravel()
        h_all.append(h)
        print("h(x):\n", h, "\n")

        error = h - y
        print("Error Vector:\n", error, "\n")

        j = float(error @ error) / (2 * m)
        losses.append(j)
        print("j =", j, "\n")

        grad = (X_b.T @ error.reshape(-1, 1)) / m
        print("Gradient Vector:\n", grad, "\n")

        grad_norm = float(np.linalg.norm(grad))
        print("Gradient Vector Norm:\n", grad_norm, "\n")

        if grad_norm < grad_tol:
            print("Stopping: gradient norm below threshold.")
            stopped_iter = i + 1
            break

        if i > 0 and abs(losses[-2] - losses[-1]) < cost_tol:
            print("Converged: change in cost below threshold.")
            stopped_iter = i + 1
            break

        m_t = beta1 * m_t + (1 - beta1) * grad
        v_t = beta2 * v_t + (1 - beta2) * grad**2
        m_hat = m_t / (1 - beta1**t)
        v_hat = v_t / (1 - beta2**t)

        theta = theta - alpha * m_hat / (np.sqrt(v_hat) + eps)
        theta0_all.append(theta[0, 0])
        theta1_all.append(theta[1, 0])

        print(f"m_{i} =\n", m_t)
        print(f"v_{i} =\n", v_t)
        print(f"m_hat_{i} =\n", m_hat)
        print(f"v_hat_{i} =\n", v_hat)
        print("theta_0_new :", theta[0, 0])
        print("theta_1_new :", theta[1, 0], "\n")

    print("****************** Training Report ********************")
    print(f"Gradient Descent converged after {stopped_iter} epochs\n")
    print(f"theta_0_Opt : {theta[0, 0]}")
    print(f"theta_1_Opt : {theta[1, 0]} \n")

    h = (X_b @ theta).ravel()
    error = h - y
    print("Error Vector:\n", error, "\n")
    print(f" cost = {float(error @ error) / (2 * m)}\n")
    print("h(x) = y_predict:\n", h, "\n")
    print("y_actual:\n", y, "\n")

    return theta0_all, theta1_all, losses, h_all, (theta[0, 0], theta[1, 0])