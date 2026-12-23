import numpy as np

def Momentum_Gradient_Descent(X, y, beta,alpha, max_iter, grad_tol=0.001, cost_tol=0.001):
    X = np.asarray(X, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = len(y)

    X_b = np.column_stack((np.ones(m), X))

    theta = np.zeros((2, 1))                 
    theta0_all, theta1_all = [theta[0, 0]], [theta[1, 0]]
    losses, h_all = [], []
    stopped_iter=max_iter
    V_dw=np.zeros_like(theta)
    for i in range(max_iter):
        print(f"****************** Iteration {i} ********************\n")

        h = (X_b @ theta).ravel()
        h_all.append(h)
        print("h(x):")
        print(h, "\n")

        error = h - y
        print("Error Vector:")
        print(error, "\n")

        j = float(error @ error) / (2 * m)
        losses.append(j)
        print("j =", j, "\n")

        grad = (X_b.T @ error.reshape(-1, 1)) / m
        print("Gradient Vector:")
        print(grad, "\n")

        grad_norm = float(np.linalg.norm(grad))
        print("Gradient Vector Norm:")
        print(grad_norm, "\n")

        if grad_norm < grad_tol:
            print("Stopping: gradient norm below threshold.")
            stopped_iter=i+1
            break

        if i > 0 and abs(losses[-2] - losses[-1]) < cost_tol:
            print("Converged: change in cost below threshold.")
            stopped_iter=i+1
            break

        V_dw = beta * V_dw + alpha * grad   # v_t = γ·v_{t-1} + η·∇w_t
        theta = theta - V_dw                # w_{t+1} = w_t − v_t
        theta0_all.append(theta[0, 0])
        theta1_all.append(theta[1, 0])

        print("theta_0_new :", theta[0, 0])
        print("theta_1_new :", theta[1, 0], "\n")
    
    print("****************** Training Report ********************")
    print(f"Gradient Descent converged after {stopped_iter} epochs\n")
    print(f"theta_0_Opt : {theta[0, 0]}")
    print(f"theta_1_Opt : {theta[1, 0]} \n")
    print("Error Vector:")
    h = (X_b @ theta).ravel()
    error = h - y
    print("Error Vector:")
    print(error, "\n")
    print(f" cost = {float(error @ error) / (2 * m)}\n")
    print("h(x) = y_predict:")
    print(h,"\n\n")
    print("y_actual:")
    print(y,"\n\n")


    return theta0_all, theta1_all, losses, h_all, theta[0, 0], theta[1, 0]



def NAG_Gradient_Descent(X, y, beta,alpha, max_iter, grad_tol=0.001, cost_tol=0.001):
    X = np.asarray(X, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = len(y)

    X_b = np.column_stack((np.ones(m), X))

    theta = np.zeros((2, 1))                 
    theta0_all, theta1_all = [theta[0, 0]], [theta[1, 0]]
    losses, h_all = [], []
    stopped_iter=max_iter
    V_t=np.zeros_like(theta)
    for i in range(max_iter):
        print(f"****************** Iteration {i} ********************\n")

        h = (X_b @ theta).ravel()
        h_all.append(h)
        print("h(x):")
        print(h, "\n")

        error = h - y
        print("Error Vector:")
        print(error, "\n")

        j = float(error @ error) / (2 * m)
        losses.append(j)
        print("j =", j, "\n")

        grad = (X_b.T @ error.reshape(-1, 1)) / m
        print("Gradient Vector:")
        print(grad, "\n")

        grad_norm = float(np.linalg.norm(grad))
        print("Gradient Vector Norm:")
        print(grad_norm, "\n")

        if grad_norm < grad_tol:
            print("Stopping: gradient norm below threshold.")
            stopped_iter=i+1
            break

        if i > 0 and abs(losses[-2] - losses[-1]) < cost_tol:
            print("Converged: change in cost below threshold.")
            stopped_iter=i+1
            break

        # Nesterov look-ahead
        theta_look = theta - beta * V_t
        h_look = (X_b @ theta_look).ravel()
        error_look = h_look - y
        grad_look = (X_b.T @ error_look.reshape(-1, 1)) / m

        V_t = beta * V_t + alpha * grad_look   # v_t = γ·v_{t-1} + η·∇J(θ − γ·v_{t-1})
        theta = theta - V_t                    # w_new = w_old − v_t

        theta0_all.append(theta[0, 0])
        theta1_all.append(theta[1, 0])

        print("theta_0_new :", theta[0, 0])
        print("theta_1_new :", theta[1, 0], "\n")
    
    print("****************** Training Report ********************")
    print(f"NAG Gradient Descent converged after {stopped_iter} epochs\n")
    print(f"theta_0_Opt : {theta[0, 0]}")
    print(f"theta_1_Opt : {theta[1, 0]} \n")
    print("Error Vector:")
    h = (X_b @ theta).ravel()
    error = h - y
    print("Error Vector:")
    print(error, "\n")
    print(f" cost = {float(error @ error) / (2 * m)}\n")
    print("h(x) = y_predict:")
    print(h,"\n\n")
    print("y_actual:")
    print(y,"\n\n")


    return theta0_all, theta1_all, losses, h_all, theta[0, 0], theta[1, 0]

