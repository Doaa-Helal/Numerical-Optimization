import numpy as np
def gradient_descent(X, y, alpha, max_iter, grad_tol=0.001, cost_tol=0.001):

    X = np.asarray(X, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = len(y)

    X_b = np.column_stack((np.ones(m), X))

    theta = np.zeros((2, 1))                 
    theta0_all, theta1_all = [theta[0, 0]], [theta[1, 0]]
    losses, h_all = [], []
    stopped_iter=max_iter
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

        theta = theta - alpha * grad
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


    return theta0_all, theta1_all, losses, h_all, (theta[0, 0], theta[1, 0])




def St_GD_LR_1var(X, y, LR=0.0001, iterations=1000, epsilon=0.001):


    X = np.array(X).flatten()
    y = np.array(y).flatten()

    X = np.c_[np.ones(len(X)), X]

    m = len(y)
    theta = np.zeros(2)

    loss = []
    theta_history = []
    h_history = []

    prev_cost = float('inf')

    np.random.seed(101)

    for epoch in range(iterations):

        indices = np.random.permutation(m)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        for i in range(m):

            x_i = X_shuffled[i]
            y_i = y_shuffled[i]

            y_pred = x_i @ theta
            error = y_pred - y_i

            gradient = x_i * error

            theta = theta - LR * gradient


            sample_cost = (1 / 2) * error ** 2

            h = X @ theta
            error_vector = h - y
            cost = (1 / (2 * m)) * (error_vector.T @ error_vector)

            loss.append(sample_cost)
            theta_history.append(theta.copy())
            h_history.append(h.copy())

        gradient = (1 / m) * (X.T @ (X @ theta - y))
        gradient_vector_norm = np.linalg.norm(gradient)

        print(f"\n{' Epoch ' + str(epoch) + ' ':*^50}\n")
        print(f"Cost = {cost}\n")
        print(f"Gradient Vector:\n{gradient}\n")
        print(f"Gradient Vector Norm:\n{gradient_vector_norm}\n")
        print(f"theta_0_new : {theta[0]}")
        print(f"theta_1_new : {theta[1]}\n")

        if gradient_vector_norm < epsilon:
            print(f"Gradient Descent converged after {epoch + 1} epochs")
            break

        if abs(prev_cost - cost) < epsilon:
            print(f"Cost converged after {epoch + 1} epochs")
            break

        prev_cost = cost

    print(f"\n{' Training Report ':*^50}\n")
    print(f"theta_0_Opt : {theta[0]}")
    print(f"theta_1_Opt : {theta[1]}")
    print(f"\nCost = {cost}")

    return theta_history, loss, h_history, theta




def mini_batch(X, y, LR=0.0001, iterations=1000, epsilon=0.001, batch_size=32):

    X = np.array(X).flatten()
    y = np.array(y).flatten()

    X = np.c_[np.ones(len(X)), X]

    m = len(y)
    theta = np.zeros(2)

    loss = []
    theta_history = []
    h_history = []

    prev_cost = float('inf')

    np.random.seed(101)

    for epoch in range(iterations):

        indices = np.random.permutation(m)
        X_shuffled = X[indices]
        y_shuffled = y[indices]

        for start in range(0, m, batch_size):

            X_b = X_shuffled[start:start + batch_size]
            y_b = y_shuffled[start:start + batch_size]
            b = len(y_b)

            error = X_b @ theta - y_b

            gradient = (1 / b) * (X_b.T @ error)

            theta = theta - LR * gradient

            batch_cost = (1 / (2 * b)) * (error @ error)

            h = X @ theta

            loss.append(batch_cost)
            theta_history.append(theta.copy())
            h_history.append(h.copy())

        cost = (1 / (2 * m)) * ((X @ theta - y) @ (X @ theta - y))
        gradient = (1 / m) * (X.T @ (X @ theta - y))
        gradient_vector_norm = np.linalg.norm(gradient)

        print(f"\n{' Epoch ' + str(epoch) + ' ':*^50}\n")
        print(f"Cost = {cost}\n")
        print(f"Gradient Vector:\n{gradient}\n")
        print(f"Gradient Vector Norm:\n{gradient_vector_norm}\n")
        print(f"theta_0_new : {theta[0]}")
        print(f"theta_1_new : {theta[1]}\n")

        if gradient_vector_norm < epsilon:
            print(f"Gradient Descent converged after {epoch + 1} epochs")
            break

        if abs(prev_cost - cost) < epsilon:
            print(f"Cost converged after {epoch + 1} epochs")
            break

        prev_cost = cost

    print(f"\n{' Training Report ':*^50}\n")
    print(f"theta_0_Opt : {theta[0]}")
    print(f"theta_1_Opt : {theta[1]}")
    print(f"\nCost = {cost}")

    return theta_history, loss, h_history, theta