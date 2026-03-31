import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import time


MAX_HIDDEN_LAYER_SNAPSHOTS = 250


st.set_page_config(page_title="Neural Networks Simulator", layout="wide")

st.markdown(
    """
    <style>
    @media (min-width: 1024px) {
        div.st-key-single_neuron_ctrl_3d {
            min-height: 720px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }

        div.st-key-single_neuron_ctrl_2d {
            min-height: 520px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_derivative_from_output(a):
    return a * (1.0 - a)


def relu(x):
    return np.maximum(0.0, x)


def relu_derivative(x):
    return (x > 0.0).astype(float)


def tanh_derivative_from_output(a):
    return 1.0 - a * a


_SAFE_NS = {
    "np": np, "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
    "abs": np.abs, "tanh": np.tanh, "sinh": np.sinh, "cosh": np.cosh,
    "sigmoid": sigmoid, "relu": relu,
    "pi": np.pi, "e": np.e,
}


def _eval_custom_activation(z, formula):
    try:
        return np.asarray(eval(formula, {"__builtins__": {}}, {**_SAFE_NS, "z": z}), dtype=float)  # noqa: S307
    except Exception:
        return np.zeros_like(z, dtype=float)


def activation_forward(z, name):
    if name == "sigmoid":
        return sigmoid(z)
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return relu(z)
    if name.startswith("custom:"):
        return _eval_custom_activation(z, name[7:])
    return z


def activation_derivative(z, a, name):
    if name == "sigmoid":
        return sigmoid_derivative_from_output(a)
    if name == "tanh":
        return tanh_derivative_from_output(a)
    if name == "relu":
        return relu_derivative(z)
    if name.startswith("custom:"):
        eps = 1e-5
        return (_eval_custom_activation(z + eps, name[7:]) - _eval_custom_activation(z - eps, name[7:])) / (2 * eps)
    return np.ones_like(z)


def target_function(x, problem):
    if problem == "Quadratic":
        return 0.5 * x**2 - 0.3
    if problem == "Sine":
        return np.sin(2.0 * x)
    return np.where(x < 0.0, -0.8, 0.8)


def make_classification_data_1d(n_samples, seed, dataset_name):
    rng = np.random.default_rng(seed)
    if dataset_name == "Threshold":
        X = rng.uniform(-2.0, 2.0, size=(n_samples, 1))
        y = (X[:, 0] >= 0.0).astype(float).reshape(-1, 1)
    elif dataset_name == "Two clusters":
        class0_count = n_samples // 2
        class1_count = n_samples - class0_count
        class0 = rng.normal(loc=-1.1, scale=0.35, size=(class0_count, 1))
        class1 = rng.normal(loc=1.1, scale=0.35, size=(class1_count, 1))
        X = np.vstack([class0, class1])
        y = np.vstack([np.zeros((class0_count, 1)), np.ones((class1_count, 1))])
    else:
        class0_count = n_samples // 2
        class1_count = n_samples - class0_count
        class0 = rng.normal(loc=-0.7, scale=0.65, size=(class0_count, 1))
        class1 = rng.normal(loc=0.7, scale=0.65, size=(class1_count, 1))
        X = np.vstack([class0, class1])
        y = np.vstack([np.zeros((class0_count, 1)), np.ones((class1_count, 1))])

    permutation = rng.permutation(n_samples)
    return X[permutation], y[permutation]


def make_classification_data_2d(n_samples, seed, dataset_name):
    rng = np.random.default_rng(seed)
    if dataset_name == "Gaussian blobs":
        class0_count = n_samples // 2
        class1_count = n_samples - class0_count
        class0 = rng.normal(loc=(-1.2, -0.9), scale=(0.55, 0.45), size=(class0_count, 2))
        class1 = rng.normal(loc=(1.0, 0.95), scale=(0.55, 0.45), size=(class1_count, 2))
        X = np.vstack([class0, class1])
        y = np.vstack([
            np.zeros((class0_count, 1)),
            np.ones((class1_count, 1)),
        ])
    elif dataset_name == "Linearly separable":
        X = rng.uniform(-2.0, 2.0, size=(n_samples, 2))
        y = (X[:, 0] + 0.8 * X[:, 1] - 0.2 >= 0.0).astype(float).reshape(-1, 1)
    else:
        class0_count = n_samples // 2
        class1_count = n_samples - class0_count
        outer_angles = rng.uniform(0.0, np.pi, size=class0_count)
        inner_angles = rng.uniform(0.0, np.pi, size=class1_count)
        outer = np.column_stack([np.cos(outer_angles), np.sin(outer_angles)])
        inner = np.column_stack([1.0 - np.cos(inner_angles), -np.sin(inner_angles) + 0.35])
        noise_outer = rng.normal(0.0, 0.12, size=outer.shape)
        noise_inner = rng.normal(0.0, 0.12, size=inner.shape)
        class0 = 1.6 * outer + noise_outer
        class1 = 1.6 * inner + noise_inner
        X = np.vstack([class0, class1])
        y = np.vstack([
            np.zeros((class0_count, 1)),
            np.ones((class1_count, 1)),
        ])

    class0_count = n_samples // 2
    permutation = rng.permutation(n_samples)
    return X[permutation], y[permutation]


def get_classification_dataset_help(input_count, dataset_name):
    descriptions = {
        1: {
            "Threshold": "Linearly separable with a clean split at a single threshold.",
            "Two clusters": "Linearly separable with two tight clusters and a stable margin.",
            "Overlapping clusters": "Not cleanly separable; expect some persistent classification errors.",
        },
        2: {
            "Gaussian blobs": "Mostly linearly separable in 2D, so a single neuron can fit it well.",
            "Linearly separable": "Constructed to be separable by one straight boundary.",
            "Two moons": "Nonlinear structure; a single linear neuron cannot fully separate it.",
        },
    }
    return descriptions[input_count][dataset_name]


def classification_confusion_counts(y_true, y_prob, threshold=0.5):
    y_true_flat = y_true.flatten().astype(int)
    y_pred_flat = (y_prob.flatten() >= threshold).astype(int)
    tp = int(np.sum((y_true_flat == 1) & (y_pred_flat == 1)))
    tn = int(np.sum((y_true_flat == 0) & (y_pred_flat == 0)))
    fp = int(np.sum((y_true_flat == 0) & (y_pred_flat == 1)))
    fn = int(np.sum((y_true_flat == 1) & (y_pred_flat == 0)))
    return tp, tn, fp, fn


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def binary_cross_entropy(y_true, y_pred):
    eps = 1e-8
    y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
    return -np.mean(y_true * np.log(y_pred_clipped) + (1.0 - y_true) * np.log(1.0 - y_pred_clipped))


def single_neuron_loss(y_true, y_pred, task_type):
    if task_type == "Classification":
        return binary_cross_entropy(y_true, y_pred)
    return mse(y_true, y_pred)


# ==================== SINGLE NEURON (LINEAR) ====================
def forward_single(X, w, b, activation_name):
    """Forward pass for a single neuron with configurable output activation."""
    z = X * w + b
    y_pred = activation_forward(z, activation_name)
    cache = {"X": X, "z": z, "y_pred": y_pred}
    return y_pred, cache


def backward_single(y_true, cache, activation_name, task_type):
    """Backward pass for single neuron."""
    m = y_true.shape[0]

    if task_type == "Classification":
        # With sigmoid + BCE, dL/dz simplifies to (y_hat - y).
        dz = cache["y_pred"] - y_true
        dw = (1.0 / m) * (cache["X"].T @ dz)
        db = (1.0 / m) * np.sum(dz)
        return float(dw.item()), float(db.item())

    error = cache["y_pred"] - y_true
    dz = error * activation_derivative(cache["z"], cache["y_pred"], activation_name)
    dw = (2.0 / m) * (cache["X"].T @ dz)
    db = (2.0 / m) * np.sum(dz)
    return float(dw.item()), float(db.item())


def train_single_neuron(X, y, learning_rate, epochs, initial_w, initial_b, activation_name, task_type):
    """Train a single neuron and track parameter history."""
    w = float(initial_w)
    b = float(initial_b)
    
    history = []
    trajectory = {"epoch": [], "w": [], "b": [], "loss": [], "dw": [], "db": [], "y_pred": []}
    
    for epoch in range(epochs):
        y_pred, cache = forward_single(X, w, b, activation_name)
        loss = single_neuron_loss(y, y_pred, task_type)
        dw, db = backward_single(y, cache, activation_name, task_type)

        trajectory["w"].append(float(w))
        trajectory["b"].append(float(b))
        trajectory["loss"].append(float(loss))
        trajectory["dw"].append(float(dw))
        trajectory["db"].append(float(db))
        trajectory["epoch"].append(int(epoch))
        trajectory["y_pred"].append(y_pred.flatten().copy())

        w -= learning_rate * dw
        b -= learning_rate * db
        
        if epoch % max(1, epochs // 200) == 0 or epoch == epochs - 1:
            history.append({"epoch": epoch, "loss": loss})
    
    y_pred_final, _ = forward_single(X, w, b, activation_name)
    return w, b, pd.DataFrame(history), y_pred_final, trajectory


def train_single_neuron_classifier(X, y, learning_rate, epochs, initial_w, initial_b):
    """Train a sigmoid neuron for one or two input features and track history."""
    w = np.asarray(initial_w, dtype=float).reshape(X.shape[1], 1)
    b = float(initial_b)

    history = []
    trajectory = {
        "epoch": [],
        "weights": [],
        "b": [],
        "loss": [],
        "grad_weights": [],
        "db": [],
        "y_pred": [],
    }

    for epoch in range(epochs):
        z = X @ w + b
        y_pred = sigmoid(z)
        loss = binary_cross_entropy(y, y_pred)
        dz = y_pred - y
        dw = (1.0 / y.shape[0]) * (X.T @ dz)
        db = float((1.0 / y.shape[0]) * np.sum(dz))

        trajectory["epoch"].append(int(epoch))
        trajectory["weights"].append(w.flatten().copy())
        trajectory["b"].append(float(b))
        trajectory["loss"].append(float(loss))
        trajectory["grad_weights"].append(dw.flatten().copy())
        trajectory["db"].append(float(db))
        trajectory["y_pred"].append(y_pred.flatten().copy())

        w -= learning_rate * dw
        b -= learning_rate * db

        if epoch % max(1, epochs // 200) == 0 or epoch == epochs - 1:
            history.append({"epoch": epoch, "loss": loss})

    y_pred_final = sigmoid(X @ w + b)
    return w, b, pd.DataFrame(history), y_pred_final, trajectory


# ==================== HIDDEN LAYER NETWORK ====================
def initialize_parameters(input_dim, hidden_dim, output_dim, seed):
    rng = np.random.default_rng(seed)
    params = {
        "W1": rng.normal(0.0, 0.8, size=(input_dim, hidden_dim)),
        "b1": np.zeros((1, hidden_dim)),
        "W2": rng.normal(0.0, 0.8, size=(hidden_dim, output_dim)),
        "b2": np.zeros((1, output_dim)),
    }
    return params


def forward(X, params, activation_name):
    Z1 = X @ params["W1"] + params["b1"]
    A1 = activation_forward(Z1, activation_name)
    Z2 = A1 @ params["W2"] + params["b2"]
    A2 = Z2
    cache = {"X": X, "Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
    return A2, cache


def backward(y_true, params, cache, activation_name):
    m = y_true.shape[0]
    dA2 = (2.0 / m) * (cache["A2"] - y_true)
    dW2 = cache["A1"].T @ dA2
    db2 = np.sum(dA2, axis=0, keepdims=True)

    dA1 = dA2 @ params["W2"].T
    dZ1 = dA1 * activation_derivative(cache["Z1"], cache["A1"], activation_name)
    dW1 = cache["X"].T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    grads = {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}
    return grads


def update(params, grads, learning_rate):
    params["W1"] -= learning_rate * grads["dW1"]
    params["b1"] -= learning_rate * grads["db1"]
    params["W2"] -= learning_rate * grads["dW2"]
    params["b2"] -= learning_rate * grads["db2"]


def train_network(X, y, hidden_dim, activation_name, learning_rate, epochs, seed):
    params = initialize_parameters(1, hidden_dim, 1, seed)
    history = []
    snapshot_stride = max(1, int(np.ceil(epochs / MAX_HIDDEN_LAYER_SNAPSHOTS)))
    trajectory = {
        "epoch": [],
        "loss": [],
        "grad_norm_W1": [],
        "grad_norm_W2": [],
        "y_hat": [],
        "cache": [],
        "params": [],
    }

    for epoch in range(epochs):
        y_hat, cache = forward(X, params, activation_name)
        loss = mse(y, y_hat)
        grads = backward(y, params, cache, activation_name)

        if epoch % snapshot_stride == 0 or epoch == epochs - 1:
            trajectory["epoch"].append(int(epoch))
            trajectory["loss"].append(float(loss))
            trajectory["grad_norm_W1"].append(float(np.linalg.norm(grads["dW1"])))
            trajectory["grad_norm_W2"].append(float(np.linalg.norm(grads["dW2"])))
            trajectory["y_hat"].append(y_hat.flatten().copy())
            trajectory["cache"].append(
                {
                    "X": cache["X"].copy(),
                    "Z1": cache["Z1"].copy(),
                    "A1": cache["A1"].copy(),
                    "Z2": cache["Z2"].copy(),
                    "A2": cache["A2"].copy(),
                }
            )
            trajectory["params"].append(
                {
                    "W1": params["W1"].copy(),
                    "b1": params["b1"].copy(),
                    "W2": params["W2"].copy(),
                    "b2": params["b2"].copy(),
                }
            )

        update(params, grads, learning_rate)

        if epoch % max(1, epochs // 200) == 0 or epoch == epochs - 1:
            history.append(
                {
                    "epoch": epoch,
                    "loss": loss,
                    "grad_norm_W1": float(np.linalg.norm(grads["dW1"])),
                    "grad_norm_W2": float(np.linalg.norm(grads["dW2"])),
                }
            )

    y_hat_final, cache_final = forward(X, params, activation_name)
    return params, pd.DataFrame(history), y_hat_final, cache_final, trajectory


# ==================== 3D LOSS SURFACE ====================
def compute_loss_surface_single(X, y, w_range, b_range, activation_name, task_type):
    """Compute loss surface for single neuron over w and b parameter space."""
    W, B = np.meshgrid(w_range, b_range)
    Z = np.zeros_like(W)
    
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            w, b = W[i, j], B[i, j]
            y_pred, _ = forward_single(X, w, b, activation_name)
            Z[i, j] = single_neuron_loss(y, y_pred, task_type)
    
    return W, B, Z


def plot_loss_surface_single(W, B, Z, trajectory, camera_preset="Side"):
    """Plot 3D loss surface with gradient descent trajectory"""
    fig = go.Figure()

    min_idx = np.unravel_index(np.argmin(Z), Z.shape)
    min_w = float(W[min_idx])
    min_b = float(B[min_idx])
    min_loss = float(Z[min_idx])
    
    # Lower opacity and contour projection expose the descent path inside the bowl.
    fig.add_trace(go.Surface(
        x=W, y=B, z=Z,
        colorscale="Viridis",
        showscale=True,
        name="Loss surface",
        colorbar=dict(title="Loss"),
        opacity=0.55,
        contours={
            "z": {"show": True, "usecolormap": True, "project": {"z": True}}
        },
    ))
    
    if len(trajectory["w"]) > 1:
        # Color the trajectory by iteration number instead of loss for clearer motion visualization
        path_steps = len(trajectory["w"])
        iteration_colors = np.linspace(0, 1, path_steps)
        fig.add_trace(go.Scatter3d(
            x=trajectory["w"],
            y=trajectory["b"],
            z=trajectory["loss"],
            mode="lines+markers",
            name="Gradient descent",
            line=dict(color=iteration_colors, colorscale="Plasma", width=4),
            marker=dict(size=4, color=iteration_colors, colorscale="Plasma", showscale=False)
        ))

    if len(trajectory["w"]) >= 1:
        fig.add_trace(go.Scatter3d(
            x=[trajectory["w"][-1]],
            y=[trajectory["b"][-1]],
            z=[trajectory["loss"][-1]],
            mode="markers",
            name="Current step",
            marker=dict(size=4, color="#111111", symbol="diamond"),
        ))

    fig.add_trace(
        go.Scatter3d(
            x=[min_w],
            y=[min_b],
            z=[min_loss],
            mode="markers",
            name="Surface minimum",
            marker=dict(size=5, color="#00A86B", symbol="cross"),
        )
    )
    
    camera_config = get_camera_preset(camera_preset)
    fig.update_layout(
        title="Loss Surface & Gradient Descent Trajectory",
        scene=dict(
            xaxis_title="Weight (w)",
            yaxis_title="Bias (b)",
            zaxis_title="Loss",
            aspectmode="cube",
            camera=dict(
                eye=camera_config["eye"],
                up=camera_config["up"],
            )
        ),
        width=900,
        height=700,
        template="plotly_white"
    )
    
    return fig


def plot_decision_boundary_1d(X, y, w, b, selected_probs, display_step, trajectory):
    """1D classification scatter with shaded decision regions and misclassification overlay."""
    x_values = X[:, 0]
    x_min = float(x_values.min()) - 0.4
    x_max = float(x_values.max()) + 0.4
    y_values = y.flatten()
    predicted_labels = (selected_probs >= 0.5).astype(float)
    misclassified = predicted_labels != y_values
    class_zero = y_values == 0
    class_one = y_values == 1

    fig = go.Figure()

    if abs(w) > 1e-10:
        boundary_x = -b / w
        left_color = "rgba(75, 138, 232, 0.12)" if w > 0 else "rgba(232, 75, 90, 0.12)"
        right_color = "rgba(232, 75, 90, 0.12)" if w > 0 else "rgba(75, 138, 232, 0.12)"
        fig.add_vrect(x0=x_min, x1=boundary_x, fillcolor=left_color, line_width=0)
        fig.add_vrect(x0=boundary_x, x1=x_max, fillcolor=right_color, line_width=0)
        fig.add_vline(
            x=boundary_x,
            line_dash="dash",
            line_color="#e8870a",
            annotation_text=f"boundary x={boundary_x:.3f}",
            annotation_position="top right",
        )

    zero_y = np.full(np.sum(class_zero), 0.25)
    one_y = np.full(np.sum(class_one), 0.75)

    fig.add_trace(go.Scatter(
        x=x_values[class_zero],
        y=zero_y,
        mode="markers",
        name="Class 0",
        marker=dict(color="#4b8ae8", size=9, line=dict(width=1, color="white")),
    ))
    fig.add_trace(go.Scatter(
        x=x_values[class_one],
        y=one_y,
        mode="markers",
        name="Class 1",
        marker=dict(color="#e84b5a", size=9, line=dict(width=1, color="white")),
    ))

    if np.any(misclassified):
        misclassified_y = np.where(y_values[misclassified] == 0, 0.25, 0.75)
        fig.add_trace(go.Scatter(
            x=x_values[misclassified],
            y=misclassified_y,
            mode="markers",
            name="Misclassified",
            marker=dict(color="#111111", size=14, symbol="x", line=dict(width=0)),
        ))

    fig.update_layout(
        title=f"1D Decision Boundary — epoch {trajectory['epoch'][display_step]}",
        xaxis_title="Feature x",
        yaxis_title="Class band",
        xaxis=dict(range=[x_min, x_max]),
        yaxis=dict(range=[0.0, 1.0], tickmode="array", tickvals=[0.25, 0.75], ticktext=["Class 0", "Class 1"]),
        template="plotly_white",
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def plot_decision_boundary_2d(X, y, w1, w2, b, selected_probs, display_step, trajectory):
    """Feature-space scatter plot with the current linear decision boundary."""
    x_min = float(X[:, 0].min()) - 0.5
    x_max = float(X[:, 0].max()) + 0.5
    y_min = float(X[:, 1].min()) - 0.5
    y_max = float(X[:, 1].max()) + 0.5
    grid_x = np.linspace(x_min, x_max, 160)
    grid_y = np.linspace(y_min, y_max, 160)
    mesh_x, mesh_y = np.meshgrid(grid_x, grid_y)
    probabilities = sigmoid(w1 * mesh_x + w2 * mesh_y + b)

    fig = go.Figure()

    fig.add_trace(go.Contour(
        x=grid_x,
        y=grid_y,
        z=probabilities,
        colorscale=[[0.0, "rgba(75, 138, 232, 0.22)"], [1.0, "rgba(232, 75, 90, 0.22)"]],
        opacity=0.55,
        showscale=False,
        contours=dict(showlines=False),
        hoverinfo="skip",
        name="Decision regions",
    ))

    class_zero = y.flatten() == 0
    class_one = y.flatten() == 1
    misclassified = (selected_probs >= 0.5).astype(float) != y.flatten()

    fig.add_trace(go.Scatter(
        x=X[class_zero, 0],
        y=X[class_zero, 1],
        mode="markers",
        name="Class 0",
        marker=dict(color="#4b8ae8", size=9, line=dict(width=1, color="white")),
    ))
    fig.add_trace(go.Scatter(
        x=X[class_one, 0],
        y=X[class_one, 1],
        mode="markers",
        name="Class 1",
        marker=dict(color="#e84b5a", size=9, line=dict(width=1, color="white")),
    ))

    if np.any(misclassified):
        fig.add_trace(go.Scatter(
            x=X[misclassified, 0],
            y=X[misclassified, 1],
            mode="markers",
            name="Misclassified",
            marker=dict(color="#111111", size=14, symbol="x", line=dict(width=0)),
        ))

    if abs(w2) > 1e-10:
        boundary_x = np.linspace(x_min, x_max, 200)
        boundary_y = -(w1 * boundary_x + b) / w2
        valid = (boundary_y >= y_min - 0.2) & (boundary_y <= y_max + 0.2)
        fig.add_trace(go.Scatter(
            x=boundary_x[valid],
            y=boundary_y[valid],
            mode="lines",
            name="Decision boundary",
            line=dict(color="#e8870a", width=3, dash="dash"),
        ))
    elif abs(w1) > 1e-10:
        x_boundary = -b / w1
        fig.add_vline(x=x_boundary, line_dash="dash", line_color="#e8870a")

    fig.update_layout(
        title=f"2D Feature-Space Decision Boundary — epoch {trajectory['epoch'][display_step]}",
        xaxis_title="Feature x1",
        yaxis_title="Feature x2",
        xaxis=dict(range=[x_min, x_max]),
        yaxis=dict(range=[y_min, y_max]),
        template="plotly_white",
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def plot_loss_surface_single_animated(W, B, Z, trajectory, selected_step, frame_duration_ms, camera_preset="Side"):
    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=W,
            y=B,
            z=Z,
            colorscale="Viridis",
            showscale=True,
            name="Loss surface",
            colorbar=dict(title="Loss"),
            opacity=0.5,
            contours={
                "z": {"show": True, "usecolormap": True, "project": {"z": True}}
            },
        )
    )

    path_steps = len(trajectory["epoch"])
    iteration_colors = np.linspace(0, 1, path_steps)
    
    fig.add_trace(
        go.Scatter3d(
            x=trajectory["w"][: selected_step + 1],
            y=trajectory["b"][: selected_step + 1],
            z=trajectory["loss"][: selected_step + 1],
            mode="lines+markers",
            name="Gradient descent",
            line=dict(color=iteration_colors[: selected_step + 1], colorscale="Plasma", width=5),
            marker=dict(size=4, color=iteration_colors[: selected_step + 1], colorscale="Plasma", showscale=False),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[trajectory["w"][selected_step]],
            y=[trajectory["b"][selected_step]],
            z=[trajectory["loss"][selected_step]],
            mode="markers",
            name="Current step",
            marker=dict(size=4, color="#111111", symbol="diamond"),
        )
    )

    frames = []
    for step in range(len(trajectory["epoch"])):
        frames.append(
            go.Frame(
                name=str(step),
                data=[
                    go.Surface(
                        x=W,
                        y=B,
                        z=Z,
                        colorscale="Viridis",
                        showscale=True,
                        colorbar=dict(title="Loss"),
                        opacity=0.5,
                        contours={
                            "z": {"show": True, "usecolormap": True, "project": {"z": True}}
                        },
                    ),
                    go.Scatter3d(
                        x=trajectory["w"][: step + 1],
                        y=trajectory["b"][: step + 1],
                        z=trajectory["loss"][: step + 1],
                        mode="lines+markers",
                        line=dict(color=iteration_colors[: step + 1], colorscale="Plasma", width=5),
                        marker=dict(size=4, color=iteration_colors[: step + 1], colorscale="Plasma", showscale=False),
                    ),
                    go.Scatter3d(
                        x=[trajectory["w"][step]],
                        y=[trajectory["b"][step]],
                        z=[trajectory["loss"][step]],
                        mode="markers",
                        marker=dict(size=4, color="#111111", symbol="diamond"),
                    ),
                ],
            )
        )

    fig.frames = frames
    camera_config = get_camera_preset(camera_preset)
    fig.update_layout(
        title="Animated Loss Surface and Gradient Descent",
        template="plotly_white",
        width=950,
        height=760,
        scene=dict(
            xaxis_title="Weight (w)",
            yaxis_title="Bias (b)",
            zaxis_title="Loss",
            aspectmode="cube",
            camera=dict(
                eye=camera_config["eye"],
                up=camera_config["up"],
            ),
        ),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.0,
                "y": 1.08,
                "showactive": False,
                "buttons": [
                    {
                        "label": "Play animation",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": frame_duration_ms, "redraw": True},
                                "transition": {"duration": 0},
                                "fromcurrent": True,
                            },
                        ],
                    },
                    {
                        "label": "Pause animation",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": selected_step,
                "currentvalue": {"prefix": "Iteration: "},
                "pad": {"t": 50},
                "steps": [
                    {
                        "label": str(epoch),
                        "method": "animate",
                        "args": [
                            [str(step)],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "transition": {"duration": 0},
                                "mode": "immediate",
                            },
                        ],
                    }
                    for step, epoch in enumerate(trajectory["epoch"])
                ],
            }
        ],
    )
    return fig


def slice_trajectory(trajectory, step_index):
    end_index = step_index + 1
    return {
        "epoch": trajectory["epoch"][:end_index],
        "w": trajectory["w"][:end_index],
        "b": trajectory["b"][:end_index],
        "loss": trajectory["loss"][:end_index],
        "dw": trajectory["dw"][:end_index],
        "db": trajectory["db"][:end_index],
        "y_pred": trajectory["y_pred"][:end_index],
    }


def playback_controls(prefix, total_steps, default_speed=10):
    current_key = f"{prefix}_step"
    playing_key = f"{prefix}_playing"

    if current_key not in st.session_state:
        st.session_state[current_key] = total_steps - 1
    if playing_key not in st.session_state:
        st.session_state[playing_key] = False

    st.session_state[current_key] = min(st.session_state[current_key], total_steps - 1)

    button_col1, button_col2, button_col3 = st.columns(3)
    with button_col1:
        if st.button("Play", key=f"{prefix}_play", width="stretch"):
            st.session_state[playing_key] = True
    with button_col2:
        if st.button("Pause", key=f"{prefix}_pause", width="stretch"):
            st.session_state[playing_key] = False
    with button_col3:
        if st.button("Reset", key=f"{prefix}_reset", width="stretch"):
            st.session_state[current_key] = 0
            st.session_state[playing_key] = False

    speed = st.select_slider(
        "Playback speed",
        options=[1, 2, 5, 10, 20, 50],
        value=default_speed,
        key=f"{prefix}_speed",
    )
    selected_step = st.slider(
        "Gradient descent iteration",
        min_value=0,
        max_value=total_steps - 1,
        value=st.session_state[current_key],
        step=1,
        key=f"{prefix}_slider",
    )
    st.session_state[current_key] = selected_step

    if st.session_state[playing_key] and total_steps > 1:
        next_step = min(selected_step + speed, total_steps - 1)
        st.session_state[current_key] = next_step
        if next_step == total_steps - 1:
            st.session_state[playing_key] = False
        st.rerun()

    return st.session_state[current_key], st.session_state[playing_key]


def nearest_epoch_index(epoch_values, target_epoch):
    epoch_array = np.asarray(epoch_values)
    return int(np.argmin(np.abs(epoch_array - target_epoch)))


def get_camera_preset(preset_name):
    """Return camera configuration dict for the named preset."""
    presets = {
        "Top": {"eye": {"x": 0.0, "y": 0.0, "z": 2.0}, "up": {"x": 0, "y": 1, "z": 0}},
        "Side": {"eye": {"x": 0.6, "y": -2.0, "z": 0.9}, "up": {"x": 0, "y": 0, "z": 1}},
        "Inside bowl": {"eye": {"x": -1.5, "y": -1.5, "z": 0.5}, "up": {"x": 0, "y": 0, "z": 1}},
    }
    return presets.get(preset_name, presets["Side"])


def plot_2d_contour(W, B, Z, trajectory, selected_step):
    """Create a synchronized 2D parameter-space contour plot with trajectory overlay."""
    fig = go.Figure()

    min_idx = np.unravel_index(np.argmin(Z), Z.shape)
    min_w = float(W[min_idx])
    min_b = float(B[min_idx])
    
    fig.add_trace(go.Contour(
        x=W[0, :],
        y=B[:, 0],
        z=Z,
        colorscale="Viridis",
        showscale=True,
        colorbar=dict(title="Loss"),
        name="Loss contours",
    ))
    
    # Plot the descent path up to selected step, colored by iteration
    path_steps = len(trajectory["epoch"])
    iteration_colors = np.linspace(0, 1, path_steps)
    
    fig.add_trace(go.Scatter(
        x=trajectory["w"][: selected_step + 1],
        y=trajectory["b"][: selected_step + 1],
        mode="lines+markers",
        name="Descent path",
        line=dict(color="rgba(100, 100, 100, 0.4)", width=2),
        marker=dict(size=5, color=iteration_colors[: selected_step + 1], colorscale="Plasma", showscale=False),
    ))
    
    # Highlight current step
    fig.add_trace(go.Scatter(
        x=[trajectory["w"][selected_step]],
        y=[trajectory["b"][selected_step]],
        mode="markers",
        name="Current step",
        marker=dict(size=5, color="red", symbol="diamond"),
    ))

    fig.add_trace(
        go.Scatter(
            x=[min_w],
            y=[min_b],
            mode="markers",
            name="Surface minimum",
            marker=dict(size=8, color="#00A86B", symbol="star"),
        )
    )
    
    fig.update_layout(
        title="Loss Landscape (Parameter Space)",
        xaxis_title="Weight (w)",
        yaxis_title="Bias (b)",
        template="plotly_white",
        width=950,
        height=500,
    )
    return fig


def sync_playback_controls(prefix, total_steps, default_speed_ms=120):
    step_key = f"{prefix}_sync_step"
    playing_key = f"{prefix}_sync_playing"

    if step_key not in st.session_state:
        st.session_state[step_key] = 0
    if playing_key not in st.session_state:
        st.session_state[playing_key] = False

    st.session_state[step_key] = min(st.session_state[step_key], total_steps - 1)

    control_col1, control_col2, control_col3 = st.columns(3)
    with control_col1:
        if st.button("Play synced", key=f"{prefix}_sync_play", width="stretch"):
            st.session_state[playing_key] = True
    with control_col2:
        if st.button("Pause synced", key=f"{prefix}_sync_pause", width="stretch"):
            st.session_state[playing_key] = False
    with control_col3:
        if st.button("Reset synced", key=f"{prefix}_sync_reset", width="stretch"):
            st.session_state[step_key] = 0
            st.session_state[playing_key] = False

    frame_duration_ms = st.select_slider(
        "Synced playback speed (ms)",
        options=[40, 80, 120, 180, 250, 400],
        value=default_speed_ms,
        key=f"{prefix}_sync_speed",
    )
    selected_step = st.slider(
        "Synced iteration",
        min_value=0,
        max_value=total_steps - 1,
        value=st.session_state[step_key],
        step=1,
        key=f"{prefix}_sync_slider",
    )
    st.session_state[step_key] = selected_step

    if st.session_state[playing_key] and total_steps > 1:
        time.sleep(frame_duration_ms / 1000.0)
        next_step = min(selected_step + 1, total_steps - 1)
        st.session_state[step_key] = next_step
        if next_step == total_steps - 1:
            st.session_state[playing_key] = False
        st.rerun()

    return st.session_state[step_key], st.session_state[playing_key], frame_duration_ms


def network_equations_markdown(arch_type, activation_name=None, single_task_type=None):
    if arch_type == "Single Neuron":
        st.markdown("### Mathematical Model: Single Neuron")
        if single_task_type == "Classification":
            input_count = st.session_state.get("classification_input_count", 2)
            if input_count == 1:
                st.latex(r"z = wx + b")
            else:
                st.latex(r"z = w_1x_1 + w_2x_2 + b")
            st.latex(r"\hat{y} = \sigma(z)")
            st.latex(r"\mathcal{L} = -\frac{1}{m}\sum_{i=1}^{m}\left[y_i\log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\right]")
        else:
            st.latex(r"z = wx + b")
            _known = {
                "identity": r"\mathrm{Id}",
                "sigmoid": r"\sigma",
                "tanh": r"\tanh",
                "relu": r"\mathrm{ReLU}",
            }
            if activation_name in _known:
                out_symbol = _known[activation_name]
                st.latex(rf"\hat{{y}} = {out_symbol}(z)")
            else:
                formula_str = activation_name[7:] if activation_name.startswith("custom:") else activation_name
                st.latex(rf"\hat{{y}} = f(z) \quad f(z) = \texttt{{{formula_str}}}")
            st.latex(r"\mathcal{L} = \frac{1}{m}\sum_{i=1}^{m}(y_i - \hat{y}_i)^2")
    else:
        act_symbol = {
            "sigmoid": r"\sigma",
            "tanh": r"\tanh",
            "relu": r"\mathrm{ReLU}",
        }[activation_name]

        st.markdown("### Mathematical Model")
        st.latex(r"Z^{[1]} = XW^{[1]} + b^{[1]}")
        st.latex(rf"A^{{[1]}} = {act_symbol}(Z^{{[1]}})")
        st.latex(r"\hat{y} = Z^{[2]} = A^{[1]}W^{[2]} + b^{[2]}")
        st.latex(r"\mathcal{L} = \frac{1}{m}\sum_{i=1}^{m}(y_i - \hat{y}_i)^2")


st.title("Neural Networks Mathematics Simulator")
st.caption(
    "Explore forward pass, backpropagation, loss landscapes, and gradient descent in interactive 3D."
)

with st.sidebar:
    st.header("Simulation Controls")
    arch_type = st.radio("Network Architecture", ["Single Neuron", "Hidden Layer"], horizontal=False)
    if arch_type == "Single Neuron":
        single_task_type = st.radio("Single-neuron task", ["Regression", "Classification"], horizontal=True)
        if single_task_type == "Regression":
            problem = st.selectbox("Target function", ["Sine", "Quadratic", "Step function"])
            _act_choice = st.selectbox(
                "Output activation",
                ["identity", "sigmoid", "tanh", "relu", "Custom..."],
                index=0,
            )
            if _act_choice == "Custom...":
                _custom_formula = st.text_input(
                    "f(z) =",
                    value="sin(z)",
                    help="Use **z** as the variable. Available: sin, cos, tan, exp, log, sqrt, abs, tanh, sinh, cosh, sigmoid, relu, pi, e, np",
                )
                single_activation_name = f"custom:{_custom_formula.strip()}"
            else:
                single_activation_name = _act_choice
        else:
            problem = "Step function"
            single_activation_name = "sigmoid"
            classification_input_count = st.radio("Classification inputs", [1, 2], horizontal=True, key="classification_input_count")
            if classification_input_count == 1:
                classification_dataset = st.selectbox(
                    "Classification dataset",
                    ["Threshold", "Two clusters", "Overlapping clusters"],
                )
            else:
                classification_dataset = st.selectbox(
                    "Classification dataset",
                    ["Gaussian blobs", "Linearly separable", "Two moons"],
                )
            classification_seed = st.number_input("Classification data seed", min_value=0, max_value=99999, value=7, step=1)
            st.caption("Classification uses a sigmoid neuron and binary cross-entropy loss with either 1 or 2 input features.")
            st.caption(get_classification_dataset_help(classification_input_count, classification_dataset))
        if single_task_type == "Classification":
            if classification_input_count == 1:
                initial_w = st.number_input("Initial weight (w)", min_value=-5.0, max_value=5.0, value=0.5, step=0.1)
            else:
                initial_w1 = st.number_input("Initial weight (w1)", min_value=-5.0, max_value=5.0, value=0.5, step=0.1)
                initial_w2 = st.number_input("Initial weight (w2)", min_value=-5.0, max_value=5.0, value=0.5, step=0.1)
        else:
            initial_w = st.number_input("Initial weight (w)", min_value=-5.0, max_value=5.0, value=0.5, step=0.1)
        initial_b = st.number_input("Initial bias (b)", min_value=-5.0, max_value=5.0, value=0.0, step=0.1)
    else:
        problem = st.selectbox("Target function", ["Sine", "Quadratic", "Step function"])
    
    if arch_type == "Hidden Layer":
        activation_name = st.selectbox("Hidden activation", ["tanh", "sigmoid", "relu"])
        hidden_dim = st.slider("Hidden neurons", min_value=1, max_value=32, value=8, step=1)
    
    n_samples = st.slider("Training points", min_value=20, max_value=400, value=120, step=10)
    learning_rate = st.slider("Learning rate", min_value=0.001, max_value=0.2, value=0.03, step=0.001)
    epochs = st.slider("Epochs", min_value=100, max_value=5000, value=1000, step=100)
    if arch_type == "Hidden Layer":
        seed = st.number_input("Random seed", min_value=0, max_value=99999, value=7, step=1)

if arch_type == "Single Neuron" and single_task_type == "Classification":
    if classification_input_count == 1:
        X, y = make_classification_data_1d(n_samples, int(classification_seed), classification_dataset)
    else:
        X, y = make_classification_data_2d(n_samples, int(classification_seed), classification_dataset)
else:
    X = np.linspace(-2.0, 2.0, n_samples).reshape(-1, 1)
    y = target_function(X, problem)

network_equations_markdown(
    arch_type,
    activation_name if arch_type == "Hidden Layer" else single_activation_name,
    single_task_type if arch_type == "Single Neuron" else None,
)

# ==================== SINGLE NEURON PATH ====================
if arch_type == "Single Neuron":
    if single_task_type == "Classification":
        initial_weights = [initial_w] if classification_input_count == 1 else [initial_w1, initial_w2]
        w, b, history_df, y_hat, trajectory = train_single_neuron_classifier(
            X,
            y,
            learning_rate,
            epochs,
            initial_weights,
            initial_b,
        )
    else:
        w, b, history_df, y_hat, trajectory = train_single_neuron(
            X,
            y,
            learning_rate,
            epochs,
            initial_w,
            initial_b,
            single_activation_name,
            single_task_type,
        )
    total_steps = len(trajectory["epoch"])
    step_key = "single_neuron_live_step"
    playing_key = "single_neuron_live_playing"
    started_key = "single_neuron_live_started"
    config_key = "single_neuron_live_config"

    if step_key not in st.session_state:
        st.session_state[step_key] = 0
    if playing_key not in st.session_state:
        st.session_state[playing_key] = False
    if started_key not in st.session_state:
        st.session_state[started_key] = False

    if single_task_type == "Classification":
        current_config = (
            single_task_type,
            int(classification_input_count),
            classification_dataset,
            int(n_samples),
            float(learning_rate),
            int(epochs),
            int(classification_seed),
            *(tuple(float(weight) for weight in initial_weights)),
            float(initial_b),
        )
    else:
        current_config = (
            single_task_type,
            problem,
            int(n_samples),
            float(learning_rate),
            int(epochs),
            float(initial_w),
            float(initial_b),
        )
    if st.session_state.get(config_key) != current_config:
        st.session_state[step_key] = 0
        st.session_state[playing_key] = False
        st.session_state[started_key] = False
        st.session_state[config_key] = current_config

    if single_task_type == "Classification":
        visual_col, control_col = st.columns((2.8, 1.0), gap="large")
        with control_col:
            st.subheader("Boundary Controls")
            control_col1, control_col2, control_col3 = st.columns(3)
            with control_col1:
                if st.button("Step +1", key="single_neuron_step_once_cls", width="stretch"):
                    st.session_state[playing_key] = False
                    st.session_state[started_key] = True
                    st.session_state[step_key] = min(st.session_state[step_key] + 1, total_steps - 1)
            with control_col2:
                if st.button("Step +10", key="single_neuron_step_ten_cls", width="stretch"):
                    st.session_state[playing_key] = False
                    st.session_state[started_key] = True
                    st.session_state[step_key] = min(st.session_state[step_key] + 10, total_steps - 1)
            with control_col3:
                if st.button("Reset", key="single_neuron_reset_cls", width="stretch"):
                    st.session_state[step_key] = 0
                    st.session_state[playing_key] = False
                    st.session_state[started_key] = False

            st.slider(
                "Selected iteration",
                min_value=0,
                max_value=total_steps - 1,
                value=min(st.session_state[step_key], total_steps - 1),
                step=1,
                key=step_key,
                disabled=not st.session_state[started_key],
            )
    else:
        row3d_visual_col, row3d_control_col = st.columns((2.7, 1.1), gap="large")
        row3d_visual_slot = row3d_visual_col.container()
        row3d_control_slot = row3d_control_col.container(key="single_neuron_ctrl_3d")
        with row3d_control_slot:
            st.subheader("3D Path Controls")
            control3d_col1, control3d_col2, control3d_col3 = st.columns(3)
            with control3d_col1:
                if st.button("Step +1", key="single_neuron_step_once_3d", width="stretch"):
                    st.session_state[playing_key] = False
                    st.session_state[started_key] = True
                    st.session_state[step_key] = min(st.session_state[step_key] + 1, total_steps - 1)
            with control3d_col2:
                if st.button("Step +10", key="single_neuron_step_ten_3d", width="stretch"):
                    st.session_state[playing_key] = False
                    st.session_state[started_key] = True
                    st.session_state[step_key] = min(st.session_state[step_key] + 10, total_steps - 1)
            with control3d_col3:
                if st.button("Reset", key="single_neuron_reset_3d", width="stretch"):
                    st.session_state[step_key] = 0
                    st.session_state[playing_key] = False
                    st.session_state[started_key] = False
            camera_preset = st.selectbox(
                "Camera angle",
                ["Top", "Side", "Inside bowl"],
                index=1,
                key="single_neuron_camera",
            )

        row2d_visual_col, row2d_control_col = st.columns((2.7, 1.1), gap="large")
        row2d_visual_slot = row2d_visual_col.container()
        row2d_control_slot = row2d_control_col.container(key="single_neuron_ctrl_2d")
        with row2d_control_slot:
            st.subheader("2D Path Controls")
            control2d_col1, control2d_col2, control2d_col3 = st.columns(3)
            with control2d_col1:
                if st.button("Step +1", key="single_neuron_step_once_2d", width="stretch"):
                    st.session_state[playing_key] = False
                    st.session_state[started_key] = True
                    st.session_state[step_key] = min(st.session_state[step_key] + 1, total_steps - 1)
            with control2d_col2:
                if st.button("Step +10", key="single_neuron_step_ten_2d", width="stretch"):
                    st.session_state[playing_key] = False
                    st.session_state[started_key] = True
                    st.session_state[step_key] = min(st.session_state[step_key] + 10, total_steps - 1)
            with control2d_col3:
                if st.button("Reset", key="single_neuron_reset_2d", width="stretch"):
                    st.session_state[step_key] = 0
                    st.session_state[playing_key] = False
                    st.session_state[started_key] = False

            st.slider(
                "Selected iteration",
                min_value=0,
                max_value=total_steps - 1,
                value=min(st.session_state[step_key], total_steps - 1),
                step=1,
                key=step_key,
                disabled=not st.session_state[started_key],
            )

    selected_step = min(st.session_state[step_key], total_steps - 1)
    display_step = selected_step if st.session_state[started_key] else 0
    selected_epoch = trajectory["epoch"][display_step]
    selected_loss = trajectory["loss"][display_step]
    if single_task_type == "Classification":
        selected_weights = trajectory["weights"][display_step]
        selected_b = trajectory["b"][display_step]
        selected_probs = trajectory["y_pred"][display_step]
        selected_accuracy = float(np.mean((selected_probs >= 0.5) == y.flatten()))
        tp, tn, fp, fn = classification_confusion_counts(y, selected_probs)
        misclassified_count = fp + fn

        with visual_col:
            if classification_input_count == 1:
                st.subheader("Decision Boundary")
                fig_db = plot_decision_boundary_1d(
                    X,
                    y,
                    float(selected_weights[0]),
                    selected_b,
                    selected_probs,
                    display_step,
                    trajectory,
                )
            else:
                st.subheader("Decision Boundary in Feature Space")
                fig_db = plot_decision_boundary_2d(
                    X,
                    y,
                    float(selected_weights[0]),
                    float(selected_weights[1]),
                    selected_b,
                    selected_probs,
                    display_step,
                    trajectory,
                )
            st.plotly_chart(fig_db, width="stretch")
            st.caption("Black outlined points are misclassified at the selected step.")

            st.subheader("Loss Curve")
            fig_loss = px.line(history_df, x="epoch", y="loss", markers=False)
            fig_loss.add_vline(x=selected_epoch, line_dash="dash", line_color="red")
            fig_loss.update_layout(template="plotly_white", yaxis_title="Binary cross-entropy")
            st.plotly_chart(fig_loss, width="stretch")

        with control_col:
            st.subheader("Current Values")
            st.metric("Path mode", "Manual")
            st.metric("Iteration", f"{selected_epoch}")
            st.metric("Loss", f"{selected_loss:.6f}")
            st.metric("Accuracy", f"{selected_accuracy:.3f}")
            if classification_input_count == 1:
                st.metric("w", f"{float(selected_weights[0]):.4f}")
            else:
                st.metric("w1", f"{float(selected_weights[0]):.4f}")
                st.metric("w2", f"{float(selected_weights[1]):.4f}")
            st.metric("b", f"{selected_b:.4f}")
            confusion_df = pd.DataFrame(
                {
                    "Predicted 0": [tn, fn],
                    "Predicted 1": [fp, tp],
                },
                index=["Actual 0", "Actual 1"],
            )

            def _style_confusion(_df):
                style = pd.DataFrame("", index=_df.index, columns=_df.columns)
                style.loc["Actual 0", "Predicted 0"] = "background-color: rgba(0, 168, 107, 0.25); color: #0a4f3d; font-weight: 700"
                style.loc["Actual 1", "Predicted 1"] = "background-color: rgba(0, 168, 107, 0.25); color: #0a4f3d; font-weight: 700"
                style.loc["Actual 0", "Predicted 1"] = "background-color: rgba(232, 75, 90, 0.25); color: #6f1420; font-weight: 700"
                style.loc["Actual 1", "Predicted 0"] = "background-color: rgba(232, 75, 90, 0.25); color: #6f1420; font-weight: 700"
                return style

            styled_confusion = confusion_df.style.apply(_style_confusion, axis=None)
            st.caption(f"Misclassified points: {misclassified_count}")
            st.dataframe(styled_confusion, width="stretch")
            if not st.session_state[started_key]:
                st.caption("Press Step +1 to begin generating the decision boundary path.")
            st.caption(f"Task: Classification | Inputs: {classification_input_count} | Dataset: {classification_dataset} | Activation: sigmoid")
    else:
        selected_w = trajectory["w"][display_step]
        selected_b = trajectory["b"][display_step]
        w_range = np.linspace(min(initial_w, w) - 2.0, max(initial_w, w) + 2.0, 40)
        b_range = np.linspace(min(initial_b, b) - 2.0, max(initial_b, b) + 2.0, 40)
        W, B, Z = compute_loss_surface_single(X, y, w_range, b_range, single_activation_name, single_task_type)
        visible_trajectory = slice_trajectory(trajectory, display_step)

        with row3d_visual_slot:
            st.subheader("3D Loss Surface")
            fig_3d = plot_loss_surface_single(W, B, Z, visible_trajectory, camera_preset)
            st.plotly_chart(fig_3d, width="stretch")

        with row2d_visual_slot:
            st.subheader("Parameter Space Contour")
            fig_contour = plot_2d_contour(W, B, Z, trajectory, display_step)
            st.plotly_chart(fig_contour, width="stretch")

        with row2d_control_slot:
            st.subheader("Current Values")
            st.metric("Path mode", "Manual")
            st.metric("Iteration", f"{selected_epoch}")
            st.metric("Loss", f"{selected_loss:.6f}")
            st.metric("w", f"{selected_w:.4f}")
            st.metric("b", f"{selected_b:.4f}")
            if not st.session_state[started_key]:
                st.caption("Press Step +1 to begin generating the gradient path.")
            st.caption(f"Task: {single_task_type} | Activation: {single_activation_name}")

# ==================== HIDDEN LAYER PATH ====================
else:
    params, history_df, y_hat, cache, trajectory = train_network(
        X, y, hidden_dim, activation_name, learning_rate, epochs, int(seed)
    )
    total_steps = len(trajectory["epoch"])
    playback_mode = st.radio(
        "Hidden-layer playback mode",
        ["Manual inspection", "Synchronized full-view playback"],
        horizontal=True,
    )
    if playback_mode == "Manual inspection":
        selected_step, is_playing = playback_controls("hidden_layer", total_steps)
    else:
        selected_step, is_playing, _ = sync_playback_controls("hidden_layer", total_steps)
    selected_epoch = trajectory["epoch"][selected_step]
    selected_loss = trajectory["loss"][selected_step]
    selected_grad_w1 = trajectory["grad_norm_W1"][selected_step]
    selected_grad_w2 = trajectory["grad_norm_W2"][selected_step]
    selected_y_hat = trajectory["y_hat"][selected_step]
    selected_cache = trajectory["cache"][selected_step]
    selected_params = trajectory["params"][selected_step]
    
    col1, col2 = st.columns((1.4, 1.0))
    
    with col1:
        st.subheader("Function Approximation")
        fig_fit = go.Figure()
        fig_fit.add_trace(
            go.Scatter(
                x=X.flatten(),
                y=y.flatten(),
                mode="lines",
                name="Target",
                line=dict(width=3),
            )
        )
        fig_fit.add_trace(
            go.Scatter(
                x=X.flatten(),
                y=selected_y_hat,
                mode="lines",
                name="Prediction at selected step",
                line=dict(width=3),
            )
        )
        fig_fit.update_layout(
            xaxis_title="x",
            yaxis_title="y",
            template="plotly_white",
            legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(fig_fit, width="stretch")

    with col2:
        st.subheader("Loss and Gradients")
        fig_loss = px.line(history_df, x="epoch", y="loss", markers=False)
        fig_loss.add_vline(x=selected_epoch, line_dash="dash", line_color="red")
        fig_loss.update_layout(template="plotly_white", yaxis_title="MSE loss")
        st.plotly_chart(fig_loss, width="stretch")

        grad_long = history_df.melt(
            id_vars="epoch",
            value_vars=["grad_norm_W1", "grad_norm_W2"],
            var_name="parameter",
            value_name="gradient norm",
        )
        fig_grads = px.line(grad_long, x="epoch", y="gradient norm", color="parameter")
        fig_grads.add_vline(x=selected_epoch, line_dash="dash", line_color="red")
        fig_grads.update_layout(template="plotly_white", yaxis_title="Gradient norm")
        st.plotly_chart(fig_grads, width="stretch")

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    with metric_col1:
        st.metric("Iteration", f"{selected_epoch}")
    with metric_col2:
        st.metric("MSE Loss", f"{selected_loss:.6f}")
    with metric_col3:
        st.metric("||dW1||", f"{selected_grad_w1:.6f}")
    with metric_col4:
        st.metric("||dW2||", f"{selected_grad_w2:.6f}")

    st.subheader("Inspect Internal Values (Selected Iteration)")
    sample_index = st.slider("Choose sample index", 0, n_samples - 1, min(10, n_samples - 1))

    inspect_df = pd.DataFrame(
        {
            "x": [float(selected_cache["X"][sample_index, 0])],
            "z1_mean": [float(np.mean(selected_cache["Z1"][sample_index, :]))],
            "a1_mean": [float(np.mean(selected_cache["A1"][sample_index, :]))],
            "prediction": [float(selected_cache["A2"][sample_index, 0])],
            "target": [float(y[sample_index, 0])],
            "error": [float(selected_cache["A2"][sample_index, 0] - y[sample_index, 0])],
        }
    )
    st.dataframe(inspect_df, width="stretch")

    with st.expander("Show learned parameters"):
        st.write("W1 shape:", selected_params["W1"].shape)
        st.write("W1 (first column):", selected_params["W1"][:, 0])
        st.write("b1", selected_params["b1"])
        st.write("W2", selected_params["W2"])
        st.write("b2", selected_params["b2"])

    st.info(
        f"Hidden-layer playback supports manual stepping and synchronized full-view playback. To keep the app responsive, this view stores about {MAX_HIDDEN_LAYER_SNAPSHOTS} snapshots and maps the selected step to the nearest recorded epoch. The current playback is {'playing' if is_playing else 'paused'}."
    )
