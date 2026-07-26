# todo double check this plot, something might be wrong. because the constraints says that the maximum x is in +- 100


import numpy as np
import matplotlib.pyplot as plt

def plot_ellipsoid_from_P(P, center=None, level=1.0, n_u=80, n_v=40,
                          show_wire=True, show_axes=True, ax=None, title=None):
    """
    Plot the ellipsoid {x | (x-c)^T P (x-c) = level} for 3x3 SPD P.
    """
    P = np.asarray(P, dtype=float)
    assert P.shape == (3, 3), "P must be 3x3"

    # Symmetrize (helps with tiny numerical asymmetry)
    P = 0.5 * (P + P.T)

    # Center
    c = np.zeros(3) if center is None else np.asarray(center, dtype=float).reshape(3)

    # Eigen-decomposition (P = V diag(w) V^T)
    w, V = np.linalg.eigh(P)
    if np.any(w <= 0):
        raise ValueError(f"P must be positive definite. Eigenvalues: {w}")

    # Ellipsoid semi-axis lengths for x^T P x = level
    # Along eigenvector i: w_i * y_i^2 = level  =>  y_i = sqrt(level / w_i)
    radii = np.sqrt(level / w)

    # Parameterization of the unit sphere
    u = np.linspace(0, 2*np.pi, n_u)
    v = np.linspace(0, np.pi, n_v)
    uu, vv = np.meshgrid(u, v)

    xs = np.cos(uu) * np.sin(vv)
    ys = np.sin(uu) * np.sin(vv)
    zs = np.cos(vv)
    S = np.stack([xs, ys, zs], axis=0).reshape(3, -1)  # (3, N)

    # Scale sphere -> axis-aligned ellipsoid in eigen-coordinates
    E_local = radii[:, None] * S  # (3, N)

    # Rotate back to world coordinates, add center
    E = (V @ E_local).reshape(3, n_v, n_u)
    X, Y, Z = E[0] + c[0], E[1] + c[1], E[2] + c[2]
    # Create axis
    if ax is None:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    # Surface
    ax.plot_surface(X, Y*1000, Z, rstride=1, cstride=1, alpha=0.15, linewidth=0.1)

    # Optional wireframe (gives depth cues)
    if show_wire:
        ax.plot_wireframe(X, Y*1000, Z, rstride=4, cstride=6, linewidth=0.5, alpha=0.5)

    # Principal axes (eigenvectors)
    # if show_axes:
    #     for i in range(3):
    #         direction = V[:, i]
    #         r = radii[i]
    #         p1 = c - r * direction
    #         p2 = c + r * direction
    #         ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], linewidth=2)

    # Equal aspect ratio
    mins = np.array([X.min(), Y.min(), Z.min()])
    maxs = np.array([X.max(), Y.max(), Z.max()])
    mid = 0.5 * (mins + maxs)
    span = (maxs - mins).max()
    ax.set_xlim(mid[0] - span/2, mid[0] + span/2)
    ax.set_ylim(mid[1] - span/2, mid[1] + span/2)
    ax.set_zlim(mid[2] - span/2, mid[2] + span/2)

    ax.set_xlabel("$G$",fontsize=14)
    ax.set_ylabel("$X$",fontsize=14)
    ax.set_zlabel("$I$", fontsize=14)

    if title is None:
        title = r"Ellipsoid: $(s)^\top P (s)=\mathrm{level}$"
    ax.set_title(title, fontsize=16)

    # Nice viewing angle
    ax.view_init(elev=25, azim=35)

    plt.tight_layout()
    plt.savefig("ellipsoid_3d.pdf", dpi=300)
    plt.close(fig)

def plot_2d_slices_from_P(P, level=1.0, eps=1e-8, title=None):
    """
    Plot 2D ellipsoid slices of x^T P x = level:
      x1-x2 (x3=0), x2-x3 (x1=0), x1-x3 (x2=0)
    """
    fig, axes = plt.subplots(1, 3, figsize=(9, 4))

    slices = [
        (0, 1, "x1", "x2"),
        (1, 2, "x2", "x3"),
        (0, 2, "x1", "x3"),
    ]

    theta = np.linspace(0, 2*np.pi, 400)
    circle = np.stack([np.cos(theta), np.sin(theta)])
    labels = [["$G $", "$X$"],
              ["$X $", "$I$"],
              ["$G $", "$I$"]]

    titles = ["2D Slice on $G-X$", "2D Slice on $X-I$", "2D Slice on $G-I$"]

    for n, (ax, (i, j, xi, xj)) in enumerate(zip(axes, slices)):
        P2 = P[np.ix_([i, j], [i, j])]

        # PSD projection (2D)
        w, V = np.linalg.eigh(P2)
        w = np.maximum(w, eps)
        P2 = (V * w) @ V.T

        # Ellipse radii
        radii = np.sqrt(level / w)

        # Ellipse points
        ellipse = V @ (radii[:, None] * circle)

        # rescale the Xt dim

        if n == 0:
            ax.plot(ellipse[0], ellipse[1] * 1000, linewidth=2)
        elif n == 1:
            ax.plot(ellipse[0] * 1000, ellipse[1] , linewidth=2)
        else:
            ax.plot(ellipse[0], ellipse[1], linewidth=2)

        ax.axhline(0, color="gray", linewidth=0.5)
        ax.axvline(0, color="gray", linewidth=0.5)

        # Principal axes
        # for k in range(2):
        #     d = V[:, k]
        #     r = radii[k]
        #     ax.plot([-r*d[0], r*d[0]], [-r*d[1], r*d[1]], linestyle="--")

        ax.set_aspect("equal")
        ax.set_xlabel(labels[n][0],fontsize=14)
        ax.set_ylabel(labels[n][1] ,fontsize=14)
        ax.set_title(titles[n])

    if title is not None:
        fig.suptitle(title, fontsize=16)

    plt.tight_layout()
    plt.savefig("ellipsoid_2d_slices.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    # Example usage:
    from agent.Model_based.model_based_design_glucose import MATRIX_P

    plot_ellipsoid_from_P(MATRIX_P, center=[0, 0, 0], level=1.0, title="Safety Envelope $(s^T P s =1)$")
    plot_2d_slices_from_P(MATRIX_P, level=1.0, title="2D Slices of Safety Envelope $(s^T P s =1)$")
