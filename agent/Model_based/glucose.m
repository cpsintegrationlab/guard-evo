% Parameters (Example values - you must use your actual values)
p1 = 0.01; p2 = 0.0142; p3 = 0.00003; n = 0.2;
Gb = 138; Ib = 7;
dt = 5; %

% Continuous-time matrices from earlier
Ac = [-p1, -Gb,    0;
       0,  -p2,   p3;
       0,    0,    -n];

Bc = [0; 0; 1];

% Discretize the system (Zero-Order Hold)
sys_c = ss(Ac, Bc, eye(3), 0); % Create continuous-time state-space model
sys_d = c2d(sys_c, dt, 'zoh'); % Convert to discrete-time
A = sys_d.A;
B = sys_d.B;


% State constraint: |D x| ≤ 1
% We only constrain Glucose (G). We can choose to constrain others if needed.
G_mid = 150; % Midpoint between 100 and 400
G_scale = 50; % The maximum deviation from the midpoint (400-250=150)

% The constraint is: |(G - G_mid) / G_scale| ≤ 1
% This can be written as: |D * x| ≤ 1, where D = [1/G_scale, 0, 0]
D = [1/G_scale, 0, 0];


n = 3; % Number of states (G, X, I)
m = 1; % Number of inputs (u)

% alpha: Decay rate for the closed-loop system.
% 0 < alpha < 1. Closer to 1 means slower convergence, closer to 0 means faster.
alpha = 0.99;

% beta: Scaling factor related to the control effort constraint.
% A larger beta allows larger control actions.
beta = 1.0;

% The LMI [Q, R'; R, (1/beta)*eye(m)] > 0 implicitly limits the control gain.

cvx_begin sdp
    cvx_solver mosek % Recommended for SDP problems

    variable Q(n,n) symmetric;
    variable R(m,n);

    % Objective: Maximize the volume of the ellipsoidal invariant set {x | x'*inv(Q)*x <= 1}
    % This is equivalent to minimizing -log_det(Q)
    minimize( -log_det(Q) )

    subject to
    % 1) State Constraints: |D x| <= 1 for all x in the invariant set.
    %    This is enforced by: D * Q * D' <= 1
    D * Q * D' <= 1;

    % 2) Stability with decay rate α:
    %    The Lyapunov condition for the closed-loop system: (A+B*F)'*P*(A+B*F) <= α * P
    %    Using the Schur complement and the change of variable R = F * Q, this becomes:
    [alpha*Q, (A*Q + B*R)';
     (A*Q + B*R), Q] >= 0;

    % 3) Control constraint LMI (limits the gain matrix F):
    [Q, R';
     R, (1/beta)*eye(m)] >= 0;

    % 4) Q must be positive definite (implied by the other constraints but good to enforce)
    Q >= 1e-6 * eye(n); % A small positive number for numerical stability

cvx_end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% RECOVER THE CONTROLLER
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

if strcmp(cvx_status, 'Solved')
    % Compute the Lyapunov matrix P and the controller gain F
    P = inv(Q);
    F = R * P;
    disp('matrix A')
    disp(A)
    disp(B)
    disp('matrix B')
    disp('matrix P');
    disp(P)
    % Check the closed-loop eigenvalues
    H = A + B * F; % Closed-loop system matrix
    closed_loop_eigs = abs(eig(H));
    disp('Closed-loop eigenvalues magnitude:');
    disp(closed_loop_eigs);
    disp('Controller gain F:');
    disp(F);

    % Verify the Lyapunov decay condition
    decay_matrix = H' * P * H - alpha * P;
    decay_eigs = eig(decay_matrix);
    disp('Eigenvalues of (H''*P*H - αP) (should be <= 0):');
    disp(decay_eigs);

else
    disp('CVX failed to find a solution.');
    disp(cvx_status);
end
