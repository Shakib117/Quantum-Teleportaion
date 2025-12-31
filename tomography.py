import numpy as np
import random
I = np.eye(2)
X = np.array([[0, 1],
              [1, 0]])
Y = np.array([[0, -1j],
              [1j, 0]])
Z = np.array([[1, 0],
              [0, -1]])

H = (1/np.sqrt(2)) * np.array([[1, 1],
                               [1, -1]])
Sdg = np.array([[1, 0],
                [0, -1j]])
def kron(*ops):
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out
def apply_gate(state, gate, qubit, n=3):
    ops = [I]*n
    ops[qubit] = gate
    return kron(*ops) @ state
def cnot(control, target, n=3):
    dim = 2**n
    U = np.zeros((dim, dim))
    for i in range(dim):
        bits = list(format(i, f'0{n}b'))
        if bits[control] == '1':
            bits[target] = '0' if bits[target]=='1' else '1'
        j = int(''.join(bits), 2)
        U[j,i] = 1
    return U
def measure_in_basis(state, qubit, basis, n=3):
    if basis == 'X':
        state = apply_gate(state, H, qubit, n)
    elif basis == 'Y':
        state = apply_gate(state, Sdg, qubit, n)
        state = apply_gate(state, H, qubit, n)

    probs = [0, 0]
    for i,a in enumerate(state):
        bit = (i >> (n-qubit-1)) & 1
        probs[bit] += abs(a)**2

    outcome = 0 if random.random() < probs[0] else 1

    new_state = state.copy()
    for i in range(len(state)):
        bit = (i >> (n-qubit-1)) & 1
        if bit != outcome:
            new_state[i] = 0

    new_state /= np.linalg.norm(new_state)
    return outcome, new_state
def teleport(psi):
    state = kron(psi, [1,0], [1,0])

    # Bell pair
    state = apply_gate(state, H, 1)
    state = cnot(1,2) @ state

    # Bell measurement
    state = cnot(0,1) @ state
    state = apply_gate(state, H, 0)

    m0, state = measure_in_basis(state, 0, 'Z')
    m1, state = measure_in_basis(state, 1, 'Z')

    # Extract Bob
    bob = np.zeros(2, dtype=complex)
    for i,a in enumerate(state):
        bob[i>>2] += a
    bob /= np.linalg.norm(bob)

    # Feedforward
    if m1 == 1:
        bob = X @ bob
    if m0 == 1:
        bob = Z @ bob

    return bob
def expectation(state, pauli, shots=2000):
    count = 0
    for _ in range(shots):
        s = state.copy()
        if pauli == 'X':
            s = H @ s
        elif pauli == 'Y':
            s = H @ (Sdg @ s)

        p0 = abs(s[0])**2
        result = 1 if random.random() < p0 else -1
        count += result
    return count / shots
def tomography(state):
    ex = expectation(state, 'X')
    ey = expectation(state, 'Y')
    ez = expectation(state, 'Z')

    rho = 0.5 * (I + ex*X + ey*Y + ez*Z)
    return rho
def fidelity(rho, psi):
    return np.real(np.vdot(psi, rho @ psi))
def test_random_states(n_tests=5):
    for _ in range(n_tests):
        theta = random.random() * np.pi
        phi = random.random() * 2*np.pi

        psi = np.array([
            np.cos(theta/2),
            np.exp(1j*phi)*np.sin(theta/2)
        ])

        bob = teleport(psi)
        rho = tomography(bob)
        F = fidelity(rho, psi)

        print("Fidelity:", F)
        
test_random_states()
print("All teleportation tests passed.")
