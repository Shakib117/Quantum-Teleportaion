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
    ops = [I] * n
    ops[qubit] = gate
    return kron(*ops) @ state
def cnot(control, target, n=3):
    dim = 2**n
    U = np.zeros((dim, dim))
    for i in range(dim):
        bits = list(format(i, f'0{n}b'))
        if bits[control] == '1':
            bits[target] = '0' if bits[target] == '1' else '1'
        j = int(''.join(bits), 2)
        U[j, i] = 1
    return U
def measure_in_basis(state, qubit, basis, n=3):
    # Rotate basis → Z
    if basis == 'X':
        state = apply_gate(state, H, qubit, n)
    elif basis == 'Y':
        state = apply_gate(state, Sdg, qubit, n)
        state = apply_gate(state, H, qubit, n)

    # Z measurement
    probs = [0, 0]
    for i, amp in enumerate(state):
        bit = (i >> (n - qubit - 1)) & 1
        probs[bit] += abs(amp)**2

    outcome = 0 if random.random() < probs[0] else 1

    new_state = state.copy()
    for i in range(len(state)):
        bit = (i >> (n - qubit - 1)) & 1
        if bit != outcome:
            new_state[i] = 0

    new_state /= np.linalg.norm(new_state)
    return outcome, new_state
theta = 0.9
phi = 1.3

psi = np.array([
    np.cos(theta / 2),
    np.exp(1j * phi) * np.sin(theta / 2)
])
state = kron(psi, [1, 0], [1, 0]) 
state = apply_gate(state, H, 1)
state = cnot(1, 2) @ state
state = cnot(0, 1) @ state
state = apply_gate(state, H, 0)

m0, state = measure_in_basis(state, 0, 'Z')
m1, state = measure_in_basis(state, 1, 'Z')

print("Bell measurement (m0, m1):", (m0, m1))
bob = np.zeros(2, dtype=complex)
for i, amp in enumerate(state):
    bob[i >> 2] += amp
bob /= np.linalg.norm(bob)
if m1 == 1:
    bob = X @ bob
if m0 == 1:
    bob = Z @ bob
fidelity = abs(np.vdot(psi, bob))**2
print("Teleportation fidelity:", fidelity)
def measure_single_qubit(state, basis):
    if basis == 'X':
        state = H @ state
    elif basis == 'Y':
        state = H @ (Sdg @ state)

    probs = [abs(state[0])**2, abs(state[1])**2]
    return 0 if random.random() < probs[0] else 1
print("Bob measurement Z:", measure_single_qubit(bob, 'Z'))
print("Bob measurement X:", measure_single_qubit(bob, 'X'))
print("Bob measurement Y:", measure_single_qubit(bob, 'Y'))
