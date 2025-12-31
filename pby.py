import numpy as np
import random
I = np.eye(2)
X = np.array([[0,1],[1,0]])
Z = np.array([[1,0],[0,-1]])
H = (1/np.sqrt(2)) * np.array([[1,1],[1,-1]])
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
def measure(state, qubit, n=3):
    probs = [0,0]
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
theta, phi = 0.7, 1.1
psi = np.array([
    np.cos(theta/2),
    np.exp(1j*phi)*np.sin(theta/2)
])
state = kron(psi, [1,0], [1,0])
state = apply_gate(state, H, 1)
state = cnot(1,2) @ state
state = cnot(0,1) @ state
state = apply_gate(state, H, 0)

m0, state = measure(state, 0)
m1, state = measure(state, 1)

print("Bell measurement:", (m0, m1))
bob = np.zeros(2, dtype=complex)
for i,a in enumerate(state):
    bob[i>>2] += a
bob /= np.linalg.norm(bob)
expected = psi.copy()
if m0 == 1:
    expected = Z @ expected
if m1 == 1:
    expected = X @ expected
print("Bob (uncorrected):", bob)
print("Expected byproduct:", expected)
