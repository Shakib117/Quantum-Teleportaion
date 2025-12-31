import numpy as np
import random
I = np.eye(2)
X = np.array([[0,1],[1,0]])
Z = np.array([[1,0],[0,-1]])
H = (1/np.sqrt(2)) * np.array([[1,1],[1,-1]])
def kron(*args):
    result = args[0]
    for a in args[1:]:
        result = np.kron(result, a)
    return result
def apply_gate(st, g, qb, n=3):
    ops = [I]*n
    ops[qb] = g
    U = kron(*ops)
    return U @ st
def cnot(cnt, t, n=3):
    dim = 2**n
    U = np.zeros((dim, dim))
    for i in range(dim):
        b = list(format(i, f'0{n}b'))
        if b[cnt] == '1':
            b[t] = '0' if b[t] == '1' else '1'
        j = int(''.join(b), 2)
        U[j,i] = 1
    return U
def measure(state, qb, n=3):
    probs = [0,0]
    for i, amp in enumerate(state):
        bit = (i >> (n-qb-1)) & 1
        probs[bit] += abs(amp)**2

    result = 0 if random.random() < probs[0] else 1

    new_state = state.copy()
    for i in range(len(state)):
        bit = (i >> (n-qb-1)) & 1
        if bit != result:
            new_state[i] = 0

    new_state /= np.linalg.norm(new_state)
    return result, new_state
theta = np.pi / 4
phi = np.pi / 3

psi = np.array([
    np.cos(theta/2),
    np.exp(1j*phi)*np.sin(theta/2)
])

st = kron(psi, [1,0], [1,0])  # |ψ⟩|00⟩
st = apply_gate(st, H, 1)
st = cnot(1,2) @ st
st = cnot(0,1) @ st
st = apply_gate(st, H, 0)
m0, st = measure(st, 0)
m1, st = measure(st, 1)
if m1 == 1:
    st = apply_gate(st, X, 2)

if m0 == 1:
    st = apply_gate(st, Z, 2)
bst = np.zeros(2, dtype=complex)
for i, amp in enumerate(st):
    if i < 4:
        bst[0] += amp
    else:
        bst[1] += amp

bst /= np.linalg.norm(bst)
print("Original |ψ⟩:", psi)
print("Teleported |ψ⟩:", bst)
