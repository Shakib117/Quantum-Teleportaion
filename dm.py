import numpy as np
import random
I = np.eye(2)
X = np.array([[0,1],[1,0]])
Y = np.array([[0,-1j],[1j,0]])
Z = np.array([[1,0],[0,-1]])
def ket_to_rho(psi):
    return np.outer(psi, psi.conj())
def fidelity(rho, psi):
    return np.real(np.vdot(psi, rho @ psi))
def dephase(rho, p):
    return (1 - p) * rho + p * (Z @ rho @ Z)
def ideal_teleport(psi):
    return ket_to_rho(psi)
def teleport_with_delay(psi, gamma, delay):
    rho = ideal_teleport(psi)

    p = 1 - np.exp(-gamma * delay)
    rho_noisy = dephase(rho, p)

    return rho_noisy
def analyze_delay_effect():
    psi = np.array([
        np.cos(0.9/2),
        np.exp(1j*1.2)*np.sin(0.9/2)
    ])

    gamma = 0.5
    delays = np.linspace(0, 5, 20)

    print("Delay\tFidelity")
    for t in delays:
        rho = teleport_with_delay(psi, gamma, t)
        F = fidelity(rho, psi)
        print(f"{t:.2f}\t{F:.4f}")
analyze_delay_effect()
