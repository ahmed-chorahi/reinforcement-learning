# Math: PPO

**Ratio:** $\rho_t=\dfrac{\pi_\theta(a_t\mid s_t)}{\pi_{old}(a_t\mid s_t)}$

**Clipped objective (maximise):**
$$L^{clip}=\mathbb{E}\big[\min(\rho_t A_t,\;\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)\big]$$

**TD error and GAE:**
$$\delta_t=r_t+\gamma V(s_{t+1})-V(s_t),\qquad A_t=\delta_t+\gamma\lambda A_{t+1}$$
λ=0 gives low variance and more bias. λ=1 gives Monte Carlo: less bias, more variance.

**Critic loss:** $L^V=(V_\psi(s_t)-R_t)^2$, with target $R_t=A_t+V(s_t)$.

**Total loss (minimise):**
$$\mathcal{L}=-L^{clip}+c_v L^V+\beta\,\mathrm{KL}(\pi_\theta\,\|\,\pi_{ref})$$

**Worked example.** ε=0.2, A=+1, ρ=1.5: min(1.5, 1.2)=1.2, a constant, so no further push. With A=−1, ρ=1.5: min(−1.5, −1.2)=−1.5, so the gradient remains and can undo the mistake.
