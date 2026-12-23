# Math: the RLHF objective

$$\max_\theta\;\mathbb{E}_{x\sim D,\,y\sim\pi_\theta}\big[r_\phi(x,y)\big]-\beta\,\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{SFT}(\cdot\mid x)\big)$$

**Closed-form optimum** (maximise over all distributions, with $\sum_y\pi=1$):

Lagrangian derivative: $r(x,y)-\beta\big(\log\frac{\pi(y|x)}{\pi_{ref}(y|x)}+1\big)-\lambda=0$, so
$$\pi^*(y\mid x)=\frac{\pi_{ref}(y\mid x)\,e^{r(x,y)/\beta}}{Z(x)}$$

- β large: stay near the reference.
- β small: chase the reward.

This formula is the starting point of DPO (folder 04).
