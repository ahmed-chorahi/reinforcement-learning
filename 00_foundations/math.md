# Math: policy gradient

**Policy of a whole answer** (chain rule):
$$\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t})$$

**Goal:**
$$J(\theta)=\mathbb{E}_{x\sim D,\;y\sim\pi_\theta}[r(x,y)]$$

**Log-derivative trick.** Since $\nabla\pi=\pi\nabla\log\pi$:
$$\nabla J=\sum_y \nabla\pi_\theta(y)\,r(y)=\sum_y \pi_\theta(y)\nabla\log\pi_\theta(y)\,r(y)=\mathbb{E}\big[r(y)\,\nabla\log\pi_\theta(y)\big]$$

**Baseline.** For any $b$ that does not depend on $y$:
$$\mathbb{E}[b\,\nabla\log\pi_\theta(y)]=b\,\nabla\sum_y\pi_\theta(y)=b\,\nabla 1=0$$
so
$$\nabla J=\mathbb{E}\Big[(r-b)\sum_t\nabla\log\pi_\theta(y_t\mid x,y_{<t})\Big]$$

**SFT for comparison:** maximise $\mathbb{E}_{(x,y)\sim data}[\log\pi_\theta(y\mid x)]$. RL has the same form, but samples come from the model and are weighted by $(r-b)$.
