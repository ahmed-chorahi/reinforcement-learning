# Math: deriving DPO

From folder 03: $\pi^*(y|x)=\pi_{ref}(y|x)\,e^{r(x,y)/\beta}/Z(x)$.

Solve for the reward:
$$r(x,y)=\beta\log\frac{\pi^*(y|x)}{\pi_{ref}(y|x)}+\beta\log Z(x)$$

Put it into Bradley-Terry. $Z(x)$ cancels in the difference:

$$\mathcal{L}_{DPO}=-\mathbb{E}\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}-\beta\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right)\right]$$

**Gradient.** With $u$ the argument of σ:
$$\nabla\mathcal{L}=-\beta\,\sigma(-u)\big[\nabla\log\pi_\theta(y_w)-\nabla\log\pi_\theta(y_l)\big]$$
$\sigma(-u)$ is large when the pair is still ranked wrongly.

At the start θ = ref, so u = 0 and the loss is log 2 ≈ 0.693.
