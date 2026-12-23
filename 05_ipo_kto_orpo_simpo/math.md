# Math

Let $R(y)=\log\frac{\pi_\theta(y|x)}{\pi_{ref}(y|x)}$.

**IPO**
$$\mathcal{L}=\mathbb{E}\Big[\big(R(y_w)-R(y_l)-\tfrac{1}{2\tau}\big)^2\Big]$$

**KTO** (z is a reference point, estimated from the KL, no gradient)
$$\mathcal{L}=\mathbb{E}_{good}\big[\lambda_G(1-\sigma(\beta(R-z)))\big]+\mathbb{E}_{bad}\big[\lambda_B(1-\sigma(\beta(z-R)))\big]$$

**ORPO** ($p=\exp$ of the mean token log-probability)
$$\mathcal{L}=-\log p_w-\lambda\log\sigma\Big(\log\tfrac{p_w}{1-p_w}-\log\tfrac{p_l}{1-p_l}\Big)$$

**SimPO**
$$\mathcal{L}=-\log\sigma\Big(\tfrac{\beta}{|y_w|}\log\pi_\theta(y_w|x)-\tfrac{\beta}{|y_l|}\log\pi_\theta(y_l|x)-\gamma\Big)$$
