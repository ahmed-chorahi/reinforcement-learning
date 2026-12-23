# Math: Bradley-Terry

$$P(y_w\succ y_l\mid x)=\frac{e^{r_\phi(x,y_w)}}{e^{r_\phi(x,y_w)}+e^{r_\phi(x,y_l)}}=\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)$$

Negative log-likelihood:
$$\mathcal{L}(\phi)=-\mathbb{E}\big[\log\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))\big]$$

With $\Delta=r_w-r_l$: $\partial\mathcal{L}/\partial\Delta=-(1-\sigma(\Delta))$. Pairs the model already ranks confidently give almost no gradient.

At $\Delta=0$ the loss is $\log 2\approx0.693$. A loss stuck there means nothing is being learned.
