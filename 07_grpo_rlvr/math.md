# Math: GRPO

For prompt $q$, sample $G$ answers with rewards $r_1..r_G$.
$$\hat A_i=\frac{r_i-\mathrm{mean}(r)}{\mathrm{std}(r)}$$

$$J=\mathbb{E}\left[\frac1G\sum_{i}\frac1{|o_i|}\sum_t\min\big(\rho_{i,t}\hat A_i,\;\mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\big)-\beta\,D_{KL}(\pi_\theta\|\pi_{ref})\right]$$

**KL estimator from DeepSeekMath** (per token), with $u=\pi_{ref}/\pi_\theta$:
$$D_{KL}\approx u-\log u-1\;\ge 0$$

**Worked example.** Rewards (1, 0, 0, 1): mean 0.5, sample std 0.577, advantages (+0.87, −0.87, −0.87, +0.87).
