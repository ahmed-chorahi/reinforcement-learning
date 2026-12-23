# Math: AI preference labels

A judge gives a probability that A is better under principle $c$: $p_J(A\succ B\mid x,c)$.

**Soft-label preference loss**
$$\mathcal{L}=-\big[p_J\log\sigma(r_A-r_B)+(1-p_J)\log\sigma(r_B-r_A)\big]$$

**Removing position bias**
$$p=\tfrac12\big[p_J(A\succ B)_{A\ first}+p_J(A\succ B)_{B\ first}\big]$$

**Weighted principles** (as in the toy code): $score(x,y)=\sum_k w_k\,c_k(x,y)$.
