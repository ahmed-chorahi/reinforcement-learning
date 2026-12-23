# Math

**Proxy gap:** $r_{proxy}(x,y)=r_{true}(x,y)+e(x,y)$. RL finds answers where the error $e$ is large.

**Why KL helps:** $\pi^*\propto\pi_{ref}\,e^{r_{proxy}/\beta}$. An answer the reference almost never writes stays unlikely unless its reward gain is large compared with β.

**DAPO clip-higher:** $\mathrm{clip}(\rho,\,1-\epsilon_{low},\,1+\epsilon_{high})$ with $\epsilon_{high}>\epsilon_{low}$ (for example 0.28 and 0.2).

**Token-level loss:** $\mathcal{L}=\dfrac{\sum_{i,t}\ell_{i,t}}{\sum_i|o_i|}$
