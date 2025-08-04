## Intuition

#### Our goal is...
given a set of datapoints ($X$, in the form of a pandas Series) and their corresponding outputs ($y$, also in the form of a pandas Series), we want to find a weight ($w$, float) and bias ($b$, float) which "best" describes the relationship between $X$ and $y$. We get from this a model which can "predict" an unseen $X$ value's corresponding $y$ value.

##### Without knowing where to start...
we might assign $w$ and $b$ to both be $0$, giving us a starting model of $\hat{y} = wX + b$, where $\hat{y}$ is the "predicted" $y$ value based on our model.

From here, we can assess how well $w$ and $b$ being $0$ describes the data. We can do this by measuring their **cost**. The "best" model would have the lowest cost.

For a given datapoint $X_i$, we have its corresponding $\hat{y}_i$. The **cost** (J) of the model at this $X_i$ might be $J(w, b) = (wX_i + b) - y_i$.

For a larger set of data, the **cost** might then be the sum of the cost at these individual $X_i$ values. Hence, $J(w, b) = \sum_{i=0}^{m}(wX_i + b) - y_i$, where $m$ is the number of datapoints minus one. We can adjust this to be proportional to one datapoint by dividing by the total number of datapoints. The convention is to use twice the number of datapoints, for reasons which will be obvious in the next section: $J(w, b) = \frac{1}{2m}\sum_{i=0}^{m}(wX_i + b) - y_i$

The problem with this is that for many datapoints, some of the predictions might be above the "true" outputs while others might be below. This means some of the individual points' costs would be positive while others negative, cancelling each other out. We can solve this by squaring the difference, so it is always positive. Hence, $J(w, b) = \frac{1}{2m}\sum_{i=0}^{m}((wX_i + b) - y_i)^2$

##### Now that we know how "bad" the model is at estimating $y$...
we can adjust $w$ and $b$. A technique often used is **gradient descent**.

At the most basic level, gradient descent algorithms calculate the partial derivative of the cost function with respect to $w$ and $b$. Hence, $\frac{\partial J}{\partial w} = \frac{1}{m}\sum_{i=0}^{m}((wX_i + b) - y_i) * X_i$ and $\frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=0}^{m}(wX_i + b) - y_i$. Notice how the $\frac{1}{2m}$ cancels out perfectly with the result of deriving the square.

The calculated derivatives tell us which "direction" to move $w$ and $b$ in. A positive derivative for $w$, for example, means that increasing it would drive up the cost.

We can use this information by adjusting $w$ and $b$ in the opposite direction, multiplied by some factor called the learning rate, $\alpha$: $w = w - \alpha \frac{\partial J}{\partial w}(w, b)$ and $b = b - \alpha \frac{\partial J}{\partial b}(w, b)$

##### The **gradient descent algorithm**...
is essentially performing this calculation multiple times, updating $w$ and $b$ with each calculation and using the new values in the next calculation. The algorithm is repeated until "convergence," i.e. when the cost function $J(w, b)$ is minimized. For now, we can naively assume that $J$ is minimized after a large number of iterations, say 1500.

##### What we've gotten...
are the $w$ and $b$ values which "best" describe the relationship between $X$ and $y$.

## Code

TBC
