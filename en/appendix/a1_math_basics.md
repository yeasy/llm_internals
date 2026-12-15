## A.1 Mathematical Foundations: Quick Reference

### Linear Algebra Basics

**Matrix multiplication** is defined by $$C = AB$$, where $$C_{ij} = \sum_k A_{ik} B_{kj}$$. Its complexity is $$O(M \times N \times K)$$.

**The dot product** $$a \cdot b = \sum_i a_i b_i = \|a\|\|b\|\cos\theta$$ measures how closely two vectors align in direction.

**Transposing a product** reverses the order of the factors. Thus, $$(AB)^T = B^T A^T$$.

### The Softmax Function

$$[\text{softmax}(z)]_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$

Softmax converts a real-valued vector into a probability distribution with nonnegative entries that sum to 1. Adding the same constant to every entry leaves the distribution unchanged. For any scalar $$c$$, $$\text{softmax}(z + c\mathbf{1}) = \text{softmax}(z)$$.

### Cross-Entropy

$$H(p, q) = -\sum_x p(x) \log q(x)$$

When $$p$$ is a one-hot distribution, $$H(p, q) = -\log q(x_{\text{true}})$$.

### Probability and Statistics

**Expectation** $$E[X] = \sum_x x \cdot P(x)$$

**Variance** $$\text{Var}(X) = E[(X - E[X])^2] = E[X^2] - (E[X])^2$$

**Variance of a sum of independent random variables** $$\text{Var}(\sum_i X_i) = \sum_i \text{Var}(X_i)$$

### Derivatives and the Chain Rule

**Chain rule** $$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial x}$$

**Softmax derivative** $$\frac{\partial \text{softmax}(z)_i}{\partial z_j} = \text{softmax}(z)_i (\delta_{ij} - \text{softmax}(z)_j)$$
