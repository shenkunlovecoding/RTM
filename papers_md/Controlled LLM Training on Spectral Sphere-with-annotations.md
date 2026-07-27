# Controlled LLM Training on Spectral Sphere

**Tian Xie**[1][*] **Haoming Luo**[2] **Haoyu Tang**[2] **Yiwen Hu**[2] **Jason Klein Liu Qingnan Ren**[1] **Yang Wang**[1] **Wayne Xin Zhao**[2] **Rui Yan**[3] **Bing Su**[2] **Chong Luo**[1] **Baining Guo**[1]

1Microsoft Research Asia 2Renmin University 3Wuhan University

**Project Page:** `Spectral-Sphere-Optimizer`

## Abstract

Scaling large models requires optimization strategies that ensure rapid convergence grounded in stability. Maximal Update Parametrization ( _**µ**_ P) provides a theoretical safeguard for width-invariant Θ(1) activation control, whereas emerging optimizers like Muon are only “half-aligned” with these constraints: they control updates but allow weights to drift. To address this limitation, we introduce the **Spectral Sphere Optimizer (SSO)** , which enforces strict module-wise spectral constraints on both weights and their updates. By deriving the steepest descent direction on the spectral sphere, SSO realizes a fully _**µ**_ P-aligned optimization process. To enable - large scale training, we implement SSO as an efficient parallel algorithm within Megatron. Through extensive pretraining on diverse architectures, including Dense 1.7B, MoE 8B-A1B, and 200-layer DeepNet models, SSO consistently outperforms AdamW and Muon. Furthermore, we observe significant practical stability benefits, including improved MoE router load balancing, suppressed outliers, and strictly bounded activations.


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0001-07.png)


10 [2]<br>AdamW AdamW<br>Muon Muon<br>10 [3] Spectral Sphere Spectral Sphere<br>10 [1]<br>10 [2]<br>10 [0]<br>10 [1]<br>10 [−1]<br>10 [0]<br>0 5000 10000 15000 20000 0 5000 10000 15000 20000<br>Training Steps Training Steps<br>(a)  AbsMax  (outliers) of Attention Activations (b)  RMS  of FFN Activations<br> (Outliers) RMS<br>AbsMax FFN Hidden State<br>Attn Hidden State<br>**----- End of picture text -----**<br>


Figure 1: **Training dynamics of Dense-1.7B activations (log-scaled cross-layer averages).** Our Spectral Sphere maintains constant activation magnitudes throughout training because its _**µ**_ P-metrized constraints on the spectral manifold ensure that the activation `RMS` remains at Θ(1) scale. Muon activations show a mild drift due to learning rate decay and weight decay. By contrast, AdamW proves the most unstable, generating significantly larger activations, with attention `AbsMax` and FFN `RMS` reaching _∼_ 100 _×_ magnitude compared to those spectral optimizers.

> *Corresponding to unakar666@gmail.com

## Contents


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0002-01.png)


||||||||||||||||||||||||||||||||||||||||||
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|1|Introduction|3|
|2|Preliminary|3|
|2.1|Maximal Update Parametrization (|µ|P)|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|3|
|2.2|Steepest Descent under Different Norms|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|4|
|2.3|Muon Optimizer .|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|4|
|3|Method|5|
|3.1|Optimization Target Formulation|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|5|
|3.2|First-Order Tangent Space Constraint|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|6|
|3.3|Second-Order Manifold Constraint|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|7|
|3.4|Overall Algorithm & Interpretation|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|7|
|4|Algorithm Details|8|
|4.1|Spectral Radius Scale|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|8|
|4.2|Learning Rate Scaler|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|8|
|4.3|Module Granularity|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|9|
|5|Infrastructure Design|10|
|5.1|Bottleneck Analysis|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|10|
|5.2|Optimization Pipeline|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|10|
|5.3|Future Improvements|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|11|
|6|Scaling Experiments|12|
|6.1|Experimental Setup|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|12|
|6.2|Dense 1.7B|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|12|
|6.3|MoE 8B-A1B|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|12|
|6.4|DeepNet 200-Layer|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|13|
|7|Discussion|14|
|A|Appendix|19|
|A.1|Duality with Spectral Norm|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|19|
|A.2|Proofs:|Localization of the Root of|h|(|λ|)|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|19|
|A.3|Dynamic Spectral Weight Decay|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|20|
|A.4|MoE Routing Scaling Factor|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|21|
|A.5|µ|P Width Scaling|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|.|22|

**----- End of picture text -----**<br>

## 1 Introduction

LLM training is, at its core, a pursuit of **convergence speed** grounded in the necessity of **stability** . While the community has explored various optimization strategies, we argue that the essential principle governing training stability is the _Maximal Update Parametrization_ ( _**µ**_ P) [Yang et al., 2023]. By mandating that the spectral norms of weights and updates scale as Θ(� _d_ out _/d_ in) to ensure widthinvariant activations remains Θ(1) scale, _**µ**_ P serves as the mathematical safeguard against activation explosions [Takase et al., 2025]. However, the current landscape is saturated with methods that fail to satisfy these fundamental conditions. Conventional soft regularization methods, such as decoupled weight decay or initialization strategies, prove insufficient over long training horizons [Kosson et al., 2025]. This unconstrained weight drift destabilizes the _effective step size_ (update-to-weight ratio) and degrades feature learning.

On the other side of the spectrum lies the pursuit of optimal convergence. The recent Muon optimizer [Jordan et al., 2024] has demonstrated remarkable efficiency, often interpreted as steepest descent under the spectral norm. In analyzing Muon, we uncover a surprising insight: it acts as a **“halfaligned”** solution to the _**µ**_ P constraints. However, maintaining stable features requires constraining not only the updates but also the weights themselves. Unstable activations like attention logits explosion were still observed in Muon training [Kimi Team et al., 2025]. Consequently, practitioners are forced to rely on “non-essential” architectural patches to artificially force stability — ranging from aggressive normalization schemes like SandwichNorm [Ding et al., 2021] and QK-Norm [Henry et al., 2020], to ad-hoc fixes like logit softcapping [Kimi Team et al., 2025] — often at the cost of model expressivity and requiring extensive hyperparameter tuning. This observation motivates a fundamental question:

## _What if an optimizer could simultaneously satisfy the steepest descent property for_ _**convergence speed** and the strict_ _**µ** P constraints for_ _**fundamental stability** ?_

To answer this, we propose the mathematically unique solution that unifies these two objectives. By identifying the spectral sphere as the natural manifold for stable feature learning, SSO derives the steepest descent direction constrained within this geometry. Unlike heuristic manifold projection methods [Xie et al., 2025, Pethick et al., 2025], SSO solves a constrained optimization problem in the tangent space via a Lagrange multiplier search, followed by a retraction step to map the trajectory back onto the spectral sphere.

To enable large-scale training, we offer a systematic implementation in Megatron. We provide principled guidelines for spectral preconditioned optimization, specifically deriving the optimal _learning rate scaler_ , determining the critical _atomic module granularity_ , and identifying the optimal _spectral radius_ to control activation at optimal scales precisely. These offer a robust recipe for large-scale training. Specifically to mitigate the overhead of the iterative root solver, we utilize a novel distributed strategy centered on atomic module sharding[Nvidia, 2025]. This technique partitions fused params into independent spectral units, enabling communication-free local updates. We further address solver-induced workload imbalance through a size-aware ping-pong placement strategy, and accelerate matrix operations using adaptive kernel dispatcher, alongside multi-stream execution and singular vector caching.

Empirically, we validate SSO through extensive pretraining experiments across various scales, including Dense 1.7B, MoE 8B-A1B, and 200-layer DeepNet models. SSO consistently outperforms AdamW and Muon while uniquely preserving stable _**µ**_ P learning rate transfer. Notably, it yields superior training dynamics: it significantly improves MoE router load balancing, suppresses outliers in deep networks, and strictly bounds activations within a tunable scale.

## 2 Preliminary

## 2.1 Maximal Update Parametrization (** _**µ**_ **P)

_**µ**_ P prescribes how activations and weight updates should scale with width to preserve feature learning [Yang et al., 2023]. Ideal feature learning requires the scale of activations to remain as invariant as possible. We use **operator norm** to characterize how the norm of activations changes through a linear layer.

Considering a linear layer _**y**_ = _**W x**_ with _**W** ∈_ R _[d]_[out] _[×][d]_[in] _,_ _**x** ∈_ R _[d]_[in] , the RMS norm is defined as


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0004-01.png)


while the RMS-to-RMS operator norm is defined as


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0004-03.png)


_**µ**_ P scale invariance requires maintaining _∥_ _**y** ∥_ rms = _∥_ _**x** ∥_ rms = Θ(1) _,_ which is equivalent to enforcing the RMS-to-RMS condition _∥_ _**W** ∥_ rms _→_ rms = _∥_ _**W** ∥_ 2� _d_ in _/d_ out = Θ(1) _._ This induces the following spectral norm constraint on the weight matrix _∥_ _**W** ∥_ 2 = Θ( ~~�~~ _d_ out _/d_ in) _._ A similar requirement applies to parameter updates; together, we refer to these as the spectral _**µ**_ P condition below.

## Spectral** _**µ**_ **P Condition

Yang et al. [2023] shows that preserving _scale-invariant activations_ for feature learning requires the same law to hold for both weights and their updates:


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0004-07.png)


## 2.2 Steepest Descent under Different Norms

Following metrized deep learning [Bernstein and Newhouse, 2024], many successful optimizers (e.g. AdamW [Loshchilov and Hutter, 2019], Shampoo [Gupta et al., 2018], Prodigy [Mishchenko and Defazio, 2024]) can be interpreted as **first-order** methods without convexity assumptions. Specifically, after switching off exponential moving averages, these algorithms reduce to instances of steepest descent governed by distinct norms. Under this framework, an optimizer is fundamentally defined by a weight update **Φ** that minimizes a quadratic model of the loss:


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0004-10.png)


The update is thus determined by two priors: a **norm** _∥·∥_ assigned according to the specific _functional role_ of the module, and a **sharpness** _λ_ that governs the update scale. The solution is as follows:

## Definition 1: Steepest Descent Update

Given a norm _∥·∥_ that endows the parameter space with a geometry, the **steepest descent update** is


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0004-14.png)


Here, _∥_ _**G** ∥†_ := max _∥_ _**T** ∥≤_ 1 _⟨_ _**G** ,_ _**T** ⟩_ is the **dual norm** of the gradient _**G**_ induced by _∥·∥_ .

This perspective unifies diverse algorithms by mapping them to their underlying geometries: SGD corresponds to Frobenius norm _∥·∥F_ , Adam to _l∞_ norm, and Shampoo to spectral norm _∥·∥_ 2.

## 2.3 Muon Optimizer

Following the framework of metrized deep learning (Section 2.2), Muon [Jordan et al., 2024] can be interpreted as steepest descent under the **spectral norm** . For a 2D weight matrix _**W**_ , the spectral norm _∥· ∥_ 2[1] gives the tightest bound on the matrix’s input-output gain:


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0004-19.png)


> 1 For vectors, _∥_ _**v** ∥_ 2 denotes the _ℓ_ 2 norm; for matrices, _∥_ _**W** ∥_ 2 denotes the (induced _ℓ_ 2 _→ ℓ_ 2) spectral norm.

By choosing the spectral norm to constrain the update direction **Φ** , the steepest descent direction is uniquely given by the **matrix sign function (msign)** (Appendix A.1):


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0005-01.png)


where _**G**_ = _**U**_ **Σ** _**V**[⊤]_ is the singular value decomposition (SVD). The msign operation orthogonalizes the gradient, equalizing all active singular directions and yielding a spectrum isotropic update. A key contribution of Muon is the efficient approximation of msign( _**G**_ ) via Newton–Schulz iterations which can be implemented on GPUs.

However, Muon constrains only the backward update **Φ** , leaving the forward weights _**W**_ unconstrained. This often leads to unstable _**µ**_ P feature learning in hidden states rms, motivating our development of **a fully aligned approach that constrains both** _**W**_ **and Φ** .


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0005-04.png)


**----- Start of picture text -----**<br>
Muon Optimizer Spectral Sphere Optimizer<br>3.4649 3.4578<br>3.4 3.4<br>3.2 3.1240 3.2 3.1119<br>3.0 3.0<br>2.8506 2.8383<br>2.8 2.8<br>2.6608 2.6481<br>2.6 LR 2.6<br>width=256 width=512 width=1024 width=2048 Min Loss<br>3e-3 5e-3 7e-3 9e-31e-2 1.5e-2 2e-2 3e-2 3e-3 5e-3 7e-3 9e-31e-2 1.5e-2 2e-2 3e-2<br>Val Loss Val Loss<br>**----- End of picture text -----**<br>


Figure 2: _**µ**_ **P width scaling across 25** _×_ **model size (70M to 1.8B).** Although _**µ**_ P aims for widthinvariant scaling, Muon still exhibits notable optimal learning-rate drift. In contrast, our Spectral Sphere achieves stable LR transfer, while also obtaining **lower optimal loss than** Muon. More details and related experiments are provided in Appendix A.5.

## 3 Method

## 3.1 Optimization Target Formulation

We start by focusing on a hidden layer matrix _**W** ∈_ R _[d]_[out] _[×][d]_[in] . To satisfy the spectral _**µ**_ P scaling condition in Section 2.1, we set the spectral scale to target radius _R_ :


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0005-09.png)


Following metrized deep learning (Section 2.2), we define the unit update **Φ** as the solution to a constrained optimization problem:

## Formulation: Steepest Descent on the Spectral Sphere

We perform **steepest descent** under the **spectral norm** , constraining both the **weights** and the **updates** to a spectral sphere of radius _R_ . Specifically, we parameterize the update step as ∆ _**W**_ = _ηR_ **Φ** , where _η_ is the base learning rate. The update direction **Φ** is the solution to:


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0005-13.png)

## 3.2 First-Order Tangent Space Constraint

Assisted by the uniqueness of the top singular value[2] , the spectral norm _∥_ _**W** ∥_ 2 is differentiable with gradient **Θ** := _∇_ _**W** ∥_ _**W** ∥_ 2 = _**u**_ 1 _**v**_ 1 _[⊤]_[,][where][ (] _**[u]**_[1] _[,]_ _**[ v]**_[1][)][ are the principal left and right singular] vectors [Watson, 1992]. We consider a first-order Taylor Expansion of the spectral norm around _**W**_ :

_∥_ _**W** − ηR_ **Φ** _∥_ 2 = _∥_ _**W** ∥_ 2 _− ηR⟨_ **Θ** _,_ **Φ** _⟩_ + _O_ ( _η_[2] _R_[2] _∥_ **Φ** _∥_ 2[2][)] _[.]_ (9)

To enforce the invariance condition _∥_ _**W** − ηR_ **Φ** _∥_ 2 = _∥_ _**W** ∥_ 2, the first-order term must vanish, which implies the tangent constraint: _⟨_ **Θ** _,_ **Φ** _⟩_ = 0. Equation (8) thus reduces to

max _⟨_ _**G** ,_ **Φ** _⟩_ s.t. _∥_ **Φ** _∥_ 2 = 1 _, ⟨_ **Θ** _,_ **Φ** _⟩_ = 0 _._ (10) **Φ**

We then introduce a _Lagrange multiplier λ_ and maximize _Lagrangian L_ ( **Φ** _, λ_ ) = _⟨_ _**G**_ + _λ_ **Θ** _,_ **Φ** _⟩_ under constraint _∥_ **Φ** _∥_ 2 = 1. The analytical solution and numerical method are summarized below.


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0006-06.png)


**----- Start of picture text -----**<br>
||||||||||||||||||||
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Solution:|Tangent Space Update via|λ|-Search|
|For a fixed|λ|, the steepest descent direction is (proof in Appendix A.1):|
|Φ|[⋆]|(|λ|) = msign(|G|+|λ|Θ|)|,|(11)|
|where|λ|[⋆]|is the unique root of the constraint function:|
|h|(|λ|[⋆]|) :=|⟨|Θ|,|msign(|G|+|λ|[⋆]|Θ|)|⟩|= 0|.|(12)|
|Theoretical Properties|(proof in Appendix A.2, visualized in Figure 3):|
|i)|Monotonicity:|The function|h|(|λ|) is monotonically non-decreasing and transitions from|−|1|
|to +1 as|λ|varies from|−∞|to +|∞|.|
|ii)|Root|Localization:|The|solution|λ|[⋆]|is|strictly|bounded|within|the|interval|
|[|−|2|∥|G|∥∗,|2|∥|G|∥∗|], providing a finite search space|[a]|.|
|Numerical Algorithm|(overhead analysis in Section 5):|
|Given the monotonic nature of|h|(|λ|), we locate|λ|[⋆]|efficiently:|
|▷|Bracketing:|Leveraging monotonicity, we start from|λ|= 0 and exponentially expand the|
|search bracket in the opposite direction of the sign of|h|(0) until the root is enclosed.|
|▷|Bisection:|We isolate|λ|[⋆]|via standard bisection within the bracketed interval.|
|a|Nuclear norm|∥·∥∗|is the sum of singular values.|

**----- End of picture text -----**<br>


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0006-07.png)


1.00 5 repeats 1.00 5 repeats<br>0.75 Averaged h(¸) 0.75 Averaged h(¸)<br>0.50 Averaged ¸ [⋆] 0.50 Averaged ¸ [⋆]<br>0.25 0.25<br>0.00 0.3 Zoom: [-0.01, 0.01] 0.00 0.3 Zoom: [-0.01, 0.01]<br>0.2 0.2<br>−0.25 0.1 −0.25 0.1<br>−0.50 −0.10.0 (3.01e-5, -7.13e-5) −0.50 −0.1 0.0 (3.80e-4, 2.86e-5)<br>−0.75 −0.2−0.3 −0.75 −0.2−0.3<br>−0.010 −0.005 0.000 0.005 0.010 −0.010 −0.005 0.000 0.005 0.010<br>−1.00 −1.00<br>−1.00 −0.75 −0.50 −0.25 0.00 0.25 0.50 0.75 1.00 −1.00 −0.75 −0.50 −0.25 0.00 0.25 0.50 0.75 1.00<br>¸ ¸<br>(a) 1024  ×  3072 matrix (b) 4096  ×  1024 matrix<br>)(¸h )(¸h<br>**----- End of picture text -----**<br>


Figure 3: **Empirical curves of** _h_ ( _λ_ ) = _⟨_ **Θ** _,_ msign( _**G**_ + _λ_ **Θ** ) _⟩_ **for random matrices** . _h_ ( _λ_ ) is monotonic non-decreasing in _λ_ , and its root _λ[⋆]_ lies close to zero (proof in Appendix A.2). Here, each curve is obtained by averaging over 5 repeats, and each matrix is initialized from _N_ (0 _,_ 0 _._ 02[2] ).

> 2Numerical coincidence of singular values is a measure-zero event for random matrices [Tao and Vu, 2014]. Quantitatively, it occurs with probability at most exp( _−c_ max( _d_ in _, d_ out)) [Han, 2025].

## 3.3 Second-Order Manifold Constraint

Note that the remainder _O_ ( _η_[2] _R_[2] _∥_ **Φ** _∥_ 2[2][)][in][Equation][(9)][may][accumulate][over][iterations,][causing] gradual drift off the spectral sphere. To enforce the exact constraint _∥_ _**W** ∥_ 2 = _R_ throughout training, we apply a retraction step that projects the weights back onto the manifold:


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0007-02.png)


While the retraction is conceptually a post-update projection, we implement it as a pre-update correction for efficiency, which is operationally equivalent. This reordering allows us to invoke the computationally expensive Power Iteration only once per step, reusing the resulting singular triplet for both the manifold retraction and the tangent projector **Θ** (Lines 6–9 in Algorithm 1).

The retraction strictly constrains _∥_ _**W** ∥_ 2 = _R_ , which via Equation (14), automatically bounds the weight magnitudes. As a result, weight decay, which is primarily introduced to limit the weight scale, becomes redundant. We therefore **eliminate weight decay** in hidden 2D weights[3] , removing a sensitive hyperparameter from training. More details can be found in Appendix A.3.


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0007-05.png)


## 3.4 Overall Algorithm & Interpretation

## **Algorithm 1** Spectral Sphere Optimizer (SSO)


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0007-08.png)


**----- Start of picture text -----**<br>
||||||||||||||||||||||||||||
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Require:|Initial|2D weights|W|0|∈|R|[d]|[out]|[×][d]|[in]|,|spectral|µ|P|scaler|R|=|�|d|out|/d|in,|learning|rate|η|,|
|momentum coefficient|β|, precision tolerance|ϵ|
|1:|Initialize:|W|0|←|R ·|W|0|/∥|W|0|∥|2,|M|0|←|0|
|2:|for|t|= 0|,|1|, . . .|do|
|3:|G|t|←∇|W|L|(|W|t|)|
|4:|M|�|t|←|β|M|t|+ (1|−|β|)|G|t|
|5:|M|t|←|M|t/∥|M|t∥F|▷|Normalize for Numerical Stability|
|// 1.|Spectral Geometry Analysis|
|6:|(|σt,|u|t,|v|t|)|←|PowerIteration(|W|t|)|▷|Top Singular Value & Vectors|
|7:|Θ|t|←|u|t|v|t|[⊤]|▷|Tangent Space Projector|
|// 2.|Retraction to Spectral Sphere|
|8:|W|t|←|W|t · R/σt|
|// 3.|Steepest Descent Lagrange Solver|
|9:|Define|h|(|λ|) :=|⟨|Θ|t,|msign(|M|[�]|t|+|λ|Θ|t|)|⟩|
|10:|λ|[∗]|t|[←]|[Bisection(]|[h,]|[ tolerance][ =]|[ ϵ]|[)]|▷|Find root of|h|(|λ|) = 0|
|// 4.|µP-Scaled Update|
|11:|Φ|t|←|msign(|M|[�]|t|+|λ|[∗]|t|[Θ]|[t]|[)]|
|12:|W|t|+1|←|W|t −|η · R ·|Φ|t|▷|µ|P Style Update|
|13:|end for|

**----- End of picture text -----**<br>


In this paper, we set AdamW and Muon as baselines. Additionally, we introduce MuonSphere, a variant similar to Scion [Pethick et al., 2025][4] , which can be viewed as Spectral Sphere with _λ_ = 0. While Spectral Sphere follows a steepest-descent approach, MuonSphere simply normalizes 2D hidden weights onto the spectral sphere before each update. Figure 4 provides a sketch of the latter three spectral-preconditioned optimizers’ update.

> 3We still apply weight decay to 1D params (e.g. `Embedding` , `RMSNorm` ) for possible scaling stability, although our ablations on 1.7B model suggest that disabling 1D params may actually be slightly better.

> 4Unlike Scion,which applies ColNorm _→_ Spectral _→_ Sign ( _l∞_ ) norm chain throughout the network, MuonSphere retains Sign _→_ Spectral _→_ Sign norm scheme. We found ColNorm input hurts performance.

![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0008-00.png)


Figure 4: **Geometry of Steepest Descent Update Directions.** The left solid arc denotes the _**W**_ sphere, while the right dotted arc denotes the ∆ _**W**_ sphere (unit **Φ** scaled by _η_ ). The shaded region represents the feasible set within the _tangent space_ of the _**W**_ sphere at step _**W** i_ . Under weight constraint, projecting _**G**_ onto the tangent space (Spectral Sphere) yields the largest update angle.

## 4 Algorithm Details

## 4.1 Spectral Radius Scale

Given the target spectral radius


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0008-05.png)


the constant _c_ serves as a scalar that sets the branch output magnitude relative to the residual stream. By tuning _c_ , one can precisely control the signal-to-noise ratio along the deep residual path, balancing the contributions of the Attention/FFN blocks against the skip connection. Properly choosing _c_ is therefore essential for stabilizing depth-wise signal propagation in Transformers.


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0008-07.png)


**----- Start of picture text -----**<br>
c = 0:1 c = 0:5 c = 1:0 c = 2:0 c = 10:0<br>2.90 10 [5] 10 [2]<br>2.85 10 [4] 10 [1]<br>2.80 10 [0]<br>2.75 10 [3] 10 [−1]<br>2.70 10 [−2]<br>10 [2]<br>2.65 10 [−3]<br>2.60 10 [1] 10 [−4]<br>1e-3 5e-3 1e-2 5e-2 2000 4000 6000 8000 10000 2000 4000 6000 8000 10000<br>Learning Rate Step Step<br>(a) Radius scale search. (b)  AbsMax  of FFN activations. (c)  RMS  of FFN activations.<br>RMS<br>Final Loss AbsMax<br>**----- End of picture text -----**<br>


Figure 5: **Ablation of radius scaling on** _**optimization**_ **and** _**activation**_ **.** (a) Final loss vs. learning rate for varying radius scales _c_ . A moderate scale (e.g. _c_ = 2 _._ 0) achieves the best performance. (b) AbsMax and (c) RMS of FFN activations during training. AbsMax monotonically follows the radius scale, whereas RMS follows a clear power-law scaling with _c_ .

## 4.2 Learning Rate Scaler

We propose a unified view in which each learning-rate scaler enforces a consistent **effective step size** under a chosen **norm metric** and **initialization scheme** .

In the update rule _**W** ←_ _**W** − ηR_ **Φ** , _R_ scales the update size. To avoid instability caused by heterogeneous layer shapes, we select _R_ to maintain a constant _effective step size_ — defined as the

ratio of update-to-weight magnitude under a norm metric _∥· ∥_ :


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0009-01.png)


We evaluate three common learning rate scalers below:


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0009-03.png)


� d out /d in , ( Spectral  µ P Scaler)<br>R  = �max( d out , d in)  ·  0 . 2 , ( Align-Adam-RMS Scaler ) (16)<br>�max(1 , d out /d in) , ( Spectral Kaiming Scaler )<br>2.86 Spectral ¹P (Standard)<br>Spectral Kaiming<br>2.84 Align Adam RMS<br>2.82<br>2.80<br>2.78<br>2.76<br>2.74<br>2.72<br>2.70<br>5000 6000 7000 8000 9000 10000 11000 12000 13000<br>Training Steps<br>Train Loss<br>**----- End of picture text -----**<br>


Figure 6: **Ablation of learning rate scalers.** Each curve represents the optimal validation loss obtained via a learning rate grid search. **Spectral** _**µ**_ **P** (yellow) outperforms **Align-Adam-RMS** (blue), validating the optimality of _**µ**_ P-aligned scaling under the Spectral _**µ**_ P condition.

- **Spectral** _**µ**_ **P Scaler.** Enforces the _RMS-to-RMS operator norm_ invariance from Section 2.1. It ensures that both _**W**_ and ∆ _**W**_ satisfy the _**µ**_ P scaling _∥_ _**W** ∥_ 2 = Θ(� _d_ out _/d_ in), forming the geometric basis of our Spectral Sphere Optimizer.

- **Align-Adam-RMS Scaler.** A heuristic for consistent relative learning rates in the _RMS norm_ under fixed standard-deviation initialization. Empirically, it aligns per-layer update RMSnorm to AdamW, enabling direct transfer of AdamW-tuned hyperparameters (e.g. learning rate, weight decay) to the spectral method [Liu et al., 2025].

- **Spectral Kaiming Scaler.** Targets the _spectral norm_ under Kaiming initialization ( _**W** ∼ N_ (0 _,_ 1 _/d_ in)) [He et al., 2015]. Random matrix theory establishes that such matrices satisfy _∥_ _**W** ∥_ 2 _≈_ 1 + ~~�~~ _d_ out _/d_ in. This scaling prevents vanishing pre-activations in bottleneck layers where _d_ out _≪ d_ in [Pethick et al., 2025].

Experimental results (Figure 6) favor the **Spectral** _**µ**_ **P** scaler, supporting the theoretical scaling condition in Section 2.1. This demonstrates that _optimizing on a spectral manifold requires a scaler explicitly calibrated to the spectral norm._

## 4.3 Module Granularity

To maximize computational efficiency, modern Transformer implementations such as MegatronLM [Shoeybi et al., 2019] fuse several matrices into a single physical tensor (e.g. the QKV projections or the SwiGLU gate/up matrices). However, since these modules have distinct functional roles, imposing a unified constraint on the fused tensor is suboptimal as shown in Figure 7. Instead, we decompose fused tensors and treat each submatrix as an independent module. We apply **per module spectral initialization and optimization** at this finer granularity by default (e.g. splitting attention QKV per head and separating FFN gate/up). Note that granularity is tunable depending on infra speed.

Under our spectral _**µ**_ P initialization scheme (also discussed in Section 4.2), the weight matrix is constructed by first sampling _**W** k ∼N_ (0 _, σ_[2] ) and subsequently projecting it onto the spectral sphere:


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0009-12.png)

![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0010-00.png)


2.875 All Split (Standard)<br>Split QKV Only<br>2.850 Split FFN Only<br>2.825<br>2.800<br>2.775<br>2.750<br>2.725<br>2.700<br>5000 6000 7000 8000 9000 10000 11000 12000 13000<br>Training Steps<br>Train Loss<br>**----- End of picture text -----**<br>


Figure 7: **Ablation of module granularity for** _**initialization**_ **and** _**optimization**_ **.** Splitting QKV per head alone yields the most significant performance gain. Although splitting the FFN gate/up weights produces nearly the same loss curve as no-split, we maintain this split to respect their distinct functional roles; the overlapping curve is omitted from the figure.

## 5 Infrastructure Design

## 5.1 Bottleneck Analysis

The main challenge in **SSO** implementation comes from the **bracket-and-bisect** root solver that runs at every update. To satisfy the tangent-space constraint, we must find a Lagrange multiplier _λ_ such that _h_ ( _λ_ ) = 0. We first expand the search interval by **bracketing** , and then we run **bisection** inside the bracket to obtain a _λ[⋆]_ that meets a target tolerance. This solver introduces non-trivial overhead:

1. **Workload Imbalance:** different bracketing range and tolerance settings can change the number of search and bisection steps, leading to unstable runtime and workload imbalance between devices.

2. **Computational Cost:** Each step in the search also evaluates _h_ ( _λ_ ), which calls msign( _**M**_[�] + _λ_ **Θ** ); these extra matrix computations accumulate and add noticeable cost to every optimizer step.

3. **Synchronization Overhead:** Iterative search creates frequent synchronization between the GPU and the CPU, because the algorithm must finish each evaluation and then check a scalar condition before choosing the next _λ_ and continuing.

## 5.2 Optimization Pipeline

We introduce a holistic optimization pipeline designed to mitigate these overheads while preserving numerical precision. **All performance statistics are collected from Dense 1.7B model pretraining.**

**Atomic Module Sharding.** We employ a fine-grained, parameter-wise sharding strategy [Nvidia, 2025]. As noted by [Liu et al., 2025], while standard ZeRO-1 is efficient for element-wise optimizers (e.g. AdamW), its flat-buffer sharding approach is incompatible with spectral methods that require full gradient matrices to compute updates. To reconcile this, we shard parameters as _atomic modules_ rather than flattened buffers. An atomic module is defined as the minimal independent weight matrix required to remain intact for spectral operations (see Section 4.3).

**Load Balancing Strategy.** To resolve the workload imbalance caused by variable solver depths, we employ a “ping-pong” load balancing strategy adapted from [Nvidia, 2025]. Empirical results indicate this method outperforms both greedy size-descent sorting and default round-robin allocation. We sort atomic modules by size and assign them to DP ranks in an alternating zigzag pattern. This heuristic effectively balancing the solver workload without complex runtime scheduling. Finally, we synchronize the updated params using iterative All-Gather collective from Nvidia [2025].

**Adaptive Kernel Selection.** We observe that the optimal implementation for Matrix Sign computation is highly sensitive to matrix dimensions. As shown in Table 1, applying specialized kernels indiscriminately can degrade performance. We therefore implement an Adaptive Dispatcher:

- **Small Matrices (** _<_ 512 **)** : We use a JIT-compiled PyTorch implementation built on `torch.addmm` . This avoids the launch overhead of specialized kernels.

- **Large Matrices (** _≥_ 512 **)** : We dispatch to a custom Triton kernel implementing the SYmmetric Rank-K (SYRK) Nvidia [2025] update, which exploits the symmetry of Newton–Schulz iterations to halve memory reads.

**Multi-Stream Parallelism.** For layers composed of many small independent matrices (e.g. per head attention split), single-stream execution suffers from kernel launch latency bubbles. We exploit this independence by dispatching spectral updates across multiple CUDA streams.

**Mixed-Precision.** The Power Iteration for spectral norm estimation is performed in BFloat16, while the sensitive **msign remains in FP32 with 8 iterations** .

**Cache Top Singular Vectors.** The singular vectors of model weights evolve slowly during training. Leveraging this temporal locality, we initialize the current Power Iteration using the cached singular vectors _u_ and _v_ from the previous step. This reuse mechanism drastically accelerates convergence, requiring only a few iterations to maintain approximation accuracy.

Table 1: Optimization breakdown on end-to-end latency for 4M tokens/step on NVIDIA B200. _↓_ denotes improvement, while _↑_ denotes regression. Note there is still room for improvement.


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0011-06.png)


**----- Start of picture text -----**<br>
|||||||||
|---|---|---|---|---|---|---|---|
|Time (ms)|∆|vs Baseline|∆|vs Prev.|
|Naive Baseline (No opt.)|10928.5|-|-|
|+ Load balance & All Gather|9365.5|-1563.0 (-14.3%)|↓|-1563.0 (-14.3%)|↓|
|+ Triton SYRK Kernel|10284.2|-644.3|(-5.9%)|↓|+918.7|(+9.8%)|↑|
|+ Adaptive & Multi-stream|9383.4|-1545.1 (-14.2%)|↓|-900.8|(-8.8%)|↓|
|+ BF16 & Torch.compile (|Final|)|7666.3|-3262.2 (-29.9%)|↓|-1717.1 (-18.3%)|↓|

**----- End of picture text -----**<br>


Table 2: End-to-end per-step latency for 4M tokens/step on NVIDIA B200. Muon as baseline.


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0011-08.png)


**----- Start of picture text -----**<br>
||||||
|---|---|---|---|---|
|AdamW|Muon|MuonSphere|Spectral Sphere|
|Time (ms)|6734.15 (-2.10%)|6878.83|6949.85 (+1.03%)|7666.32 (+11.45%)|

**----- End of picture text -----**<br>


## 5.3 Future Improvements

- **GPU-Native Solver.** Profiling indicates that the current CPU-based bisection solver introduces latency due to frequent device-host synchronization. Although the bracketing phase converges rapidly ( _<_ 2 steps), the bisection phase averages 5–7 steps, creating synchronization bubbles. Future work will prioritize implementing a pure GPU-native solver to eliminate these overheads. Additionally, we plan to adopt higher convergence algorithms, such as Brent’s method or _n_ -section search, and optimize initial bracketing intervals to minimize msign calls.

- **Kernel Optimization.** The theoretical advantage of SSO relies on the accuracy of the tangent space projection; when errors are high, the update direction may degrade to the “worst-case” Muon update. Currently, we ensure precision via 8 iterations of msign in FP32. To follow standard Muon practices, we plan to use msign in BFloat16 within 5 steps. Furthermore, we intend to replace current JIT-compiled operations with custom, fully optimized kernels (e.g. for batched msign and Power Iterations) to better exploit the hardware features of next-generation GPUs.

- **Low-precision Training.** While weight matrics are spectral constrained, we found the residual stream remains the primary source of outliers. We aim to explore “fully manifold constrained” architectures, i.e. using mHC [Xie et al., 2025]. Additionally, given SSO’s demonstrated stability, we plan to explore low-precision training (e.g. FP8/NVFP4) to leverage the high throughput of low-bit arithmetic for better training efficiency.

## 6 Scaling Experiments

## 6.1 Experimental Setup

**Hyperparameters.** Following the _**µ**_ P protocol, we perform a learning rate sweep on the 1.7B model with AdamW between [10 _[−]_[3] , 10 _[−]_[2] ] and found 5 _×_ 10 _[−]_[3] to be the optimal value. Training uses 500 warmup steps, a global batch size of _∼_ 4M tokens (1024 sequences _×_ 4096 tokens each), and a cosine learning rate decay reduced to 10% peak. We use BF16 mixed-precision training.

Following Kimi Moonlight [Liu et al., 2025], all optimizers use a weight decay of 0.1. However, distinct from their approach of aligning updates to AdamW RMS (intended to reuse current scaling laws), we find that spectral _**µ**_ P LR scaler outperforms the uniform 0.2 update-rms alignment (Section 4.2). For msign coefficients, we use the Polar Express method [Amsel et al., 2025] with 8 Newton–Schulz iterations[5] . We employ Nesterov momentum and, by default, split attention heads and FFN gate/up projections for separate initialization and optimization. For Spectral Sphere, we set the _λ_ -solver’s maximum iterations to 20, Lagrange solver precision tolerance to 2e-4, and remove weight decay for all hidden 2D weights, as retraction maintains the weight constraint (Section 3.3).

**Training Data** We use the OLMo-Mix-1124 dataset [Team OLMo et al., 2025], tokenized with the OLMo-2 tokenizer. We randomly sample 100 billion tokens for training and reserve 1 billion tokens for validation. Data indices are built offline to guarantee a deterministic training order.

**Benchmarks.** We primarily evaluate on the following downstream tasks: ARC [Clark et al., 2018], BoolQ [Clark et al., 2019], CSQA [Talmor et al., 2019], HellaSwag [Zellers et al., 2019], PIQA [Bisk et al., 2020], WinoGrande [Sakaguchi et al., 2021] and LAMBADA [Paperno et al., 2016].

## 6.2 Dense 1.7B

We adopt the architecture configuration of Qwen3-1.7B [Qwen-Team et al., 2025], replacing its original tokenizer with that of OLMo-2 [Team OLMo et al., 2025]. The core architecture utilizes Grouped Query Attention (GQA), QK-Norm, SwiGLU activations, Rotary Positional Embeddings (RoPE), and pre-normalization RMSNorm. We do not tie the embedding and the head.


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0012-08.png)


**----- Start of picture text -----**<br>
AdamW<br>2.80 Muon<br>Muon Sphere<br>2.75 Spectral Sphere<br>2.70<br>2.65<br>1.14× faster<br>2.60<br>1.24× faster<br>2.55<br>8000 10000 12000 14000 16000 18000 20000 22000<br>Training Steps<br>Val Loss<br>**----- End of picture text -----**<br>


Figure 8: **Validation loss of training dense 1.7B model on 100B tokens.** As a reference point, AdamW attains a final validation loss of 2.588 at 23k steps. The overall setup favors AdamW, since the learning rate is set for it (5e-3), rather than the higher optimal rate (1e-2) for Muon and Spectral Sphere. Even under this setting, spectral-based optimizers exhibit higher efficiency: Muon reaches the same validation loss level in 12% fewer steps, while Spectral Sphere does so in 19% fewer steps.

## 6.3 MoE 8B-A1B

The configuration largely follows DeepSeek-V3 [DeepSeek-AI et al., 2025]. The model has 27 layers: the first is a standard dense FFN, followed by 26 MoE layers. We utilize 64 experts in total, with a top-4 routing expert plus 1 shared expert.

5We tested 5 and 8 iterations as well as different msign coefficients and observed negligible differences in training loss (< 1e-3). We retain 8 iterations for improved numerical accuracy.

Table 3: Performance comparison of different optimizers on Dense 1.7B models.

|**Optimizer**|**LMB.**<br>(PPL)_↓_|**LMB.**<br>**CSQA**<br>**PIQA**<br>**Hella.**<br>**Wino.**<br>**ARC-e**<br>**ARC-c**<br>**BoolQ**<br>(Acc)_↑_<br>(Acc)_↑_<br>(Acc)_↑_<br>(Acc)_↑_<br>(Acc)_↑_<br>(Acc)_↑_<br>(Acc)_↑_<br>(Acc)_↑_|**Avg.**<br>(Acc)_↑_|
|---|---|---|---|
|AdamW<br>Muon<br>MuonSphere<br>Spectral Sphere|5.40<br>5.05<br>**4.87**<br>5.00|63.71<br>19.66<br>74.70<br>47.90<br>62.59<br>68.81<br>37.37<br>63.24<br>65.19<br>19.00<br>75.35<br>48.91<br>61.72<br>70.24<br>37.46<br>64.22<br>**65.55**<br>20.07<br>74.97<br>49.20<br>62.83<br>71.51<br>**38.40**<br>**66.97**<br>65.07<br>**21.05**<br>**75.95**<br>**49.25**<br>**63.77**<br>**71.80**<br>38.31<br>65.57|54.75<br>55.26<br>56.19<br>**56.35**|


**Router and Load Balancing.** The router is implemented in FP32 precision. We adopt the auxiliaryloss-free strategy [Wang et al., 2024], which demonstrated superior expert loading balance compared to global auxiliary loss [Qiu et al., 2025] in our ablations. We enable expert bias with an update rate of 0.001. The sequence-level auxiliary loss is removed, as we found it redundant when expert bias is enabled. we use a sigmoid gate with top- _k_ scores renormalized and scaled by 2. (see Appendix A.4). To evaluate router load balancing, we employ Maximal Violation (MaxVio) [Wang et al., 2024], where 0 indicates perfect balance. As shown in Figure 9, weight spectral normalization effectively promotes balanced routing, leading to superior validation loss.


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0013-03.png)


**----- Start of picture text -----**<br>
2.75 AdamW Muon 1.0 AdamWMuon<br>Muon Sphere Spectral Sphere<br>2.70 Spectral Sphere 0.8<br>2.65<br>0.6<br>2.60<br>2.55 0.4<br>2.50<br>0.2<br>2.45<br>2.40 0.0<br>6000 8000 10000 12000 14000 16000 18000 20000 22000 0 5000 10000 15000 20000<br>Training Steps Training Steps<br>(a) Validation Loss across four optimizers. (b) Max Vio as a MoE load-balance metric.<br>Val Loss Max Vio<br>**----- End of picture text -----**<br>


Figure 9: **MoE 8B-A1B training.** Spectral Sphere achieves the lowest validation loss while maintaining the best expert load balance. In contrast, AdamW exhibits substantially larger MaxVio with frequent spikes, indicating unstable routing and poorer utilization of effective model capacity. Compared to Muon, constraining each expert on the spectral sphere further improves load balance.

## 6.4 DeepNet 200-Layer

To evaluate the stability of different optimizers under extreme depth, we extended the baseline’s 28 layers to 200 layers. This deep and narrow serves as a stress test for stability. The training loss in Figure 10 shows that Spectral Sphere outperforms baselines with lower loss and higher stability.


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0013-07.png)


2.10<br>AdamW<br>2.05 Muon<br>Spectral Sphere<br>2.00<br>1.95<br>1.90<br>1.85<br>1.80<br>1.75<br>1.70<br>2000 3000 4000 5000 6000 7000<br>Training Steps<br>LM Loss<br>**----- End of picture text -----**<br>


Figure 10: **Deepnet 200 layers training loss.** AdamW shows pronounced instability, characterized by frequent loss spikes and a growing gap in performance relative to spectral-based optimizers. Spectral Sphere attains both the lowest loss and the highest stability.

## 7 Discussion

In this work, we propose a novel perspective on optimizer design grounded in spectral _**µ**_ P principles. As detailed in Section 2.1, _**µ**_ P provides a mathematical safeguard that strictly controls hidden layer activations at the desired scale. By identifying the spectral sphere as the natural geometry for stable feature learning, we derive the Spectral Sphere Optimizer (SSO) — the unique solution for steepest descent constrained within both weight and update manifolds (Section 3). This formulation effectively achieves rapid convergence grounded in fundamental training stability. Empirically, SSO consistently outperforms AdamW and Muon, while uniquely preserving stable _**µ**_ P learning rate transfer. Notably, it yields superior training dynamics: it significantly improves MoE router load balancing, suppresses outliers in deep networks, and strictly bounds activations within a tunable scale.

A critical distinction exists between our approach and emerging works on Stiefel manifold optimization [Bernstein, 2025]: while Stiefel manifold requires _all_ singular values to be exactly 1, SSO constrains only the _maximal_ singular value. This relaxation allows the internal spectrum to evolve freely below the bound, avoiding the overly rigid isotropy of the Stiefel manifold.

Beyond the theoretical contribution, we provide a complete and systematic recipe (Section 4) implemented in Megatron-LM. Our guidelines on atomic granularity, “ping-pong” load balancing strategy, learning rate scaler, and spectral radius scale serve as a robust empirical practice for the broader class of spectral optimizers. Finally, while we acknowledge that the current root solver introduces non-trivial latency, we have outlined concrete pathways to mitigate this overhead in Section 5.3. For scenarios prioritizing infra cost, we recommend MuonSphere — a variant that retains equivalent activation control with minimal overhead.

## Acknowledgements

We sincerely thank Jianlin Su for his excellent blog, Scientific Spaces.

## References

Noah Amsel, David Persson, Christopher Musco, and Robert M. Gower. The polar express: Optimal matrix sign methods and their application to the muon algorithm, 2025. URL `https://arxiv. org/abs/2505.16932` .

Jeremy Bernstein. Modular manifolds. _Thinking Machines Lab: Connectionism_ , 2025. doi: 10.64434/tml.20250926. https://thinkingmachines.ai/blog/modular-manifolds/.

- Jeremy Bernstein and Laker Newhouse. Old optimizer, new norm: An anthology, 2024. URL `https://arxiv.org/abs/2409.20325` .

- Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. PIQA: reasoning about physical commonsense in natural language. In _The Thirty-Fourth AAAI Conference on Artificial Intelligence, AAAI 2020_ , pages 7432–7439, 2020. doi: 10.1609/AAAI.V34I05.6239. URL `https://doi.org/10.1609/aaai.v34i05.6239` .

- Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, and Kristina Toutanova. BoolQ: Exploring the surprising difficulty of natural yes/no questions. In _Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)_ , pages 2924–2936, 2019. doi: 10.18653/v1/N19-1300.

- Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the ai2 reasoning challenge, 2018. URL `https://arxiv.org/abs/1803.05457` .

- DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Han Bao, Hanwei Xu, Haocheng Wang, Haowei Zhang, Honghui Ding, Huajian Xin, Huazuo Gao, Hui Li, Hui Qu, J. L. Cai, Jian Liang, Jianzhong Guo, Jiaqi Ni, Jiashi Li, Jiawei Wang, Jin Chen, Jingchang Chen, Jingyang Yuan, Junjie Qiu, Junlong Li, Junxiao Song, Kai Dong, Kai Hu, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Xu, Leyi Xia, Liang Zhao, Litong Wang, Liyue Zhang, Meng Li, Miaojun Wang, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingming Li, Ning Tian, Panpan Huang, Peiyi Wang, Peng Zhang, Qiancheng Wang, Qihao Zhu, Qinyu Chen, Qiushi Du, R. J. Chen, R. L. Jin, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runxin Xu, Ruoyu Zhang, Ruyi Chen, S. S. Li, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaoqing Wu, Shengfeng Ye, Shengfeng Ye, Shirong Ma, Shiyu Wang, Shuang Zhou, Shuiping Yu, Shunfeng Zhou, Shuting Pan, T. Wang, Tao Yun, Tian Pei, Tianyu Sun, W. L. Xiao, Wangding Zeng, Wanjia Zhao, Wei An, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, X. Q. Li, Xiangyue Jin, Xianzu Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaojin Shen, Xiaokang Chen, Xiaokang Zhang, Xiaosha Chen, Xiaotao Nie, Xiaowen Sun, Xiaoxiang Wang, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingkai Yu, Xinnan Song, Xinxia Shan, Xinyi Zhou, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, Y. K. Li, Y. Q. Wang, Y. X. Wei, Y. X. Zhu, Yang Zhang, Yanhong Xu, Yanhong Xu, Yanping Huang, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Li, Yaohui Wang, Yi Yu, Yi Zheng, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Ying Tang, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yu Wu, Yuan Ou, Yuchen Zhu, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yukun Zha, Yunfan Xiong, Yunxian Ma, Yuting Yan, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhen Huang, Zhen Zhang, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhipeng Xu, Zhiyu Wu, Zhongyu Zhang, Zhuoshu Li, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Ziyi Gao, and Zizheng Pan. Deepseek-v3 technical report, 2025. URL `https://arxiv.org/abs/2412.19437` .

- Ming Ding, Zhuoyi Yang, Wenyi Hong, Wendi Zheng, Chang Zhou, Da Yin, Junyang Lin, Xu Zou, Zhou Shao, Hongxia Yang, and Jie Tang. Cogview: Mastering text-to-image generation via transformers, 2021. URL `https://arxiv.org/abs/2105.13290` .

- Vineet Gupta, Tomer Koren, and Yoram Singer. Shampoo: Preconditioned stochastic tensor optimization. In _International Conference on Machine Learning_ , pages 1842–1850. PMLR, 2018.

- Yi Han. Repeated singular values of a random symmetric matrix and decoupled singular value estimates, 2025. URL `https://arxiv.org/abs/2504.15992` .

- Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Delving deep into rectifiers: Surpassing human-level performance on imagenet classification. In _2015 IEEE International Conference on Computer Vision (ICCV)_ , pages 1026–1034, 2015. doi: 10.1109/ICCV.2015.123.

- Alex Henry, Prudhvi Raj Dachapally, Shubham Pawar, and Yuxuan Chen. Query-key normalization for transformers, 2020. URL `https://arxiv.org/abs/2010.04245` .

- Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, and Jeremy Bernstein. Muon: An optimizer for hidden layers in neural networks, 2024. URL `https: //kellerjordan.github.io/posts/muon/` .

- Kimi Team, Yifan Bai, Yiping Bao, Guanduo Chen, Jiahao Chen, Ningxin Chen, Ruijue Chen, Yanru Chen, Yuankun Chen, Yutian Chen, Zhuofu Chen, Jialei Cui, Hao Ding, Mengnan Dong, Angang Du, Chenzhuang Du, Dikang Du, Yulun Du, Yu Fan, Yichen Feng, Kelin Fu, Bofei Gao, Hongcheng Gao, Peizhong Gao, Tong Gao, Xinran Gu, Longyu Guan, Haiqing Guo, Jianhang Guo, Hao Hu, Xiaoru Hao, Tianhong He, Weiran He, Wenyang He, Chao Hong, Yangyang Hu, Zhenxing Hu, Weixiao Huang, Zhiqi Huang, Zihao Huang, Tao Jiang, Zhejun Jiang, Xinyi Jin, Yongsheng Kang, Guokun Lai, Cheng Li, Fang Li, Haoyang Li, Ming Li, Wentao Li, Yanhao Li, Yiwei Li, Zhaowei Li, Zheming Li, Hongzhan Lin, Xiaohan Lin, Zongyu Lin, Chengyin Liu, Chenyu Liu, Hongzhang Liu, Jingyuan Liu, Junqi Liu, Liang Liu, Shaowei Liu, T. Y. Liu, Tianwei Liu, Weizhou Liu, Yangyang Liu, Yibo Liu, Yiping Liu, Yue Liu, Zhengying Liu, Enzhe Lu, Lijun Lu, Shengling Ma, Xinyu Ma, Yingwei Ma, Shaoguang Mao, Jie Mei, Xin Men, Yibo Miao, Siyuan Pan, Yebo Peng, Ruoyu Qin, Bowen Qu, Zeyu Shang, Lidong Shi, Shengyuan Shi, Feifan Song, Jianlin Su, Zhengyuan Su, Xinjie Sun, Flood Sung, Heyi Tang, Jiawen Tao, Qifeng Teng, Chensi Wang, Dinglu Wang, Feng Wang, Haiming Wang, Jianzhou Wang, Jiaxing Wang, Jinhong Wang, Shengjie Wang, Shuyi Wang, Yao Wang, Yejie Wang, Yiqin Wang, Yuxin Wang, Yuzhi Wang, Zhaoji Wang, Zhengtao Wang, Zhexu Wang, Chu Wei, Qianqian Wei, Wenhao Wu, Xingzhe Wu, Yuxin Wu, Chenjun Xiao, Xiaotong Xie, Weimin Xiong, Boyu Xu, Jing Xu, Jinjing Xu, L. H. Xu, Lin Xu, Suting Xu, Weixin Xu, Xinran Xu, Yangchuan Xu, Ziyao Xu, Junjie Yan, Yuzi Yan, Xiaofei Yang, Ying Yang, Zhen Yang, Zhilin Yang, Zonghan Yang, Haotian Yao, Xingcheng Yao, Wenjie Ye, Zhuorui Ye, Bohong Yin, Longhui Yu, Enming Yuan, Hongbang Yuan, Mengjie Yuan, Haobing Zhan, Dehao Zhang, Hao Zhang, Wanlu Zhang, Xiaobin Zhang, Yangkun Zhang, Yizhi Zhang, Yongting Zhang, Yu Zhang, Yutao Zhang, Yutong Zhang, Zheng Zhang, Haotian Zhao, Yikai Zhao, Huabin Zheng, Shaojie Zheng, Jianren Zhou, Xinyu Zhou, Zaida Zhou, Zhen Zhu, Weiyu Zhuang, and Xinxing Zu. Kimi k2: Open agentic intelligence, 2025. URL `https://arxiv.org/abs/2507.20534` .

- Atli Kosson, Jeremy Welborn, Yang Liu, Martin Jaggi, and Xi Chen. Weight decay may matter more than mup for learning rate transfer in practice, 2025. URL `https://arxiv.org/abs/2510. 19093` .

- Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Lai, Yulun Du, Yidao Qin, Weixin Xu, Enzhe Lu, Junjie Yan, Yanru Chen, Huabin Zheng, Yibo Liu, Shaowei Liu, Bohong Yin, Weiran He, Han Zhu, Yuzhi Wang, Jianzhou Wang, Mengnan Dong, Zheng Zhang, Yongsheng Kang, Hao Zhang, Xinran Xu, Yutao Zhang, Yuxin Wu, Xinyu Zhou, and Zhilin Yang. Muon is scalable for llm training, 2025. URL `https://arxiv.org/abs/2502.16982` .

- Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In _International Conference on Learning Representations (ICLR)_ , 2019. URL `https://openreview.net/forum?id= Bkg6RiCqY7` .

- Konstantin Mishchenko and Aaron Defazio. Prodigy: An expeditiously adaptive parameter-free learner. In _Forty-first International Conference on Machine Learning_ , 2024. URL `https:// openreview.net/forum?id=JJpOssn0uP` .

- Nvidia. Emerging optimizers, 2025. URL `https://docs.nvidia.com/nemo/ emerging-optimizers/latest/apidocs/orthogonalized-optimizers.html` .

- Denis Paperno, Germán Kruszewski, Angeliki Lazaridou, Ngoc Quan Pham, Raffaella Bernardi, Sandro Pezzelle, Marco Baroni, Gemma Boleda, and Raquel Fernández. The LAMBADA dataset: Word prediction requiring a broad discourse context. In _Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 1525–1534, 2016. doi: 10.18653/v1/P16-1144. URL `https://aclanthology.org/P16-1144/` .

- Thomas Pethick, Wanyun Xie, Kimon Antonakopoulos, Zhenyu Zhu, Antonio Silveti-Falls, and Volkan Cevher. Training deep learning models with norm-constrained lmos, 2025. URL `https: //arxiv.org/abs/2502.07529` .

- Zihan Qiu, Zeyu Huang, Bo Zheng, Kaiyue Wen, Zekun Wang, Rui Men, Ivan Titov, Dayiheng Liu, Jingren Zhou, and Junyang Lin. Demons in the detail: On implementing load balancing loss for training specialized mixture-of-expert models, 2025. URL `https://arxiv.org/abs/2501. 11873` .

- An Yang Qwen-Team, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report, 2025. URL `https://arxiv.org/abs/2505.09388` .

- Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An adversarial winograd schema challenge at scale. _Communications of the ACM_ , 64(9):99–106, 2021.

- Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-lm: Training multi-billion parameter language models using model parallelism. _arXiv preprint arXiv:1909.08053_ , 2019. URL `https://arxiv.org/abs/1909.08053` .

- Jianlin Su. A preliminary exploration of mup: Cross-model scale migration rules of hyperparameters, Mar 2025a. URL `https://kexue.fm/archives/10770` .

- Jianlin Su. Higher-order mup: simpler but wiser spectral conditioning scaling, Mar 2025b. URL `https://kexue.fm/archives/10795` .

- Jianlin Su. Moe travelogue: 5. reflections on uniform distribution, May 2025c. URL `https: //kexue.fm/archives/10945` .

- Jianlin Su. Steepest decent on manifolds: 4. muon + spectral sphere, Aug 2025d. URL `https: //kexue.fm/archives/11241` .

- Sho Takase, Shun Kiyono, Sosuke Kobayashi, and Jun Suzuki. Spike no more: Stabilizing the pre-training of large language models, 2025. URL `https://arxiv.org/abs/2312.16903` .

- Alon Talmor, Jonathan Herzig, Nicholas Lourie, and Jonathan Berant. Commonsenseqa: A question answering challenge targeting commonsense knowledge. In _Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)_ , pages 4149–4158, 2019.

- Terence Tao and Van Vu. Random matrices have simple spectrum, 2014. URL `https://arxiv. org/abs/1412.1438` .

- Team OLMo, Pete Walsh, Luca Soldaini, Dirk Groeneveld, Kyle Lo, Shane Arora, Akshita Bhagia, Yuling Gu, Shengyi Huang, Matt Jordan, Nathan Lambert, Dustin Schwenk, Oyvind Tafjord, Taira Anderson, David Atkinson, Faeze Brahman, Christopher Clark, Pradeep Dasigi, Nouha Dziri, Allyson Ettinger, Michal Guerquin, David Heineman, Hamish Ivison, Pang Wei Koh, Jiacheng Liu, Saumya Malik, William Merrill, Lester James V. Miranda, Jacob Morrison, Tyler Murray, Crystal Nam, Jake Poznanski, Valentina Pyatkin, Aman Rangapur, Michael Schmitz, Sam Skjonsberg, David Wadden, Christopher Wilhelm, Michael Wilson, Luke Zettlemoyer, Ali

Farhadi, Noah A. Smith, and Hannaneh Hajishirzi. 2 olmo 2 furious, 2025. URL `https: //arxiv.org/abs/2501.00656` .

- Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, and Damai Dai. Auxiliary-loss-free load balancing strategy for mixture-of-experts, 2024. URL `https://arxiv.org/abs/2408.15664` .

- G Alistair Watson. Characterization of the subdifferential of some matrix norms. _Linear Algebra Appl_ , 170(1):33–45, 1992.

- Zhenda Xie, Yixuan Wei, Huanqi Cao, Chenggang Zhao, Chengqi Deng, Jiashi Li, Damai Dai, Huazuo Gao, Jiang Chang, Liang Zhao, Shangyan Zhou, Zhean Xu, Zhengyan Zhang, Wangding Zeng, Shengding Hu, Yuqing Wang, Jingyang Yuan, Lean Wang, and Wenfeng Liang. mhc: Manifold-constrained hyper-connections, 2025. URL `https://arxiv.org/abs/2512.24880` .

- Greg Yang, Edward J. Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu, David Farhi, Nick Ryder, Jakub Pachocki, Weizhu Chen, and Jianfeng Gao. Tensor programs v: Tuning large neural networks via zero-shot hyperparameter transfer, 2022. URL `https://arxiv.org/abs/2203.03466` .

- Greg Yang, James B. Simon, and Jeremy Bernstein. A spectral condition for feature learning, 2023. URL `https://arxiv.org/abs/2310.17813` .

- Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. HellaSwag: Can a machine really finish your sentence? In _Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics_ , pages 4791–4800, 2019. doi: 10.18653/v1/P19-1472. URL `https://aclanthology.org/P19-1472/` .

## A Appendix

## A.1 Duality with Spectral Norm

We may first prove Theorem A.1, and we can then directly derive Equation (11).

**Theorem A.1.** _Nuclear norm ∥·∥∗ is the dual norm of spectral norm ∥·∥_ 2 _, which means_


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0019-04.png)


_·_ msign( ) _is the dual map based on ∥·∥_ 2 _, which means_


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0019-06.png)


_Proof._ Since _**G** ∈_ R _[n][×][m]_ has Singular Vector Decomposition _**G**_ = _**U**_ **Σ** _**V**[⊤]_ =[�] _[r] i_ =1 _[σ][i]_ _**[u]**[i]_ _**[v]** i[⊤]_[where] _**u** i ∈_ R _[n]_ and _**v** i ∈_ R _[m]_ are left and right singular vectors, we have


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0019-08.png)


With _∥_ _**T** ∥_ 2 = 1 and _∥_ _**u** i∥_ 2 = _∥_ _**v** i∥_ 2 = 1, we have _**u**[⊤] i_ _**[T v]**[i][≤∥]_ _**[T]**[ ∥]_[2] _[∥]_ _**[u]**[i][∥]_[2] _[∥]_ _**[v]**[i][∥]_[2][= 1][, hence]


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0019-10.png)


Equality is attained when _**u**[⊤] i_ _**[T v]**[i]_[= 1][ for all] _[ i]_[ = 1] _[, . . . , r]_[, that is when]


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0019-12.png)


Note that for this _**T**_ we indeed have _∥_ _**T** ∥_ 2 = 1 (its nonzero singular values are all equal to 1), so _**T**_ is feasible and achieves the upper bound. Therefore, we have


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0019-14.png)


and according to Equation (18), the maximum value equals _∥_ _**G** ∥∗_ .

## A.2 Proofs: Localization of the Root of** _**h**_ **(** _**λ**_ **)

In this section, we first prove the localization of the root _λ[⋆]_ to _h_ ( _λ_ ) = 0, which is required in Section 3.2. We then present experiments showing that the computational overhead of the proposed _λ_ -solver is negligible compared to the whole training process.

We first prove Theorem A.2, from which Theorem A.3 follows.

**Theorem A.2.** _The function_


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0019-20.png)


_is monotonic non-decreasing in λ._

_Proof._ Recall that the matrix sign function can be equivalently defined as the solution of the spectralnorm constrained maximization as in Theorem A.1:


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0019-23.png)


Consider two values _λ_ 2 _> λ_ 1. By the definition of **Φ** _[⋆]_ ( _λ_ ) as the maximizer of _⟨_ _**G**_ + _λ_ **Θ** _, ·⟩_ , we obtain


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0019-25.png)


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0019-26.png)

Summing Equation (22) and Equation (23), we can derive


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0020-01.png)


with _λ_ 2 _− λ_ 1 _>_ 0. Hence, _h_ ( _λ_ ) = _⟨_ **Θ** _,_ msign( _**G**_ + _λ_ **Θ** ) _⟩_ is monotonic non-decreasing in _λ_ .

**Theorem A.3.** _There exists some λ[⋆] ∈_ R _such that h_ ( _λ[⋆]_ ) = 0 _, and any such root satisfies |λ[⋆] | ≤_ 2 _∥_ _**G** ∥∗._

_Proof._ We first prove the existence of a root _λ[⋆]_ . Since **Θ** = _**u**_ 1 _**v**_ 1 _[⊤]_[is][a][rank-one][matrix][with] unit-norm singular vectors, its nuclear norm satisfies _∥_ **Θ** _∥∗_ = 1. Moreover, by construction, we have

_∥_ **Φ** _[⋆]_ ( _λ_ ) _∥_ 2 = _∥_ msign( _**G**_ + _λ_ **Θ** ) _∥_ 2 = 1 _._ (26)


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0020-06.png)


_|⟨_ **Θ** _,_ msign( _**G**_ + _λ_ **Θ** ) _⟩| ≤∥_ **Θ** _∥∗ ∥_ msign( _**G**_ + _λ_ **Θ** ) _∥_ 2 = 1 _,_ (28) which implies _|h_ ( _λ_ ) _| ≤_ 1 for all _λ ∈_ R. Moreover, since _h_ ( _λ_ ) is monotonic non-decreasing by Theorem A.2, the limits lim _λ→−∞ h_ ( _λ_ ) and lim _λ→_ + _∞ h_ ( _λ_ ) exist. Using the property msign( _λ_ _**T**_ ) = msign( _**T**_ ), we have


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0020-08.png)


where the last equality is satisfied by definition of msign( _·_ ) and **Θ** . Consequently,


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0020-10.png)


Similarly, we can also obtain lim _λ→−∞ h_ ( _λ_ ) = _−_ 1. Since msign( _**G**_ + _λ_ **Θ** ) is a subgradient of a convex function _∥_ _**G**_ + _λ_ **Θ** _∥∗_ with respect to _λ_ according to Watson [1992], monotonic non-decreasing _h_ ( _λ_ ) satisfies the intermediate value property. Consequently, there exists at least one _λ[⋆] ∈_ R such that _h_ ( _λ[⋆]_ ) = 0.

We next localize the root. For any _λ >_ 2 _∥_ _**G** ∥∗ >_ 0 and any matrix _**T**_ with _∥_ _**T** ∥_ 2 = 1, we have

_λ⟨_ **Θ** _,_ _**T** ⟩_ = _⟨_ _**G**_ + _λ_ **Θ** _,_ _**T** ⟩−⟨_ _**G** ,_ _**T** ⟩._ (31) By Equation (27), _⟨_ _**G** ,_ _**T** ⟩≤∥_ _**G** ∥∗_ . Let _**T**_ = msign( _**G**_ + _λ_ **Θ** ), using Theorem A.1, we can derive _λh_ ( _λ_ ) = _∥_ _**G**_ + _λ_ **Θ** _∥∗ −⟨_ _**G** ,_ _**T** ⟩≥_ �� _∥_ _**G** ∥∗ − λ∥_ **Θ** _∥∗_ �� _−∥_ _**G** ∥∗ ≥ λ −_ 2 _∥_ _**G** ∥∗ >_ 0 _,_ (32) and this implies _h_ ( _λ_ ) _>_ 0. Similarly, if _λ < −_ 2 _∥_ _**G** ∥∗_ , _h_ ( _λ_ ) _<_ 0. Since _h_ ( _λ_ ) is monotonic nondecreasing, any root _λ[⋆]_ satisfying _h_ ( _λ[⋆]_ ) = 0 must therefore lie in the interval [ _−_ 2 _∥_ _**G** ∥∗,_ 2 _∥_ _**G** ∥∗_ ].

Theorem A.3 actually provides a theoretical guarantee that the correctness of using the bisection algorithm to solve the root _λ[⋆]_ . To further validate this theoretical result, we randomly generate several zero-centered matrices with varying dimensions, construct _**G**_ and **Θ** as described in this section, and plot the curve of _h_ ( _λ_ ) together with its root. As shown in Figure 3, _f_ ( _λ_ ) is indeed monotonic in _λ_ , and its root lies close to _λ_ = 0, which is consistent with our theoretical analysis.

## A.3 Dynamic Spectral Weight Decay

In this section, we introduce spectral retraction mechanisms to counteract the accumulation of higherorder errors that may gradually drift the weights off the spectral sphere. As noted in Section 3.3, the remainder term _O_ ( _η_[2] _R_[2] _∥_ **Φ** _∥_ 2[2][)][ in the Taylor expansion can accumulate over iterations.][To enforce] the exact constraint _∥_ _**W** ∥_ 2 = _R_ throughout training, we apply Equation (13) that projects the weights back onto the spectral manifold.

In practice, we consider two retraction variants that differ in how strictly the spectral constraint is enforced. The hard variant applies an explicit projection to maintain _∥_ _**W** ∥_ 2 = _R_ at every step, while the dynamic variant replaces the exact projection with a soft, learning-rate-scaled radial correction that steers _∥_ _**W** ∥_ 2 toward the target radius. These two variants correspond to enforcing the spectral constraint exactly or approximately, and lead to different interactions with conventional weight decay.

![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0021-00.png)


Train Loss Attention Hidden State RMS Attention Hidden State Absmax<br>3.6 0.7 80<br>3.4 0.6<br>0.5 60<br>3.2<br>0.4<br>3.0 0.3 40<br>2.8 0.2 20<br>0.1<br>2.6<br>0.0 0<br>0 5000 10000 15000 20000 25000 0 5000 10000 15000 20000 25000 0 5000 10000 15000 20000 25000<br>Muon without wd Muon<br>Loss RMS<br>Absmax<br>**----- End of picture text -----**<br>


Figure 11: **Abaltion of weight decay in Muon.** In contrast with Spectral Sphere (Figure 1), without weight constraint, Muon training dynamics become instable, which in-turn would hurt performance.

**Hard retraction (exact projection).** The hard variant applies the retraction map explicitly using an estimated top singular value _σ ≈∥_ _**W** ∥_ 2 which is computed via Power Iteration.


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0021-03.png)


This enforces the exact constraint _∥_ _**W** ∥_ 2 = _R_ at every step, with deviations arising solely from the approximation error in _σ_ . Under this setting, Spectral Sphere is typically used together with standard decoupled weight decay as in AdamW: weight decay shrinks the full parameter vector, while the spectral retraction constrains the dominant singular value.

**Dynamic retraction (soft spectral decay).** The dynamic variant replaces the exact projection with a small, sign-controlled radial adjustment with hyperparameter _λ_ .


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0021-06.png)


Instead of strictly enforcing the constraint _∥_ _**W** ∥_ 2 = _R_ , this update gently adjusts the spectral norm toward the target radius _R_ based on _σ_ . Since the correction is proportional to _η_ , the adjustment strength diminishes automatically as learning rate schedules. Under this formulation, dynamic retraction functions as a spectrally aligned, layer-wise analogue to decoupled weight decay. Consequently, we tie _λ_ to the AdamW weight decay coefficient and employ the dynamic variant as a drop-in replacement for conventional weight decay.

From a geometric perspective, the two variants above can both be viewed as approximate projections onto the spectral sphere. As discussed in Section 3.3, applying retraction at the beginning of iteration _t_ + 1 instead of after the update at iteration _t_ only introduces _O_ ( _η_[2] ) discrepancies. Consequently, the update remains first-order equivalent to steepest descent on the spectral manifold.

## A.4 MoE Routing Scaling Factor

Following [Su, 2025c], in our MoE architecture, the output _**y**_ is the sum of the shared experts and the routed experts. A critical issue arises from the magnitude mismatch between the two parts:


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0021-11.png)


The shared experts are directly added to the residual stream, effectively having a coefficient of 1. In contrast, the routed experts are multiplied by sigmoid probabilities _gj_ , which are typically small. Consequently, the variance (signal energy) of the routed experts is significantly lower than that of the shared experts, causing the optimizer to neglect the routed part.

To balance the contributions, we compute a scaling factor _M_ to the routed experts:


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0021-14.png)

We aim to choose _M_ such that the expected variance of the routed term matches that of the shared term, under assumption that experts have unit variance:


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0022-01.png)


Using numerical simulation (Listing 1) with _N_ shared = 1 and Top-4 sigmoid routing, we find _M ≈_ 2 _._ 0. We find this scaling factor is crucial for MoE training stability.

Listing 1: Python implementation for estimating the MoE scaling factor _M_ .


![](papers_md/assets/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations/Controlled_LLM_Training_on_Spectral_Sphere-with-annotations.pdf-0022-04.png)


1 import numpy as np<br>2<br>3 def estimate_scaling_factor (n_total =64, k_routed =4, n_shared =1):<br>4 factors = []<br>5 for _ in range (10000):<br>6 # 1. Simulate logits<br>7 logits = np.random.randn(n_total - n_shared)<br>8<br>9 # 2. Get Sigmoid Scores<br>10 scores = 1 / (1 + np.exp(-logits))<br>11<br>12 # 3. Select Top -K routed scores<br>13 scores = np.sort(scores)[:: -1][: k_routed]<br>14<br>15 # 3. Normalize scores<br>16 scores /= scores. sum ()<br>17<br>18 # 4. Calculate Magnitude<br>19 magnitude = np. sum (scores **2) **0.5<br>20<br>21 factors.append(n_shared **0.5 / magnitude)<br>22<br>23 return np.mean(factors)<br>A.5 µ P Width Scaling<br>In Figure 2, we conduct experiment to validate Figure 2, we conduct experiment to validate, we conduct experiment to validate  µ P width scaling across different model sizes from<br>70M to 1.8B. Additional AdamW results are included in Figure 12.. We scale the hidden size,<br>intermediate size, and number of attention heads (while fixing head dimensions). The models are<br>trained on 30B tokens sampled from the Olmo2-mix124 dataset [TeamTeam OLMo et al.,, 2025].]. All<br>optimizers use the Spectral  µ P LR Scaler.<br>• The LR is swept across {1e-3, 3e-3, 5e-3, 7e-3, 9e-3, 1e-2, 1.5e-2, 2e-2, 3e-2}.<br>• Hidden size is swept across {256, 512, 1024, 2048}.<br>AdamW Muon Spectral Sphere<br>3.6 3.6 3.6<br>3.4827 3.4649 3.4578<br>3.4 3.4 3.4<br>3.2 3.1679 3.2 3.1240 3.2 3.1119<br>3.0 3.0 3.0<br>2.8968<br>2.8506 2.8383<br>2.8 2.8 2.8<br>2.7043<br>2.6608 2.6481<br>2.6 2.6 2.6<br>LR LR<br>width=256 width=512 width=1024 width=2048 Min Loss<br>1e-3 3e-3 5e-3 7e-3 9e-31e-2 1.5e-2 2e-2 3e-2 1e-3 3e-3 5e-3 7e-3 9e-31e-2 1.5e-2 2e-2 3e-2 1e-3 3e-3 5e-3 7e-3 9e-31e-2 1.5e-2 2e-2 3e-2<br>Val Loss<br>**----- End of picture text -----**<br>


In Figure 2, we conduct experiment to validate Figure 2, we conduct experiment to validate, we conduct experiment to validate _**µ**_ P width scaling across different model sizes from 70M to 1.8B. Additional AdamW results are included in Figure 12.. We scale the hidden size, intermediate size, and number of attention heads (while fixing head dimensions). The models are trained on 30B tokens sampled from the Olmo2-mix124 dataset [TeamTeam OLMo et al.,, 2025].]. All optimizers use the Spectral _**µ**_ P LR Scaler.

Figure 12: _**µ**_ **P LR grid search with AdamW, Muon and Spectral Sphere.** AdamW shows even worse validation loss, with drifting optimal LR.