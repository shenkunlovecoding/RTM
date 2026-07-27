# LOOPED TRANSFORMERS ARE BETTER AT LEARNING LEARNING ALGORITHMS

**Liu Yang, Kangwook Lee, Robert D. Nowak & Dimitris Papailiopoulos**

University of Wisconsin, Madison, USA

_{_ liu.yang, kangwook.lee, rdnowak _}_ @wisc.edu, dimitris@papail.io

ABSTRACT

Transformers have demonstrated effectiveness in _in-context solving_ data-fitting problems from various (latent) models, as reported by Garg et al. (2022). However, the absence of an inherent iterative structure in the transformer architecture presents a challenge in emulating the iterative algorithms, which are commonly employed in traditional machine learning methods. To address this, we propose the utilization of _looped_ transformer architecture and its associated training methodology, with the aim of incorporating iterative characteristics into the transformer architectures. Experimental results suggest that the looped transformer achieves performance comparable to the standard transformer in solving various data-fitting problems, while utilizing less than 10% of the parameter count.[1]

1 INTRODUCTION

Transformers (Vaswani et al., 2017; Brown et al., 2020; Devlin et al., 2019) have emerged as the preferred model in the field of natural language processing (NLP) and other domains requiring sequence-to-sequence modeling. Besides their state-of-art performance in natural language processing tasks, large language models (LLM) such as GPT-3 (Brown et al., 2020) and PaLM (Chowdhery et al., 2022) also exhibit the ability to learn in-context: they can adapt to various downstream tasks based on a brief prompt, thus bypassing the need for additional model fine-tuning. This intriguing ability of in-context learning has sparked interest in the research community, leading numerous studies (Min et al., 2022; Olsson et al., 2022; Li et al., 2023). However, the underlying mechanisms enabling these transformers to perform in-context learning remain unclear.

In an effort to understand the in-context learning behavior of LLMs, Garg et al. (2022) investigated the performance of transformers, when trained from scratch, in solving specific function class learning problems in-context. Notably, transformers exhibited strong performance across all tasks, matching or even surpassing traditional solvers. Building on this, Akyurek et al. (2022) explored the transformer-¨ based model’s capability to address the linear regression learning problem, interpreting it as an implicit form of established learning algorithms. Their study included both theoretical and empirical perspectives to understand how transformers learn these functions. Subsequently, von Oswald et al. (2022) demonstrated empirically that, when trained to predict the linear function output, a linear self-attention-only transformer inherently learns to perform a single step of gradient descent to solve the linear regression task in-context. While the approach and foundational theory presented by von Oswald et al. (2022) are promising, there exists a significant gap between the simplified architecture they examined and the standard decoder transformer used in practice. The challenge of training a standard decoder transformer from scratch, with only minor architectural modifications, to effectively replicate the learning algorithm remains an open question.

In traditional machine learning, _iterative_ algorithms are commonly used to solve linear regression. However, the methodologies employed by standard transformers are not naturally structured for iterative computation. A _looped_ transformer architecture, extensively studied in the literature such as Giannou et al. (2023), provides a promising avenue to bridge this gap. In addition to its inherent advantage of addressing problem-solving in an iterative manner, the looped transformer also breaks down tasks into simpler subtasks, potentially leading to significant savings in model parameters.

To illustrate how task breakdown leads to saving parameters, let’s look closely at using the transformer model to solve linear regression task, specifically _**w**_ in min _**w** ∥_ _**Xw** −_ _**y** ∥_ 2[2][(Fig. 1).][To train a] transformer on this task, we input a prompt sequence formatted as ( _**x**_ 1 _,_ _**w**[T]_ _**x**_ 1 _, . . . ,_ _**x** k,_ _**w**[T]_ _**x** k,_ _**x**_ test). Here _**w**_ represents the parameters of the linear regression model, _{_ _**x**_ 1 _, · · · ,_ _**x** k}_ are _k_ in-context samples, and _**x**_ test is the test sample. The transformer can potentially try to predict _y_ test by approximating the ordinary least squares solution in a single forward pass. The computation of the matrix inverse, as required in the ordinary least squares solution ( _**X**[T]_ _**X**_ ) _[−]_[1] _**X**[T]_ _**y**_ , is more difficult for transformers to

> 1 Our code is available at https://github.com/Leiay/looped_transformer.

learn compared to matrix multiplication (Charton, 2021; von Oswald et al., 2022). This is attributed to the increased number of layers and heads required in the inverse operation (Giannou et al., 2023). Nevertheless, gradient descent offers an alternative solution to linear regression, which requires only the matrix multiplication: _**X**[T]_ ( _**Xw** −_ _**y**_ ), but is applied repeatedly.


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0002-02.png)


Problem Setup   :   output y  = (  y 1 y 2 ⋯ yk ytest  )<br>Solve the linear least square problem using decoder-only Transformer (TF).   Learned TF Solver<br>Let  w  ∈ R [d] , { x i } [k] i =1, each  x i  ∈ R [d] ,  yi  =  w [T] xi .<br>prompt P  = (  x 1 y 1 x 2 y 2 ⋯ x k yk x test  )<br>Transformer This work: Looped Transformer<br>Learned TF Solver ⋯<br>closed-form solution, e.g.  iterative algorithm, e.g. gradient descent:<br>Traditional Solver<br>w  = ( X [T] X ) [−1] X [T] y . wt + 1  ← wt  − η  ⋅( X [⊤] Xwt  − X [⊤] y )<br>**----- End of picture text -----**<br>


Figure 1: _How can a transformer be trained to learn an iterative learning algorithm?_ Here we consider the task of training a transformer to solve linear regression in context. The provided prompt (loss between the predicted _**x**_ 1 _, y_ 1 _,_ _**x**_ 2 _, y_ 2 _, · · · ,_ _**x** k, yk,y_ ˆ _**x**_ test _test_ based on this prompt, and the target value) is fed into a decoder transformer. The objective is to reduce the squared _f_ ( _**x**_ test). Garg et al. (2022) demonstrated that a decoder transformer can learn to solve linear regression, which potentially involves learning the approximation of the least squares solution. In this study, we aim to train a transformer to learn iterative learning algorithms. Our goal is to achieve performance on par with standard transformers but with fewer parameters. To this end, we introduce the _looped_ transformer architecture and its accompanying training methodology.

Motivated by this observation, we ask the following question:

Can looped transformers emulate iterative learning algorithms more efficiently than standard, non-recursive transformers?

Within the specific function classes we tested, the answer is positive. Our preliminary findings on using _looped_ transformer to solve the linear regression task are illustrated in Fig. 2. The remainder of the paper is organized as follows. In Sec. 4, we develop a training method for the _looped_ transformer to emulate the desired performance of the iterative algorithm. Subsequently, in Sec. 5, we compare the empirical performance of the standard and the _looped_ transformer and analyze the trade-off between them. Our contributions and findings are outlined below:

**Training methodology for Looped Transformer.** We propose a training methodology for looped transformers, aiming to effectively emulate iterative algorithms. The assumption for a _looped_ transformer simulating a convergent algorithm is as loop iterations increase, the performance of the looped transformer should improve or converge. In alignment with this assumption, we delve into the structural design of the _looped_ transformer, as well as investigate the number of loop iterations required during training. These investigations lead to the formulation of our training method.

**Performance of Looped Transformers for in-context Learning.** Based on our proposed training algorithm, empirical evidence demonstrates that _looped_ transformer can be trained from scratch to in-context learn data generated from linear functions, sparse linear functions, decision trees, and 2-layer neural networks. Among the varied function classes examined, the _looped_ transformer consistently outperforms the standard transformer, particularly when data is generated from sparse linear functions or decision trees. Our findings hint at the possibility that the looped transformer is more effective at in-context emulating learning algorithms, specifically for the learning tasks explored in this paper.


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0002-09.png)


10 [0] 1.0<br>0.8<br>10 1 0.6 Least squares<br>10 2 0.4 Looped transformerTransformer<br>0.2<br>10 3 0.0<br>0 20 40 60 80 100 0 10 20 30 40<br>loop iterations in-context examples<br>squared error squared error<br>**----- End of picture text -----**<br>


Figure 2: _The looped transformer can emulate iterative learning algorithms, offering performance comparable to standard transformers with reduced parameters_ . We train a _looped_ transformer to solve linear regression in-context. _(Left)_ : While trained for 30 loop iterations, the _looped_ transformer during inference achieves a stable fixed-point solution beyond the trained loop iterations. _(Right)_ : The trained _looped_ transformer matches the performance of a standard 12-layer transformer and closely aligns with the least squares solver, while using only 1/12 of the transformer’s parameters.

2 RELATED WORKS

**Weight Sharing Models.** Weight sharing is inherent to recurrent models such as RNN (Bengio et al., 2003) and LSTM (Hochreiter & Schmidhuber, 1997). These sequence models reuse the weights in the direction of sequence processing, enabling possibly infinite lengths of sequence inputs. The transformer model (Vaswani et al., 2017; Devlin et al., 2019) typically has a fixed context length. To accommodate a longer context without increasing parameters, several works (Dai et al., 2019; Wang et al., 2019; Hutchins et al., 2022) employed transformers in a recurrent framework to enable an adaptive forward pass (Dai et al., 2019) or extend the context length (Hutchins et al., 2022). Moreover, several works (Lan et al., 2019; Jaegle et al., 2021; Dehghani et al., 2018) also proposed weight sharing along the forward pass of the model. This weight sharing is either across a limited number of layers, or with a halting criterion to exit the recurrence if needed. At one extreme is the implicit model (Bai et al., 2019), where the function is repeatedly applied an infinite number of times. The applications of these implicit models are addressed in the next paragraph.

**Deep Implicit Model.** Deep Implicit Models (Bai et al., 2018; 2019; 2020; Winston & Kolter, 2020; Bai et al., 2022) employ black-box solvers to find fixed-point solutions for implicit deep models. Later, Bai et al. (2021) proposed the Jacobian regularization to stabilize the training process. Nevertheless, this approach requires extensive hyperparameter tuning and still suffers from instability challenges. Implicit models have been demonstrated to solve math problems with extrapolation ability (Decugis et al., 2022). This is a special case of using the recurrent model to solve math tasks, as we will examine more closely in the next paragraph.

**Using Transformer to Solve Math or Reasoning Tasks.** Several works (Ongie et al., 2020; Doncevic et al., 2022; Zhang et al., 2022; Zhou et al., 2022b; Wei et al., 2022; Zhou et al., 2022a; Bansal et al., 2022; Charton, 2022; Goel et al., 2022; Zhang et al., 2023b; Dziri et al., 2023; Lee et al., 2023; Liu et al., 2022) have explored the ability of deep neural networks, including recurrent models, in solving mathematical or reasoning tasks that involve iterative processes. These tasks involve finite states or choices. Moreover, Zhang et al. (2023b) studied how transformers can emulate the structural recursion problem, while Ongie et al. (2020) investigated the use of recursive models in solving inverse problems in imaging. The regression problem, on the other hand, involves a continuous output space. Garg et al. (2022) investigated the transformer’s ability to learn the continuous function classes. Akyurek et al. (2022) studied the phase transition of the solution obtained by transformers¨ of varying depths when trained on linear regression and noisy linear regression problems. Raventos et al. (2023) studied the relationship between the number of tasks encountered during training and the performance of the transformer learning ridge regression problems in-context. Our work, however, utilizes the same architecture as in Garg et al. (2022)–a decoder model with non-linear attention–and aims to provide empirical evidence and insights into the learning dynamics of this model.

**Understanding How Transformer Learns In-Context to Solve Data-Fitting Problem.** In addition to approaching this problem from an empirical perspective, several studies have examined it from a theoretical standpoint, focusing on the construction of transformers and the linear attention network (excluding softmax counterparts). They connected the learnability of the transformer for the linear regression task with the implicit gradient descent updates on query prompt predictions (von Oswald et al., 2022; Ahn et al., 2023; Zhang et al., 2023a; Mahankali et al., 2023; Ding et al., 2023). von Oswald et al. (2022) empirically demonstrated that when minimizing the _ℓ_ 2 distance between predictions and true labels, one step of gradient descent is the optimal solution for a one-layer linear self-attention (LSA) transformer to learn when solving the linear regression problem, while Ahn et al. (2023); Zhang et al. (2023a; 2024) and Mahankali et al. (2023) provided theoretical explanations for it. Beyond 1-layer LSA, Fu et al. (2023); Giannou et al. (2024) have demonstrated that multi-layer transformers can perform higher-order optimization. Moreover, another line of work (Muller et al., 2021; Xie et al., 2021; Akyurek et al., 2022; Bai et al., 2023) provided a theoretical understanding¨ of the transformer’s in-context learnability through the lens of the Bayesian estimator. Li et al. (2023) studied the in-context learning from the viewpoint of generalization error. Lin & Lee (2024) investigated the dual operating modes of in-context learning.

3 PROBLEM SETTING

Let _F_ denote a class of functions defined on R _[d]_ . Let _DF_ denote a probability distribution over _F_ and let _DX_ denote a probability distribution on R _[d]_ . A random learning _prompt P_ is generated as follows. A function _f_ is sampled from _DF_ and inputs _{_ _**x**_ 1 _, · · · ,_ _**x** k}_ as well as the test sample _**x** test_ are sampled from _DX_ . The output of _**x** i_ is computed by _f_ ( _**x** i_ ). The prompt is then _P_ = ( _**x**_ 1 _, f_ ( _**x**_ 1) _, · · · ,_ _**x** k, f_ ( _**x** k_ ) _,_ _**x** test_ ) and the goal of a learning system is to predict _f_ ( _**x** test_ ). Let _M_

be a learning system and let _M_ ( _P_ ) denote its prediction (note it is not given _f_ explicitly). The performance of _M_ is measured by the squared error _ℓ_ ( _M_ ( _P_ ) _, f_ ( _**x** test_ )) = ( _M_ ( _P_ ) _− f_ ( _**x** test_ ))[2] . In this work, we focus on transformer-based learning systems and compare them with other known learning systems depending on the tasks. Specifically, we examine the GPT-2 decoder model (Radford et al., 2019) with _L_ layers. By default, _L_ = 12 for the unlooped transformer, following Garg et al. (2022)’s setting, and _L_ = 1 for the looped transformer.

4 TRAINING ALGORITHM FOR LOOPED TRANSFORMER In this section, we delve into the design choice for the algorithm-emulated looped transformer. For an algorithm-emulated looped transformer, we anticipate the following characteristics: 1) As loop iterations progress, the looped transformer should maintain or improve the performance; 2) the loop iterations have the potential to continue indefinitely without deterioration in performance.

**Training Strategy.** Building on the problem setting in Sec. 3, let the prompt to the transformer be _P_ = ( _**x**_ 1 _, f_ ( _**x**_ 1) _, · · · ,_ _**x** k, f_ ( _**x** k_ ) _,_ _**x** test_ ), with _P[i]_ denotes the prompt prefix with _i_ in-context samples _P[i]_ = ( _**x**_ 1 _, f_ ( _**x**_ 1) _, · · · ,_ _**x** i, f_ ( _**x** i_ ) _,_ _**x** i_ +1). The output of the _looped_ transformer after _t_ looping iterations is


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0004-04.png)


where the transformer _M_ is parameterized by _θ_ , and _Y_ 0 _[i]_[is a zero tensor with the same shape as] _[ P][ i]_[.] Then we train the transformer by minimizing the following expected loss:


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0004-06.png)


where we only measure the loss of the transformer over all prompt prefixes with loop iteration _b_ 0 to _b_ , with _b_ 0 = max( _b − T,_ 0). This truncated loss is inspired by the truncated backpropagation through time (Hochreiter & Schmidhuber, 1997; Hinton & Sutskever, 2013) for computation saving.

**Model Configuration and Parameter Count.** For comparison with the unlooped transformer, we use a transformer identical to the one described in Garg et al. (2022), except for the number of layers. Specifically, we employ a GPT-2 model with an embedding dimension of _D_ = 256 and _h_ = 8 attention heads. The standard (unlooped) transformer has _L_ = 12 layers, and the looped transformer has _L_ = 1 layer. In terms of the number of parameters, the unlooped transformer comprises 9 _._ 48M parameters, and the looped transformer uses 0 _._ 79M. We follow the same training strategy: train with Adam optimizer, learning rate 0 _._ 0001, no weight decay or other explicit regularization (such as gradient clip, or data augmentation).

**Key Factors for Finding a Fixed-point Solution.** When deploying this looped architecture training, two key factors come into consideration: 1) the input injection in the looped architecture (Sec. 4.1), and 2) the maximum loop iterations during training (Sec. 4.2). The subsequent sections will illustrate the impact of these two factors, using linear regression as the specific task for in-context learning.

4.1 INPUT INJECTION TO LOOPED TRANSFORMER Reusing some notation, let _P_ represent the inputs to the transformer model _M_ ( _·_ ), and _Yt_ be the output after applying _M_ ( _·_ ) for _t_ iterations. A looped transformer can be represented as _Yt_ +1 = _M_ ( _Yt_ ; _P_ ), _∀t_ . Several studies (Lan et al., 2019; Dehghani et al., 2018) have investigated a specific variant termed the _weight-tying_ form: _Yt_ +1 = _M_ ( _Yt_ ) with _Y_ 0 = _P_ , and _t < T < ∞_ for some constant _T_ .

However, as _t_ approaches infinity, the influence of the initial input _Y_ 0 diminishes, and the solution becomes essentially random or unpredictable (Bai et al., 2019; Bansal et al., 2022). To incorporate the input _P_ into the solution of the looped transformer, we propose setting _Yt_ +1 = _M_ ( _Yt_ + _P_ ), but the choice of injecting is not limited to addition. In Fig. 3, we display the outcomes when training a looped transformer either with (default) input injection or without (referred to as weight-tying). During inference, the weight-tying transformer will quickly diverge after the trained loop iterations.


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0004-12.png)


Looped Transformer<br>Weight Tying<br>10 [0]<br>10 1<br>10 2<br>10 3<br>0 20 40 60 80 100<br>loop iterations<br>squared error<br>**----- End of picture text -----**<br>


Figure 3: Test error for the linear regression problem using _looped_ transformer, comparing models with default input injection to those without. Without input injection, the transformer’s performance deteriorates beyond the trained loop iterations.

4.2 CHOICE OF LOOP ITERATIONS To assess the _looped_ transformer performance at the _b_ -th loop iteration, we must execute this computation _b_ times consecutively. This can be analogized to a transformer architecture possessing _b_

layers in effect, albeit with shared weights throughout these layers. Choosing the value of _b_ requires a balance. A higher _b_ leads to longer training and inference time, whereas a lower _b_ limits the model’s potential. Furthermore, as denoted in Eq. 1, the loss is truncated, with only the outputs of _T_ loop iterations contributing to the loss function.

Similarly, there’s a trade-off when choosing _T_ : a smaller _T_ results in reduced memory usage but negatively impacts performance, whereas a larger _T_ may cause the gradient to fluctuate, making the training process unstable. This section focuses on the optimal selection of _b_ and _T_ values (Fig. 4) for the linear regression task. We analyze the suitability of _b_ values within the set _{_ 12 _,_ 20 _,_ 30 _,_ 40 _,_ 50 _}_ , and _T_ values in _{_ 5 _,_ 10 _,_ 15 _}_ for the linear function.


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0005-03.png)


12 20 30 40 50<br>1 0 [0] 10 [0] 10 [0]<br>10 1 10 1 10 1<br>10 2 10 2 10 2<br>10 3 10 3 10 3<br>0 50 100 150 200 0 50 100 150 200 0 50 100 150 200<br>loop iterations loop iterations loop iterations<br>squared error<br>**----- End of picture text -----**<br>


Figure 4: Evaluation of the _looped_ transformer on in-context learning linear functions with different _b_ and _T_ during training ( _b_ and _T_ are defined in Eq. 1). The figure from left to right is trained with _T_ = 5 _,_ 10 _,_ 15, and different colors present different _b_ values (denoted in the legend). The solid lines of various colors depict how the looped transformer, trained with a specific value of _b_ , performs as the loop iteration increases during inference. The corresponding dashed line represents the value of _b_ .

Fig. 4 suggests that a lower _b_ value might cause the looped transformer to diverge after the trained loop iterations, leading to a less robust fixed-point solution. On the other hand, a higher _b_ value allows the model to locate a fixed-point solution that avoids divergence after the trained loop iterations. However, exceeding a certain _b_ value initiates a decline in the convergence rate of the loop iteration.

A similar trade-off applies to the selection of _T_ ; a lower _T_ may compromise performance, whereas a larger _T_ could induce instability in training, a phenomenon documented in the recurrent model training literature (Jaeger, 2005). A _looped_ transformer with _b_ = 12 matches the effective depth of the unlooped transformer studied in Garg et al. (2022). Nevertheless, it fails to replicate the performance of the standard (unlooped) transformer.

An additional observation is that the _looped_ transformer consistently discovers a fixed-point solution that saturates prior to the trained iteration _b_ . This saturation of the fixed-point solution occurs due to the loss objective, which requires the looped transformer to match the target within _b_ steps. Consequently, selecting a smaller value of _b_ value expedites convergence to the fixed-point solution. However, beyond a certain value of _b_ , the convergence rate reaches saturation regardless of the increase in _b_ . For instance, training with _T_ = 15, _b_ = 40 _,_ 50 yields similar convergence rates.

**Optimal Choice of** _b_ **and** _T_ **.** Our goal is to efficiently train the _looped_ transformer for the indistribution task. This requires determining the minimal _b_ value that prevents divergence after training loop iterations. To minimize memory usage, we prefer a smaller _T_ value. Guided by these criteria, we adopt _b_ = 20 and _T_ = 15 for the linear regression task.

5 EXPERIMENTAL RESULTS

5.1 EXPERIMENTAL SETUP

We focus on the data-fitting problems generated by the linear model with problem dimension _d_ = 20, and in-context sample _k_ = 40. The parameters are sampled from _N_ (0 _, Id_ ), and the in-context samples _**x** i ∼N_ (0 _, Id_ ) as well. When measuring the performance, we evaluate 1280 prompts and report the 90% confidence interval over 1000 bootstrap trials. To ensure the error is invariant to the problem dimension, we also do normalization to the error as specified in Garg et al. (2022).

**Scheduled Training.** We follow the training curriculum in terms of _d_ and _k_ , as specified in Garg et al. (2022). Besides, we also implement a schedule on the parameter _b_ , where _b_ is progressively increased during the course of training. As a consequence, the truncated loss window starts at [1 _, T_ ] and then shifts over time to [ _b − T, b_ ]. It is worth noting that minimizing the mean squared error between the [1 _, T_ ] loop iteration and the target can be more challenging than for [ _b − T, b_ ].

Consequently, we avoid referring to this approach as “curriculum learning,” as that term typically refers to starting with a less difficult task and gradually moving on to more challenging ones. Rather,

![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0006-01.png)


1.5 1.5<br>12.5<br>1.0 1.0 10.0 Transformer L=12<br>7.5 Looped Transformer b=20Looped Transformer b=30<br>0.5 0.5 5.0 Looped Transformer b=50Looped Transformer b=100<br>Least Squares<br>2.5<br>0.0 0.0 0.0<br>0 10 20 30 40 0 10 20 30 40 0 10 20 30 40<br>in-context examples in-context examples in-context examples<br>(a) Skewed Covariance (b) Noisy Linear Regression (c) Scaled  x  with scaling=3<br>squared error squared error squared error<br>**----- End of picture text -----**<br>


Figure 6: Evaluation of the transformer trained on linear functions, tested under various conditions: a) inputs with skewed covariance, b) noisy linear functions, and c) scaled inputs.

this strategy can be seen as a method to kick-start the training of the transformer model in a loop structure. In general, the decision to use or not to use the scheduling does not significantly impact the outcome. However, in some instances, we observe superior results achieved by training with a schedule for _b_ . More details can be found in Appendix E.

5.2 LOOPED TRANSFORMER CAN IN-CONTEXT LEARN LINEAR REGRESSION _**Looped**_ **Transformer Matches the Performance of Standard Transformer when Evaluating InDistribution.** As indicated in Fig. 2 (right), the _looped_ transformer trained with _b_ = 20 and _T_ = 15 is able to match the performance of the standard transformer, almost matching the performance of the traditional optimal solver: the ordinary least squares.

_**Looped**_ **Transformer Learns Efficiently with Fewer Distinct InDistribution Prompts.** We further evaluate the sample complexity of transformer training. Specifically, we ask how many distinct prompts need to be seen during training for the transformer or the _looped_ transformer to learn the function. To do so, instead of generating the linear function on the fly in each iteration, we generate the training dataset before training. Thus, during training, the transformer may encounter the same prompt multiple times. To isolate the impact of curriculum learning, we disable this strategy during and focus on the linear regression task with problem dimension _d_ = 10, in-context samples _k_ = 20. The results are presented in Fig. 5. Due to the fewer parameters in the looped transformer, it is able to learn the function with fewer distinct prompts/functions compared to the standard transformer. More results regarding different problem dimensions are presented in Appendix C.


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0006-06.png)


**----- Start of picture text -----**<br>
1.2<br>Transformer<br>1.0 Looped Transformer<br>0.8<br>0.6<br>0.4<br>0.2<br>1k 2k 5k 10k 20k 40k 80k<br>distinct prompts/functions seen during training<br>squared error<br>**----- End of picture text -----**<br>


Figure 5: Performance of transformer on linear functions with _d_ = 10 and _k_ = 21, when trained with different numbers of distinct prompts/functions.

_**Looped**_ **Transformer Exhibits a Certain Inductive Bias when Evaluating Out-of-Distribution.** Recall that the transformer is trained with _**x** ∼N_ (0 _, Id_ ). We now evaluate it on: a) inputs with skewed covariance, b) inputs with noise, and c) in-context example inputs and query inputs that lie in different orthants. The result is shown in Fig. 6. Rather than mastering the true algorithm applied to the linear regression problem irrespective of shifts in the input distribution, the _looped_ transformer exhibits an inductive bias favoring simpler solutions when compared to the unlooped transformer. This results in improved handling of (a) skewed covariance inputs.

In the task of (b) noisy linear regression, the _looped_ transformer displays a reduced peak in the double descent curve, similar to the effects of applying minor regularization to the base model for resolving noisy linear regression. Bhattamishra et al. (2022) also reported the simplicity bias of the random transformer towards low sensitivity in the boolean function base. However, this inductive bias towards simplicity can negatively impact performance when there is a scaling shift in the input distribution. As depicted in Fig. 6 (c), during the inference process, if we sample _**x**_ such that _**x**_ = 3 _**z**_ , and _**z** ∼N_ (0 _, I_ ), the _looped_ transformer underperforms compared to the unlooped transformer. More extrapolation results can be found in Appendix D.

5.3 IMPACT OF MODEL ARCHITECTURE VARIATIONS ON LOOPED TRANSFORMER PERFORMANCE

In this section, we explore the impact of varying the number of layers ( _L_ ), heads ( _h_ ), and embedding dimension ( _D_ ) on the _looped_ transformer. These experiments are trained with _b_ = 30, _T_ = 15. **Varying the Number of Layers.** In Fig. 7 (left), we plot the squared error for the transformer with _L_ layers, and the looped transformer with _L_ layers, applying _t_ loop iterations. From the figure, we observe that as _L_ increases, convergence is achieved more rapidly. To match the performance of a standard transformer with _L_ layers, the looped transformer needs more than _L_ loop iterations, i.e. the

![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0007-01.png)


10 [0] unloopedL=1 L=1, D=256h=2<br>L=2 h=4<br>10 1 L=4L=8L=12 10 1 h=16h=32<br>L=20 L=1, h=8<br>D=64<br>10 2 loopedL=1 10 2 D=128D=384<br>L=2 D=512<br>L=4<br>10 3 10 3 D=256, h=8L=1<br>0 20 loop iterations40 60 80 100 0 20 loop iterations40 60 80 100 L=2L=4<br>squared error squared error<br>**----- End of picture text -----**<br>


Figure 7: Let _D_ be the transformer embedding dimension, _L_ be the number of layers, and _h_ be the number of heads. For linear functions with problem dimension _d_ = 20, and in-context samples _k_ = 40, we test the following: (left) the standard (unlooped) transformer and _looped_ transformer with _D_ = 256 and _h_ = 8, but varying _L_ , and (right) _looped_ transformer with varying _L_ and _D_ , _h_ .

effective depth of the looped transformer exceeds that of the standard transformer. For instance, a looped transformer with a single layer requires roughly 20 iterations in order to achieve an 8-layer transformer’s performance. This suggests that the transformer and the _looped_ transformer learn different representations at each layer (iteration).

To delve deeper into the learning dynamics of each layer in both the transformer and the looped transformer, we employ the model probing technique suggested by Akyurek¨ et al. (2022); Alain & Bengio (2016). Reusing some notation, we represent the output of the standard transformer’s _t_ -th layer or the looped transformer’s _t_ loop iterations as _Yt_ . An MLP model is trained on _Yt_ to learn target probes, specifically _**X**[T]_ _**y**_ for the gradient component and the _**w** ols_ for the optimal least squares solution. The mean squared error for model probing is illustrated in Fig. 8. While standard transformers initially capture representations relevant to _**X**[T]_ _**y**_ and _**w** ols_ , and subsequently shift focus to other statistics, the _looped_ transformer consistently refines its representations related to the target probes acro ~~ss its loop iterations.~~ Details of the model probing are presented in Appendix F.


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0007-05.png)


**----- Start of picture text -----**<br>
Transformer Looped Transformer<br>X [T] Y probe error wOLS probe error<br>0.04 0.04<br>0.02 0.02<br>0.00 0.00<br>0 5 10 15 20 0 5 10 15 20<br>Layer / Loop Iteration Layer / Loop Iteration<br>MSE MSE<br>**----- End of picture text -----**<br>


Figure 8: _How do the transformer and the looped transformer encode information across layers/iterations?_ We train a 2-layer MLP probing model to recover the target probe from the transformer’s output at _t_ -th layer/loop iteration. The dashed line indicates the minimal probe error obtained in a control task, where the linear regression parameter _**w**_ is fixed to be **1** . Contrasting with the standard transformer, which decodes the target probe optimally around the 10-th layer, the _looped_ transformer steadily refines its representation, improving the decoding of the target probe with each subsequent loop iteration.

**Varying the Number of Heads and Embedding Dimension.** Fig. 7 (right) illustrates the squared error of the _looped_ transformer for various combinations of _L_ , _D_ , and _h_ . With _L_ = 1 and _h_ = 8 held constant, increasing _D_ leads to improved convergence, saturating at _D_ = 256. When holding _D_ = 256 and _h_ = 8 constant and varying _L_ , the _looped_ transformer shows similar convergence performance. The primary differences are in the speed of convergence. Adjusting only _h_ with fixed _L_ and _D_ , the looped transformer’s error decreases as _h_ rises from 2 to 8. However, the error increases when _h_ progresses from 8 to 32. Here, we follow the standard implementation of GPT-2[2] , where the per-head embedding dimension is defined as _[D] h_[.][This definition implies a trade-off in the transformer] between the number of heads and the per-head embedding dimension as _h_ varies.

5.4 HIGHER COMPLEXITY FUNCTION CLASSES In this section, we shift our focus to function classes of higher complexity: a) the sparse linear model with _d_ = 20, _k_ = 100, and non-sparse entry _s_ = 3; b) the decision tree with depth= 4 and input dimension _d_ = 20; c) the 2-layer ReLU neural network with 100 hidden neurons and input dimension _d_ = 20. For these functions, parameters are sampled from _N_ (0 _, Id_ ), and in-context samples _**x** i ∼N_ (0 _, Id_ ). This setup follows the methodology described in Garg et al. (2022), and is further detailed in Appendix A. We also conduct experiments on OpenML datasets, which better represents practical scenarios. Details of experiment setup and results for OpenML (Vanschoren et al., 2013) datasets are available in Appendix G.

**Optimal Loop Iterations in the Looped Transformer for Different Functions.** In Sec. 4.2, we highlight that for the _looped_ transformer trained on a linear regression task, a larger value of _b_ and an

> 2https://github.com/karpathy/nanoGPT

appropriate _T_ enhance its ability to discover a fixed-point solution that remains stable beyond the trained loop iterations. This observation is consistent across various functions, but the optimal _b_ and _T_ values may vary. Fig. 9 depicts the performance of _looped_ transformer trained with _T_ = 10 but varying _b_ values on different functions.

Comparison with Fig. 4 indicates that tasks with higher complexity, like linear regression (which is more parameter-intensive than sparse linear regression), necessitate increased _b_ and _T_ values to achieve stable convergence during training. For instance, with _T_ = 10, linear regression diverges at _b_ = 20, whereas sparse linear regression converges to a fixed point. The values of _b_ and _T_ required can be indicative of the complexity a transformer faces when tackling a specific task. Interestingly, while learning a 2-layer neural network is more challenging (Chen et al., 2022), it requires fewer _b_ ~~a~~ nd _T_ for the loop ~~ed transformer in c~~ omparison ~~to seemingly simp~~ ler tasks, such as linear regression. Complete results of the looped transformer trained with various _b_ and _T_ are presented in Appendix B.


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0008-03.png)


12 20 3 0 40 50 12 50 70 100 12 20 30 40 50<br>10 [0] 10 [0]<br>1.0<br>10 1 0.6<br>10 1 0.4<br>10 2 0.3<br>0.2<br>10 3 0 50 100 150 200 10 2 0 50 100 150 200 0 50 100 150 200<br>loop iterations loop iterations loop iterations<br>(a) Sparse Linear Regression. (b) Decision Tree. (c) 2-layer ReLU NN.<br>squared error<br>**----- End of picture text -----**<br>


Figure 9: Evaluation of the _looped_ transformeron in-context learning data generated from a) the sparse linear function, b) the random decision tree, and c) the 2-layer ReLU neural network with _T_ = 10 and different _b_ during training ( _b_ is defined in Eq. 1). The solid lines of various colors depict how the looped transformer, trained with a specific value of _b_ , performs as the loop iteration increases during inference. The corresponding dashed line represents the value of _b_ .

**Looped Transformer Matches or Outperforms Standard Transformer.** Through a comprehensive hyperparameter search, we identify optimal values for _b_ and _T_ , as detailed in Appendix B. Specifically, for data generated from a) sparse linear functions, we use _b_ = 20 and _T_ = 10; b) decision trees, _b_ = 70 and _T_ = 15; and c) 2-layer ReLU NNs, _b_ = 12 and _T_ = 5. We then compare the performance of _looped_ transformer against the standard transformer and other baseline solvers, as depicted in Fig. 10. Of all the tasks we examine, the _looped_ transformer consistently matches the standard transformer, except for the sparse linear regression tasks, where the _looped_ transformer **outperforms** the standard transformer, and even the Lasso (Tibshirani, 1996). By **outperforming** , we do not refer to the precision of the final solution but to the trend relative to the number of in-context samples. For instance, with 40 in-context samples, the Lasso achieves a solution with an error of 1.32e-04, the Least Squares reaches 8.21e-14, the looped transformer achieves 6.12e-04, and the standard transformer achieves 0.0017. However, with fewer than 10 in-context samples, the looped transformer has a smaller error than the Lasso solution. Here we do a hyperparameter search for Lasso over _α ∈{_ 1 _e −_ 4 _,_ 1 _e −_ 3 _,_ 0 _._ 01 _,_ 0 _._ 1 _,_ 1 _}_ , where _α_ is the _ℓ_ 1 parameter, and select the best _α_ = 0 _._ 01. We conjecture that this performance gain is a result of the inductive bias of the _looped_ transformer, which favors simpler (i.e., sparser) solutions over their more complex counterparts. When tackling sparse problems, this inherent bias enhances the performance of the _looped_ transformer.

**Performance Analysis of Looped Transformer Across Varying Sparsity Levels in Sparse Linear Regression.** The looped transformer demonstrates enhanced performance in the sparse linear regression task compared to the unlooped transformer. To further investigate this, we examine the task under varying levels of sparsity, which represent different task difficulties. To enable the _looped_ transformer to handle all complexity levels, we choose parameters _b_ = 30 and _T_ = 15. As presented


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0008-07.png)


1.5 1.25<br>1.00 Transformer 1.00<br>0.750.500.25 TransformerLeast SquaresAveragingLassoLooped Transformer 1.00.5 3-Nearest NeighborsGreedy Tree LearningGreedy Tree Learning(w/ sign preproc.)XGBoostXGBoost(w/ sign preproc.)Looped Transformer 0.750.500.25 TransformerLeast Squares3-Nearest Neighbors2-layer NN, GDLooped Transformer<br>0.00 0.0 0.00<br>0 10 20 30 40 0 20 40 60 80 100 0 20 40 60 80 100<br>in-context examples in-context examples in-context examples<br>(a) Sparse Linear Regression. (b) Decision Tree. (c) 2-layer ReLU NN.<br>squared error squared error squared error<br>**----- End of picture text -----**<br>


Figure 10: Performance evaluation of the trained transformer on in-context learning data from: a) sparse linear functions, b) random decision trees, and c) 2-layer ReLU neural networks. The _looped_ transformer matches or even surpasses the transformer’s performance using only 1/12th of the parameters employed by the latter.

in Fig. 11, the results show that across all sparsity levels of the weight vector for the sparse linear function, the _looped_ transformer consistently outperforms the unlooped transformer, especially when the number of in-context samples is limited.


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0009-02.png)


1.00 Looped Transformer<br>Transformer<br>0.75<br>s=<br>0.50 1<br>3<br>0.25 6<br>9<br>12<br>0.00<br>0 10 20 30 40<br>in-context examples<br>squared error<br>**----- End of picture text -----**<br>


Figure 11: Performance of _looped_ transformer in solving sparse linear functions with problem dimension _d_ = 20. We examine sparsity levels _s_ = 1 _,_ 3 _,_ 6 _,_ 9 _,_ 12, where only _s_ entries are non-zero. Across all sparsity levels, the _looped_ transformer consistently matches or outperforms the unlooped transformer, achieving more accurate solutions with fewer in-context samples.

6 DISCUSSION AND FUTURE WORK

**Mathematical Insights of Looped Transformers.** The expressive power of recurrent models has been widely investigated in the literature: Theorem 3 in Bai et al. (2019) demonstrated that any traditional _L_ -layer neural network can be represented by a weight-tied, input-injected network. Further, Giannou et al. (2023) explored the potential of an encoder looped transformer to function as a universal computer. Our work concentrates on empirically validating the looped architecture, offering a practical training method for a looped decoder transformer in in-context learning. Investigating the expressiveness of this transformer presents a promising future research direction.

**Looped Transformer Emulates Fixed-Point Iteration Method Within Training Distribution.** Through our designed training method, the looped transformer successfully approximates fixed-point solutions beyond the iterations it was trained on, effectively emulating the fixed-point iteration method within the training distribution. Nevertheless, these solutions come with an inherent error floor and have limited performance on out-of-distribution prompts. As a result, our trained looped transformer fails to identify an actual algorithm that generalizes to any input distribution, but only emulates the algorithm with the particular input distribution it is trained on. Overcoming this limitation, and enhancing the transformer-derived solver to match the generalization capabilities of conventional algorithms presents a promising avenue for future research.

**Choice of** _b_ **and** _T_ **and the Notion of Task Difficulty.** As discussed in Sec. 5.4, increasing the loop iterations ( _b_ ) and truncated loss window size ( _T_ ) enables the looped transformer to find a fixed-point solution that does not diverge beyond the trained loop iterations. The optimal values for _b_ and _T_ are determined through hyperparameter tuning, selecting the minimum parameters necessary to prevent divergence in the looped transformer. These optimal values of _b_ and _T_ reflect the complexity of a task from the transformer’s perspective. A task that is inherently more complex will require larger values of _b_ and _T_ to achieve convergence to a fixed-point solution, whereas simpler tasks will require smaller values. Thus, the parameters _b_ and _T_ could be used as a metric to assess the difficulty level of tasks for transformers. Expanding on this, in practice where tasks exhibit varying degrees of complexity, an adaptive looping strategy could be beneficial. These strategies could include token-level adaptive loop iterations, as proposed by Dehghani et al. (2018), or in-context multi-task inference.

**Choice of** _b_ **and** _T_ **and their Memory-Computation Trade-off.** The computational cost of training a looped transformer is tied to the selected values of _b_ and _T_ . Specifically, _b_ determines the transformer’s forward pass time, since the looped transformer has to assess _b_ -th loop iteration’s output by unrolling _b_ times. _T_ influences the memory requirements during training, given that the loss is computed over _T_ iterations. If the goal is to approximate a fixed-point solution using the looped transformer, one could circumvent intensive tuning of _b_ and _T_ . Instead, opting for a larger _b_ , a suitably chosen _T_ , and incorporating regularization strategies such as mixed-precision training, gradient clipping, and weight decay may be beneficial. These regularization strategies could potentially alleviate the instability issues associated with _T_ . We omit these regularization methods to maintain a fair comparison with the transformer training methodologies outlined in Garg et al. (2022).

7 CONCLUSION

Motivated by the widespread application of iterative algorithms in solving data-fitting problems across various function classes, we analyzed the loop architecture choice and training strategy, then developed a training method for the looped transformer. This methodology enables the looped transformer to approximate fixed-point solutions beyond the initially trained loop iterations. We hope this work can contribute to the community in understanding and developing better training strategies for transformers in solving data-fitting problems.

REFERENCES

- Kwangjun Ahn, Xiang Cheng, Hadi Daneshmand, and Suvrit Sra. Transformers learn to implement preconditioned gradient descent for in-context learning. _ArXiv_ , abs/2306.00297, 2023. URL https://api.semanticscholar.org/CorpusID:258999480.

- Ekin Akyurek,¨ Dale Schuurmans, Jacob Andreas, Tengyu Ma, and Denny Zhou. What learning algorithm is in-context learning? investigations with linear models. _ArXiv_ , abs/2211.15661, 2022. URL https://api.semanticscholar.org/CorpusID:254043800.

- Guillaume Alain and Yoshua Bengio. Understanding intermediate layers using linear classifier probes. _ArXiv_ , abs/1610.01644, 2016. URL https://api.semanticscholar.org/CorpusID: 9794990.

- Shaojie Bai, J. Zico Kolter, and Vladlen Koltun. Trellis networks for sequence modeling. _ArXiv_ , abs/1810.06682, 2018.

- Shaojie Bai, J. Zico Kolter, and Vladlen Koltun. Deep equilibrium models. _ArXiv_ , abs/1909.01377, 2019.

- Shaojie Bai, Vladlen Koltun, and J. Zico Kolter. Multiscale deep equilibrium models. _ArXiv_ , abs/2006.08656, 2020.

- Shaojie Bai, Vladlen Koltun, and J. Zico Kolter. Stabilizing equilibrium models by jacobian regularization. In _International Conference on Machine Learning_ , 2021.

- Shaojie Bai, Vladlen Koltun, and J. Zico Kolter. Neural deep equilibrium solvers. In _International Conference on Learning Representations_ , 2022.

- Yu Bai, Fan Chen, Haiquan Wang, Caiming Xiong, and Song Mei. Transformers as statisticians: Provable in-context learning with in-context algorithm selection. _ArXiv_ , abs/2306.04637, 2023. URL https://api.semanticscholar.org/CorpusID:259095794.

- Arpit Bansal, Avi Schwarzschild, Eitan Borgnia, Zeyad Ali Sami Emam, Furong Huang, Micah Goldblum, and Tom Goldstein. End-to-end algorithm synthesis with recurrent networks: Logical extrapolation without overthinking. _ArXiv_ , abs/2202.05826, 2022.

- Yoshua Bengio, Rejean´ Ducharme, Pascal Vincent, and Christian Janvin. A neural probabilistic language model. _J. Mach. Learn. Res._ , 3:1137–1155, 2003.

- S. Bhattamishra, Arkil Patel, Varun Kanade, and Phil Blunsom. Simplicity bias in transformers and their ability to learn sparse boolean functions. _ArXiv_ , abs/2211.12316, 2022.

- Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, T. J. Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeff Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. Language models are few-shot learners. _ArXiv_ , abs/2005.14165, 2020.

- Franccois Charton. Linear algebra with transformers. _Trans. Mach. Learn. Res._ , 2022, 2021.

- Franccois Charton. What is my math transformer doing? - three results on interpretability and generalization. _ArXiv_ , abs/2211.00170, 2022.

- Sitan Chen, Aravind Gollakota, Adam R. Klivans, and Raghu Meka. Hardness of noise-free learning for two-hidden-layer neural networks. _ArXiv_ , abs/2202.05258, 2022. URL https://api. semanticscholar.org/CorpusID:246706042.

- Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, Parker Schuh, Kensen Shi, Sasha Tsvyashchenko, Joshua Maynez, Abhishek Rao, Parker Barnes, Yi Tay, Noam M. Shazeer, Vinodkumar Prabhakaran, Emily Reif, Nan Du, Benton C. Hutchinson, Reiner Pope, James Bradbury, Jacob Austin, Michael Isard, Guy Gur-Ari, Pengcheng Yin, Toju Duke, Anselm

Levskaya, Sanjay Ghemawat, Sunipa Dev, Henryk Michalewski, Xavier Garc´ıa, Vedant Misra, Kevin Robinson, Liam Fedus, Denny Zhou, Daphne Ippolito, David Luan, Hyeontaek Lim, Barret Zoph, Alexander Spiridonov, Ryan Sepassi, David Dohan, Shivani Agrawal, Mark Omernick, Andrew M. Dai, Thanumalayan Sankaranarayana Pillai, Marie Pellat, Aitor Lewkowycz, Erica Moreira, Rewon Child, Oleksandr Polozov, Katherine Lee, Zongwei Zhou, Xuezhi Wang, Brennan Saeta, Mark D´ıaz, Orhan Firat, Michele Catasta, Jason Wei, Kathleen S. Meier-Hellstern, Douglas Eck, Jeff Dean, Slav Petrov, and Noah Fiedel. Palm: Scaling language modeling with pathways. _J. Mach. Learn. Res._ , 24:240:1–240:113, 2022. URL https://api.semanticscholar. org/CorpusID:247951931.

- Zihang Dai, Zhilin Yang, Yiming Yang, Jaime G. Carbonell, Quoc V. Le, and Ruslan Salakhutdinov. Transformer-xl: Attentive language models beyond a fixed-length context. _ArXiv_ , abs/1901.02860, 2019.

- Juliette Decugis, Max Emerling, Ashwin Ganesh, Alicia Y. Tsai, and Laurent El Ghaoui. On the abilities of mathematical extrapolation with implicit models. 2022.

Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, and Lukasz Kaiser. Universal transformers. _ArXiv_ , abs/1807.03819, 2018.

Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. Bert: Pre-training of deep bidirectional transformers for language understanding. _ArXiv_ , abs/1810.04805, 2019.

- Nan Ding, Tomer Levinboim, Jialin Wu, Sebastian Goodman, and Radu Soricut. Causallm is not optimal for in-context learning. 2023. URL https://api.semanticscholar.org/ CorpusID:260887420.

- Danimir T. Doncevic, Alexander Mitsos, Yu Guo, Qianxiao Li, Felix Dietrich, Manuel Dahmen, and Ioannis G. Kevrekidis. A recursively recurrent neural network (r2n2) architecture for learning iterative algorithms. _ArXiv_ , abs/2211.12386, 2022.

- Nouha Dziri, Ximing Lu, Melanie Sclar, Xiang Lorraine Li, Liwei Jian, Bill Yuchen Lin, Peter West, Chandra Bhagavatula, Ronan Le Bras, Jena D. Hwang, Soumya Sanyal, Sean Welleck, Xiang Ren, Allyson Ettinger, Za¨ıd Harchaoui, and Yejin Choi. Faith and fate: Limits of transformers on compositionality. _ArXiv_ , abs/2305.18654, 2023. URL https://api.semanticscholar. org/CorpusID:258967391.

- Deqing Fu, Tian-Qi Chen, Robin Jia, and Vatsal Sharan. Transformers learn higher-order optimization methods for in-context learning: A study with linear models. _arXiv preprint arXiv:2310.17086_ , 2023.

- Shivam Garg, Dimitris Tsipras, Percy Liang, and Gregory Valiant. What can transformers learn in-context? a case study of simple function classes. _ArXiv_ , abs/2208.01066, 2022.

- Angeliki Giannou, Shashank Rajput, Jy yong Sohn, Kangwook Lee, Jason D. Lee, and Dimitris Papailiopoulos. Looped transformers as programmable computers. _ArXiv_ , abs/2301.13196, 2023.

- Angeliki Giannou, Liu Yang, Tianhao Wang, Dimitris Papailiopoulos, and Jason D Lee. How well can transformers emulate in-context newton’s method? _arXiv preprint arXiv:2403.03183_ , 2024.

- Surbhi Goel, Sham M. Kakade, Adam Tauman Kalai, and Cyril Zhang. Recurrent convolutional neural networks learn succinct learning algorithms. _ArXiv_ , abs/2209.00735, 2022.

- Geoffrey E. Hinton and Ilya Sutskever. Training recurrent neural networks. 2013.

- Sepp Hochreiter and Jurgen¨ Schmidhuber. Long short-term memory. _Neural Computation_ , 9: 1735–1780, 1997.

- DeLesley S. Hutchins, Imanol Schlag, Yuhuai Wu, Ethan Dyer, and Behnam Neyshabur. Blockrecurrent transformers. _ArXiv_ , abs/2203.07852, 2022.

- Herbert Jaeger. A tutorial on training recurrent neural networks , covering bppt , rtrl , ekf and the ” echo state network ” approach - semantic scholar. 2005.

- Andrew Jaegle, Felix Gimeno, Andrew Brock, Andrew Zisserman, Oriol Vinyals, and Joao Carreira.˜ Perceiver: General perception with iterative attention. In _International Conference on Machine Learning_ , 2021.

- Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, and Radu Soricut. Albert: A lite bert for self-supervised learning of language representations. _ArXiv_ , abs/1909.11942, 2019.

- Nayoung Lee, Kartik Sreenivasan, Jason D Lee, Kangwook Lee, and Dimitris Papailiopoulos. Teaching arithmetic to small transformers. _arXiv preprint arXiv:2307.03381_ , 2023.

- Yingcong Li, Muhammed Emrullah Ildiz, Dimitris Papailiopoulos, and Samet Oymak. Transformers as algorithms: Generalization and stability in in-context learning. 2023.

- Ziqian Lin and Kangwook Lee. Dual operating modes of in-context learning. _arXiv preprint arXiv:2402.18819_ , 2024.

- Bingbin Liu, Jordan T. Ash, Surbhi Goel, Akshay Krishnamurthy, and Cyril Zhang. Transformers learn shortcuts to automata. _ArXiv_ , abs/2210.10749, 2022.

- Arvind V. Mahankali, Tatsunori Hashimoto, and Tengyu Ma. One step of gradient descent is provably the optimal in-context learner with one layer of linear self-attention. _ArXiv_ , abs/2307.03576, 2023.

- Sewon Min, Xinxi Lyu, Ari Holtzman, Mikel Artetxe, Mike Lewis, Hannaneh Hajishirzi, and Luke Zettlemoyer. Rethinking the role of demonstrations: What makes in-context learning work? In _Conference on Empirical Methods in Natural Language Processing_ , 2022.

- Samuel Muller, Noah Hollmann, Sebastian Pineda Arango, Josif Grabocka, and Frank Hutter. Transformers can do bayesian inference. _ArXiv_ , abs/2112.10510, 2021.

- Catherine Olsson, Nelson Elhage, Neel Nanda, Nicholas Joseph, Nova DasSarma, T. J. Henighan, Benjamin Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Scott Johnston, Andy Jones, John Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom B. Brown, Jack Clark, Jared Kaplan, Sam McCandlish, and Christopher Olah. In-context learning and induction heads. _ArXiv_ , abs/2209.11895, 2022.

- Greg Ongie, Ajil Jalal, Christopher A. Metzler, Richard Baraniuk, Alexandros G. Dimakis, and Rebecca M. Willett. Deep learning techniques for inverse problems in imaging. _IEEE Journal on Selected Areas in Information Theory_ , 1:39–56, 2020.

- Alec Radford, Jeff Wu, Rewon Child, David Luan, Dario Amodei, and Ilya Sutskever. Language models are unsupervised multitask learners. 2019.

- Allan Raventos, Mansheej Paul, Feng Chen, and Surya Ganguli. The effects of pretraining task diversity on in-context learning of ridge regression. In _ICLR 2023 Workshop on Mathematical and Empirical Understanding of Foundation Models_ , 2023.

- Robert Tibshirani. Regression shrinkage and selection via the lasso. _Journal of the royal statistical society series b-methodological_ , 58:267–288, 1996.

- Joaquin Vanschoren, Jan N. van Rijn, Bernd Bischl, and Luis Torgo. Openml: networked science in machine learning. _SIGKDD Explorations_ , 15(2):49–60, 2013. doi: 10.1145/2641190.2641198. URL http://doi.acm.org/10.1145/2641190.264119.

- Ashish Vaswani, Noam M. Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. In _NIPS_ , 2017.

- Johannes von Oswald, Eyvind Niklasson, E. Randazzo, Joao Sacramento, Alexander Mordvintsev,˜ Andrey Zhmoginov, and Max Vladymyrov. Transformers learn in-context by gradient descent. _ArXiv_ , abs/2212.07677, 2022.

- Z. Wang, Yao Ma, Zitao Liu, and Jiliang Tang. R-transformer: Recurrent neural network enhanced transformer. _ArXiv_ , abs/1907.05572, 2019.

- Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Ed Huai hsin Chi, F. Xia, Quoc Le, and Denny Zhou. Chain of thought prompting elicits reasoning in large language models. _ArXiv_ , abs/2201.11903, 2022.

- Ezra Winston and J. Zico Kolter. Monotone operator equilibrium networks. _ArXiv_ , abs/2006.08591, 2020.

- Sang Michael Xie, Aditi Raghunathan, Percy Liang, and Tengyu Ma. An explanation of in-context learning as implicit bayesian inference. _ArXiv_ , abs/2111.02080, 2021.

- Ruiqi Zhang, Spencer Frei, and Peter L. Bartlett. Trained transformers learn linear models in-context. _ArXiv_ , abs/2306.09927, 2023a.

- Ruiqi Zhang, Jingfeng Wu, and Peter L Bartlett. In-context learning of a linear transformer block: Benefits of the mlp component and one-step gd initialization. _arXiv preprint arXiv:2402.14951_ , 2024.

- Shizhuo Dylan Zhang, Curt Tigges, Stella Rose Biderman, Maxim Raginsky, and Talia Ringer. Can transformers learn to solve problems recursively? 2023b.

- Yi Zhang, Arturs Backurs, Sebastien´ Bubeck, Ronen Eldan, Suriya Gunasekar, and Tal Wagner. Unveiling transformers with lego: a synthetic reasoning task. _ArXiv_ , abs/2206.04301, 2022.

- Denny Zhou, Nathanael Scharli, Le Hou, Jason Wei, Nathan Scales, Xuezhi Wang, Dale Schuurmans, Olivier Bousquet, Quoc Le, and Ed Huai hsin Chi. Least-to-most prompting enables complex reasoning in large language models. _ArXiv_ , abs/2205.10625, 2022a.

- Hattie Zhou, Azade Nova, H. Larochelle, Aaron C. Courville, Behnam Neyshabur, and Hanie Sedghi. Teaching algorithmic reasoning via in-context learning. _ArXiv_ , abs/2211.09066, 2022b.

A DETAILED SETUP FOR FUNCTION CLASSES

For completeness, we detail the setup of the function classes here, adhering to the settings in Garg et al. (2022). Inputs _**x** ∼N_ (0 _, I_ ) are consistent across all function classes.

**Linear Function.** For linear function with dimension _d_ , we sample the parameter of linear function _**w** ∼_ R _[d]_ following _N_ (0 _, I_ ).

**Sparse Linear Function.** We follow the same distribution setting as in linear function, and we uniformly select _s_ out of _d_ dimension to be nonzero.

**Decision Tree.** We employ a binary decision tree with a depth of 4. At each non-leaf node, the decision to branch left or right is based on the sign of a randomly selected coordinate of the input _**x**_ . This coordinate is chosen uniformly at random. The leaf nodes are initialized following a normal distribution _N_ (0 _, I_ ). The evaluation of an input _**x**_ involves traversing from the root to a leaf node, moving left for a negative coordinate and right for a positive one, with the output being the value of the reached leaf node.

**2-layer ReLU NN.** We initialize the weights of the network following _N_ (0 _, I_ ), and set the hidden layer dimension to be 100.

B CHOICE OF LOOP ITERATIONS AND ITS EFFECT ON IN-CONTEXT PERFORMANCE

In this section, we present the result (Fig. 12) of the _looped_ transformer performance when trained with different _b_ and _T_ for the following function classes: a) linear functions with problem dimension _d_ = 20 and in-context samples _k_ = 40, b) sparse linear functions with problem dimension _d_ = 20, in-context samples _k_ = 40, and non-sparse entry _s_ = 3, c) decision tree with problem dimension

_d_ = 20, depth to be 4, and in-context samples _k_ = 100, as well as d) 2-layer ReLU NN with problem dimension _d_ = 20, 100 hidden neurons, and in-context samples _k_ = 100.

Recall that the target function we aim to minimize during the training of _looped_ transformer is:


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0014-03.png)


where _P[i]_ denotes the prompt prefix with _i_ in-context samples _P[i]_ = ( _**x**_ 1 _, f_ ( _**x**_ 1) _, · · · ,_ _**x** i, f_ ( _**x** i_ ) _,_ _**x** i_ +1), _Yt_ ( _P[i] |θ_ ) is the output of the _looped_ transformer with parameter _θ_ after _t_ looping iterations. _b_ 0 = max( _b − T,_ 0). The choice of _b_ affects how many loop iterations the _looped_ transformer needs to unroll during the training, and _T_ represents the truncated window size for the loss calculation.

For linear regression, sparse linear regression, and 2-layer ReLU NN tasks, we investigate the different values of _b_ in _{_ 12 _,_ 20 _,_ 30 _,_ 40 _,_ 50 _}_ , and for the more challenging task – decision tree, we search over _b_ values in _{_ 12 _,_ 50 _,_ 70 _,_ 100 _}_ . For all tasks, we investigate _T_ values in _{_ 5 _,_ 10 _,_ 15 _}_ . Larger _T_ values such as _T_ = 20 will result in training instability if trained without any stabilization technique such as weight decay, mixed-precision, or gradient norm clip. But once employed with those techniques, it is safe to train with large _T_ as well. In Fig. 12 and Fig. 13, we present the result of the looped transformer, when trained with different _b_ and _T_ , the performance on different tasks, with respect to the loop iterations, and with respect to the in-context samples.

For each task, the results are consistent: training with smaller _T_ will yield a larger mean squared error in the in-context learning solution. When _T_ is held constant, larger _b_ will enable the _looped_ transformer to find a fixed-point solution. As _b_ increases, the performance improves until it reaches a point of saturation.

Across tasks, we can see a clear pattern of the choice of _b_ and _T_ related to the level of difficulty of the task. Sparse linear regression, which has fewer parameters in its function class, requires fewer _b_ and _T_ to find a converged solution compared to linear regression. The decision tree task requires the learning of 2[depth][+1] _−_ 1 number of parameters (in our case, 31 parameters). Thus it requires a larger _b_ to find a fixed-point solution. Counterintuitively, the 2-layer ReLU neural network, which contains in total 21 _×_ 100 number of parameters, only requires _b_ = 12 to find a fixed-point solution. The reason why data generated from a 2-layer ReLU neural network only requires a small value of _b_ to find the fixed-point solution remains unclear. We conjecture that the value of _b_ is an indication of the task’s difficulty for the looped transformer to solve.

C EFFECT OF NUMBER OF DISTINCT PROMPTS / FUNCTIONS SEEN DURING TRAINING

In Section 5, we investigated the impact of the number of distinct prompts during transformer training for a problem dimension _d_ = 10 and in-context samples _k_ = 20. In this section, we extend the results to include (1) _d_ = 5, _k_ = 10, and (2) _d_ = 20, _k_ = 40. It is important to note that all experiments were conducted without the use of curriculum learning for _d_ and _k_ . For the looped transformer, we set _b_ = 30, and _T_ = 15, and we don’t apply scheduling in the loop iterations as well. For _d_ = 5, we investigated learning rate in _{_ 0 _._ 0001 _}_ , for _d_ = 10 with learning rate _{_ 0 _._ 00001 _,_ 0 _._ 0001 _}_ , and for _d_ = 20, we explored learning rate _{_ 0 _._ 00001 _,_ 0 _._ 0001 _,_ 0 _._ 001 _}_ , selecting the result with the best performance. The result is presented in Fig. 14. Across different problem dimensions, the looped transformer demonstrated better sample efficiency compared to the vanilla transformer.

D EXTRAPOLATION BEHAVIOR OF LOOPED TRANSFORMER AND UNLOOPED TRANSFORMER

We follow the setup from Garg et al. (2022) on testing the out-of-distribution behavior. Recall that both the transformer and the looped transformer are trained to solve linear regression tasks in-context. During training, the inputs are sampled from _N_ (0 _, Id_ ), and the linear function weights _**w** ∼N_ (0 _, Id_ ). Here _d_ is 20, and the number of in-context samples is _k_ = 40. We now evaluate these models on: a) inputs with skewed covariance; b) inputs that lie in a _d/_ 2-dimensional subspace; c) inputs with noise;

![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0015-01.png)


12 20 30 40 50<br>10 [0] 10 [0] 10 [0]<br>10 1 10 1 10 1<br>10 2 10 2 10 2<br>10 3 10 3 10 3<br>0 50 100 150 200 0 50 100 150 200 0 50 100 150 200<br>loop iterations loop iterations loop iterations<br>1.0 1.0 1.0<br>0.8 0.8 0.8<br>0.6 0.6 0.6<br>0.4 0.4 0.4<br>0.2 0.2 0.2<br>0.0 0.0 0.0<br>0 10 20 30 40 0 10 20 30 40 0 10 20 30 40<br>in-context sam ples in-context samples in-context samples<br>(a) Linear Regression<br>12 20 30 40 50<br>10 [0] 10 [0] 10 [0]<br>10 1 10 1 10 1<br>10 2 10 2 10 2<br>10 3 10 3 10 3<br>0 50 100 150 200 0 50 100 150 200 0 50 100 150 200<br>loop iterations loop iterations loop iterations<br>1.0 1.0 1.0<br>0.8 0.8 0.8<br>0.6 0.6 0.6<br>0.4 0.4 0.4<br>0.2 0.2 0.2<br>0.0 0.0 0.0<br>0 10 20 30 40 0 10 20 30 40 0 10 20 30 40<br>in-context samples in-context samples in-context samples<br>(b) Sparse Linear Regression<br>squared error<br>squared error<br>ror<br>r<br>squared e<br>squared error<br>**----- End of picture text -----**<br>


Figure 12: We evaluate the _looped_ transformer on in-context learning of a) linear functions, and b) sparse linear functions with different _b_ and _T_ during training ( _b_ and _T_ is defined in Eq. 1). For each block of figures, from left to right is with _T_ = 5 _,_ 10 _,_ 15. (top) Performance with respect to different loop iterations, (bottom) performance with respect to different numbers of in-context samples.

![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0016-01.png)


12 50 70 100<br>10 [0] 10 [0] 10 [0]<br>10 1 10 1 10 1<br>10 2 10 2 10 2<br>0 50 100 150 200 0 50 100 150 200 0 50 100 150 200<br>loop iterations loop iterations loop iterations<br>1.0 1.0 1.0<br>0.8 0.8 0.8<br>0.6 0.6 0.6<br>0.4 0.4 0.4<br>0.2 0.2 0.2<br>0 20 40 60 80 100 0 20 40 60 80 100 0 20 40 60 80 100<br>in-context samples in-context samples in-context samples<br>(a) Decision Tree<br>12 20 30 40 50<br>1.0 1.0 1.0<br>0.6 0.6 0.6<br>0.4 0.4 0.4<br>0.3 0.3 0.3<br>0.2 0.2 0.2<br>0 50 100 150 200 0 50 100 150 200 0 50 100 150 200<br>loop iterations loop iterations loop iterations<br>1.25 1.25 1.25<br>1.00 1.00 1.00<br>0.75 0.75 0.75<br>0.50 0.50 0.50<br>0.25 0.25 0.25<br>0.00 0.00 0.00<br>0 20 40 60 80 100 0 20 40 60 80 100 0 20 40 60 80 100<br>in-context samples in-context samples in-context samples<br>(b) 2-layer ReLU NN<br>Figure 13: We evaluate the  looped  transformer on in-context learning of a) random decision tree, and b) 2-layer<br>ReLU neural network with different  b  and  T during training ( b  and  T is defined in Eq. 1). For each block of<br>figures, from left to right is with  T = 5 ,  10 ,  15.. (top) Performance with respect to different loop iterations,<br>(bottom) performance with respect to different numbers of in-context samples.<br>1.2 1.2 1.2<br>Transformer Transformer Transformer<br>1.0 Looped Transformer 1.0 Looped Transformer 1.0 Looped Transformer<br>0.8 0.8 0.8<br>0.6 0.6 0.6<br>0.4 0.4 0.4<br>0.2 0.2 0.2<br>1k 2k 5k 10k 20k 40k 80k 1k 2k 5k 10k 20k 40k 80k 1k 2k 5k 10k 20k 40k 80k<br>distinct prompts/functions seen during training distinct prompts/functions seen during training distinct prompts/functions seen during training<br>(a) Problem dimension 5 (b) Problem dimension 10 (c) Problem dimension 20<br>r<br>o<br>squared err<br>squared error<br>squared error<br>squared error<br>squared error squared error squared error<br>**----- End of picture text -----**<br>


Figure 13: We evaluate the _looped_ transformer on in-context learning of a) random decision tree, and b) 2-layer ReLU neural network with different _b_ and _T_ during training ( _b_ and _T_ is defined in Eq. 1). For each block of figures, from left to right is with _T_ = 5 _,_ 10 _,_ 15.. (top) Performance with respect to different loop iterations, (bottom) performance with respect to different numbers of in-context samples.

Figure 14: Performance of the standard transformer and the looped transformer on linear regression problem with problem dimension _d_ = 5 _,_ 10 _,_ 20, when trained with a different number of distinct prompts/functions.

![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0017-01.png)


1.5 1.5 1.5<br>1.0 1.0 1.0<br>0.5 0.5 0.5<br>0.0 0.0 0.0<br>0 10 20 30 40 0 10 20 30 40 0 10 20 30 40<br>in-context examples in-context examples in-context examples<br>(a) Skewed Covariance (b) d/ 2-dimensional Subspace (c) Noisy Output<br>1.5 1.5 1.5<br>Transformer L=1<br>Transformer L=4<br>1.0 1.0 1.0 Transformer L=12<br>Transformer L=20<br>Looped Transformer b=20<br>0.5 0.5 0.5 Looped Transformer b=30Looped Transformer b=50<br>Looped Transformer b=100<br>Least Squares<br>0.0 0.0 0.0<br>0 10 20 30 40 0 10 20 30 40 0 10 20 30 40<br>in-context examples in-context examples in-context examples<br>(d) Orthogonal Query (e) Query Matches in-context Example (f) Different Orthants<br>squared error squared error squared error<br>squared error squared error squared error<br>**----- End of picture text -----**<br>


Figure 15: Evaluating the transformer of the different number of layers _L_ , and looped transformer, with the number of layer to be _L_ = 1, trained to maximum _b_ loop iterations during training. The transformer is trained on the linear regression task, but evaluated on different out-of-distribution tasks.

d) the query is orthogonal to the in-context example; e) the query is equal to one of the in-context samples; and f) the in-context example inputs and query inputs lie in different orthants. The results are presented in Fig. 15.

From the figure, it is evident that the looped transformer, in some out-of-distribution cases, exhibits performance similar to the standard transformer with fewer layers. For instance, in the noisy linear regression case, the transformer with a number of layers _L_ = 4 exhibits a reduced peak when _d_ in-context samples are presented. This trend is similar to the looped transformer, especially when the _b_ value is larger. In certain other cases, the looped transformer demonstrates performance akin to the standard transformer with a higher number of layers. For instance, when the prompts are (a) with skewed covariance, (b) in _d/_ 2-dimensional subspace, or (f) the in-context samples and the prompts lie in different orthants, for the standard transformer, the larger _L_ is, the better the performance is. Moreover, the looped transformer can match or even outperform the standard transformer with as many as _L_ = 20 number of layers. Recall that for the linear regression task, when _b <_ 20, the looped transformer cannot find a fixed-point solution. Therefore, we didn’t include the looped transformer with _b <_ 20 in the comparison. In other cases, the looped transformer performs similarly to the standard transformer. This is evident in instances such as (d) when the in-context samples and the query lie in orthogonal space, and (e) when the query matches one of the in-context samples.

We further evaluated the out-of-distribution performance of the looped transformer by either scaling the prompt _**x**_ or scaling the parameter of the linear function _**w**_ during inference. The results are depicted in Fig. 16. As illustrated in the figure, the looped transformer demonstrates a performance comparable to that of the standard transformer with fewer layers. For instance, when _**x**_ is scaled by 2, the looped transformer performs similarly to the standard transformer with _L_ = 4.

E EFFECTS OF SCHEDULING

In Sec. 5.1, we discuss the training schedule for the loop iterations – we will gradually increase _b_ during the course of training. As a result, the truncated loss window starts at [1 _, T_ ], and then gradually shifts to [ _b − T, b_ ]. In this section, we investigate the impact of this scheduling during training. Specifically, we compare the looped transformer training on the four function classes: a) linear function; b) sparse linear function; c) decision tree; d) 2-layer ReLU neural network, when trained with and without the scheduling. When training, we adhere to the selected _b_ and _T_ as indicated in Sec. 5.4. Results are presented in Fig. 17. As indicated in the figure, in most cases, the looped transformer’s performance does not differ when trained with or without the scheduling. However, for

![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0018-01.png)


Transformer L=1 Transformer L=12 Looped Transformer b=20 Looped Transformer b=50 Least Squares<br>Transformer L=4 Transformer L=20 Looped Transformer b=30 Looped Transformer b=100<br>6<br>0.15 12.5<br>0.3<br>4 10.0<br>0.10 0.2 7.5<br>0.05 0.1 2 5.0<br>2.5<br>0.00 0.0 0 0.0<br>0 10 20 30 40 0 10 20 30 40 0 10 20 30 40 0 10 20 30 40<br>in-context examples in-context examples in-context examples in-context examples<br>(a) scaled  x , left to right scale is 1 / 3, 1 / 2, 2, and 3.<br>6<br>0.15 12.5<br>0.3<br>4 10.0<br>0.10 0.2 7.5<br>0.05 0.1 2 5.0<br>2.5<br>0.00 0.0 0 0.0<br>0 10 20 30 40 0 10 20 30 40 0 10 20 30 40 0 10 20 30 40<br>in-context examples in-context examples in-context examples in-context examples<br>(b) scaled  y , left to right scale is 1 / 3, 1 / 2, 2, and 3.<br>squared error squared error squared error squared error<br>squared error squared error squared error squared error<br>**----- End of picture text -----**<br>


Figure 16: Evaluating the transformer of the different number of layers _L_ , and looped transformer, with the number of layer to be ~~_L_ = 1~~ , trained to maximum _b_ loop iterations during training. The transformer is trained on the linear regression task, but evaluated on scaled prompt _**x**_ or scaled linear function parameter _**w**_ .


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0018-03.png)


w/ scheduling wo scheduling<br>1.0 1.0<br>0.8 0.8<br>0.6 0.6<br>0.4 0.4<br>0.2 0.2<br>0.0 0.0<br>0 10 20 30 40 0 10 20 30 40<br>in-context samples in-context samples<br>(a) Linear Regression (b) Sparse Linear Regression<br>1.0 1.0<br>0.8 0.8<br>0.6 0.6<br>0.4 0.4<br>0.2 0.2<br>0 20 40 60 80 100 0 20 40 60 80 100<br>in-context samples in-context samples<br>(c) Decision Tree (d) 2-layer ReLU NN.<br>squared error squared error<br>squared error squared error<br>**----- End of picture text -----**<br>


Figure 17: Performance of the looped transformer with respect to a varying number of in-context samples. We compared the trained looped transformer in solving (a) linear regression, (b) sparse linear regression, (c) decision tree, and (d) 2-layer ReLU NN, when trained with (solid line) or without (dashed line) scheduling. Whether scheduling is applied over _b_ has impacts on the performance when training the _looped_ transformer on data generated from the decision tree, with the application of scheduling resulting in slightly better performance.

the decision tree task, the looped transformer trained with scheduling exhibits better performance compared to when trained without scheduling. Therefore, throughout our experiments, we opt to use scheduling for the loop iterations.

F DETAILS OF MODEL PROBING

In Sec. 5.3, we analyze the output of either the standard transformer’s _t_ -th layer or the looped transformer’s _t_ -th loop iteration by training a probing model on them. In this section, we present the details of the model probing experiments.

Reusing the notation, we denote the output at the _t_ -th layer or loop iteration as _Yt_ . _Yt_ is of shape _k × D_ , where _k_ represents the sequence length, and _D_ represents the embedding dimension of the transformer. In our experiments, we investigate two target probes: (a) _**X**[T]_ _**y**_ , representing the gradient component, and _**w** ols_ , representing the optimal least square solution. Given the problem dimension is _d_ , the target probes _**v**_ are of shape _d ×_ 1. For simplicity, we omit the batch size.

Before feeding the representation _Yt_ into the probing model, we first compute a weighted sum over the sequence dimension. Given _**s** ∈_ R _[k][×]_[1] , we perform the following operations:


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0019-05.png)


With _Zt ∈_ R[1] _[×][D]_ , we employ a multi-layer perceptron model (MLP) _f_ MLP to probe the output. The MLP model consists of two linear layers, with ReLU in between, with _d_ hidden denote the number of hidden neurons in MLP:


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0019-07.png)


When training the _**s**_ and _f_ MLP, we aim to minimize the mean squared error between _**v**_ ˆ and _**v**_ . For each layer’s output, and each in-context length, we train a distinct _**s**_ and _f_ MLP to probe the target. When presenting the results, we compute the average loss over various context lengths. Additionally, to normalize the error, we divide the mean squared error by the problem dimension _d_ .

In our experiments, we set _D_ = 256, _d_ = 20, and _d_ hidden = 64. We optimize the probing model with Adam optimizer and learning rate 0 _._ 001, which is found to be the best among the set _{_ 0 _._ 01 _,_ 0 _._ 001 _,_ 0 _._ 0001 _}_ .

**Control Task Configuration.** To highlight the significance of the learned probing model, we follow the setting in Akyurek et al. (2022), and train the probing model with the linear function weights¨ _**w**_ fixed at 1. In this case, the probing model will only learn the statistics of the input _**X**_ , eliminating the need for in-context learning. Then during inference, we randomly sample _**w** ∼N_ (0 _, Id_ ) and record the resulting probing error. The minimal probing error for the control tasks are shown as dashed lines in Fig. 8. From the figure, the gap between the control task and the model probing results indicates the probing model utilizes the in-context information obtained in the output of each layer/loop iteration, suggesting that the probing error is significant.

G OPENML EXPERIMENT

To establish a connection with real-world applications and further validate our approach, we have conducted additional experiments using 10 datasets from OpenML (Vanschoren et al., 2013), which we believe better represent practical scenarios. The details of the used datasets are presented in Table 1.

Let _S_ = _{_ 720 _,_ 725 _,_ 737 _,_ 803 _,_ 807 _,_ 816 _,_ 819 _,_ 847 _,_ 871 _,_ 42192 _}_ be the set of all datasets. The datasets we examined have 0/1 binary labels. We trained the transformer and the looped transformer on 9 datasets and evaluated its in-context learning ability on the unseen test dataset. Both transformer and looped transformer have 256 embedding size, 8 heads. The tranformer has 12 layers, and looped transformer has 1 layer, trained to maximum loop iteration _b_ = 30, and window size _T_ = 15.

During training, we uniformly sampled prompts from 9 datasets, where for each prompt, we first randomly selected a training set, then randomly selected _k_ + 1 samples from this training set, with _k_ being the number of in-context samples. During testing, we applied a similar approach for each test sample, selecting _k_ in-context samples from the test dataset, with care taken to exclude the test sample itself from these in-context pairs. The test accuracies are presented in Table 2.

![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0020-01.png)


|||||||
|---|---|---|---|---|---|
|Dataset ID|Name|# Numerical Features|# Instances|
|720|abalone|7|4177|
|725|bank8FM|8|8192|
|737|space|g|a|8|3107|
|803|delta|a|ilerons|5|7129|
|807|kin8nm|8|8192|
|816|puma8NH|8|8192|
|819|delta|e|levators|6|9517|
|847|wind|14|6574|
|871|pollen|5|3848|
|42192|compas-two-years|7|3848|

**----- End of picture text -----**<br>


Table 1: OpenML dataset used in the experiments. We only use numerical features for the input features.

As the result indicates, the looped transformer demonstrates comparable, and in some cases, better performance to the standard transformer in solving these OpenML datasets. We believe these experiments offer a more realistic representation of practical applications.


![](papers_md/assets/7006_Looped_Transformers_are_B/7006_Looped_Transformers_are_B.pdf-0020-04.png)


**----- Start of picture text -----**<br>
|||||||||||||||||||
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Test Dataset ID|Train Dataset IDs|Transformer|Looped Transformer|
|720|S\{|720|}|0|.|626|±|0|.|008|0|.|662|±|0|.|008|
|725|S\{|725|}|0|.|511|±|0|.|007|0|.|504|±|0|.|008|
|737|S\{|737|}|0|.|656|±|0|.|006|0|.|72|±|0|.|01|
|803|S\{|803|}|0|.|394|±|0|.|01|0|.|40|±|0|.|01|
|807|S\{|807|}|0|.|405|±|0|.|004|0|.|416|±|0|.|005|
|816|S\{|816|}|0|.|463|±|0|.|004|0|.|462|±|0|.|004|
|819|S\{|819|}|0|.|483|±|0|.|005|0|.|568|±|0|.|01|
|847|S\{|847|}|0|.|668|±|0|.|007|0|.|757|±|0|.|006|
|871|S\{|871|}|0|.|532|±|0|.|004|0|.|51|±|0|.|005|
|42192|S\{|42192|}|0|.|65|±|0|.|005|0|.|65|±|0|.|008|

**----- End of picture text -----**<br>


Table 2: The test accuracy for transformer and looped transformer, for different test dataset id. Looped transformer demonstrates comparable, and in some cases, better performance compared to vanilla transformer.